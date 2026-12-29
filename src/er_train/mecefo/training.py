"""State and gradient exchange indexed by logical stages, independent of physical PP rank."""

import json
import os
import time
from dataclasses import replace
from datetime import timedelta

import torch
import torch.distributed as dist

from er_train.runtime.storage import state_digest

from .io import sha


class NonfiniteScaledGradient(FloatingPointError):
    """A reduced gradient is nonfinite before any rank is permitted to update Adam."""


class StageTraining:
    supports_residual_retry = False

    def setup_mesh(self, plan, slot, lost, store):
        self.plan, self.cfg, self.slot, self.lost = plan, plan.model, slot, lost
        self.fp32_residual = False
        self.role = slot // plan.pp
        self.placements = plan.owners(self.role, lost)
        self.counts = plan.microbatch_counts(lost)
        self.cfg = replace(plan.model, microbatches=self.counts[self.role])
        self.physical = list(dict.fromkeys(self.placements))
        self.stages = [j for j, s in enumerate(self.placements) if s == slot]
        self.pp, self.dp = len(self.physical), 1
        self.stage = self.physical.index(slot)
        self.observed_steps = self.input_tokens = 0
        self.first_ids = self.last_ids = None
        if plan.device == "cuda":
            torch.cuda.set_device(0)
        torch.manual_seed(self.cfg.seed + self.stage)
        backend = "nccl" if plan.device == "cuda" else "gloo"
        dist.init_process_group(
            backend,
            # Lazy NCCL initialization avoids materializing idle Megatron groups.
            # Set ERT_EAGER_NCCL=1 to initialize the communicator on this device immediately.
            device_id=(
                torch.device("cuda", 0)
                if plan.device == "cuda" and os.environ.get("ERT_EAGER_NCCL") == "1"
                else None
            ),
            store=dist.PrefixStore(f"pipe/{self.role}", store),
            rank=self.stage,
            world_size=self.pp,
            timeout=timedelta(
                seconds=plan.comm_timeout_seconds or (8 if plan.device == "cpu" else 120)
            ),
        )

    def reconnect_dp(self, store, lost, retained_dp):
        self.lost = lost
        self.optimizer.zero_grad(set_to_none=True)
        self.setup_reduction(store, retained_dp)

    def setup_reduction(self, store, retained_dp=None):
        self.store = store
        self.groups = dict(retained_dp or {})
        if not hasattr(self, "flat_gradients"):
            self.flat_gradients = {}
        if not hasattr(self, "loss_scale"):
            self.loss_scale = 128.0 if self.cfg.precision == "fp16_flash" else 1.0
            self.scale_retries = []
        self.params = {j: {} for j in self.stages}
        for name, param in self.named_parameters():
            self.params[self.logical_stage(name)][name] = param
        self.gradient_layout = {}
        for stage, named in self.params.items():
            params = [named[name] for name in sorted(named)]
            sizes = [p.numel() for p in params]
            self.gradient_layout[stage] = (params, sizes)
        if self.plan.dp == 1:
            return
        cls = dist.ProcessGroupNCCL if self.plan.device == "cuda" else dist.ProcessGroupGloo
        for j in self.stages:
            if j in self.groups:
                continue
            channel = dist.PrefixStore(f"logical-dp/{j}", store)
            if self.plan.device == "cpu":
                self.groups[j] = cls(channel, self.role, self.plan.dp, timedelta(seconds=15))
            elif self.plan.comm_timeout_seconds is not None:
                options = dist.ProcessGroupNCCL.Options()
                options._timeout = timedelta(seconds=self.plan.comm_timeout_seconds)
                self.groups[j] = cls(channel, self.role, self.plan.dp, options)
            else:
                self.groups[j] = cls(channel, self.role, self.plan.dp)

    def close_reduction_groups(self):
        # These per-stage backend groups are independent of the registered PP world.
        for group in self.groups.values():
            group.shutdown()
        self.groups.clear()

    def prepare_step(self, step):
        c = self.cfg
        for j, policy in self.policies.items():
            affected = self.plan.approximate_roles(j, self.lost)
            approximate = self.role in affected
            if approximate:
                with torch.autocast(self.plan.device, enabled=False):
                    policy.prepare(step - 1)
            policy.begin([approximate] * c.microbatches, self.plan.dp, affected)

    def reduce_gradients(self):
        mixed = self.cfg.precision == "fp16_flash"
        if mixed:
            device = next(self.model.parameters()).device
            overflow = torch.zeros((), device=device)
            unscale = torch.tensor(1.0 / (self.loss_scale * self.plan.dp), device=device)
        for j, policy in self.policies.items():
            policy.assert_consumed()
            if j not in self.groups and not mixed:
                policy.finish_weight_gradients()
                continue
            params, sizes = self.gradient_layout[j]
            if j not in self.flat_gradients:
                self.flat_gradients[j] = params[0].new_empty(sum(sizes))
            flat = self.flat_gradients[j]
            parts = [v.view_as(p) for v, p in zip(flat.split(sizes), params, strict=True)]
            with torch.autocast(self.plan.device, enabled=False):
                # Only the takeover FFNs produce projected gradients. Expand each
                # into its final all-reduce buffer without an intermediate dense copy.
                destinations = dict(zip(params, parts)) if policy.projected_gradients else None
                policy.finish_weight_gradients(destinations)
            for p, part in zip(params, parts, strict=True):
                if p.grad is None:
                    part.zero_()
                elif p.grad.data_ptr() != part.data_ptr():
                    part.copy_(p.grad)
            # DeepSpeed averages within the local pipeline. Weight each
            # replica by its actual sample count before the DP mean.
            if self.cfg.microbatches != self.plan.model.microbatches:
                flat.mul_(self.cfg.microbatches / self.plan.model.microbatches)
            if j in self.groups:
                work = self.groups[j].allreduce([flat])
                if self.plan.device == "cpu" and self.lost is None:
                    while not work.is_completed():
                        if self.store.check(["peer_lost"]):
                            raise InterruptedError("Peer lost during DP reduction")
                        time.sleep(0.0003)
                work.wait()
            if mixed:
                torch._amp_foreach_non_finite_check_and_unscale_([flat], overflow, unscale)
            else:
                flat.div_(self.plan.dp)
            for p, part in zip(params, parts, strict=True):
                # AdamW skips parameters with grad=None, including decoupled weight decay.
                p.grad = None if p in getattr(self, "omitted", ()) else part
        if mixed:
            dist.all_reduce(overflow, op=dist.ReduceOp.MAX)
            if overflow.item():
                invalid = []
                for named in self.params.values():
                    for name, param in named.items():
                        grad = param.grad
                        if grad is not None and not torch.isfinite(grad).all():
                            invalid.append(
                                dict(
                                    name=name,
                                    nan=int(torch.isnan(grad).sum()),
                                    inf=int(torch.isinf(grad).sum()),
                                )
                            )
                raise NonfiniteScaledGradient(invalid)

    def train(self, step, batches=None):
        if batches is None:
            batches = self.inputs(step)
        if self.cfg.precision != "fp16_flash":
            return self._train_once(step, batches)
        # The built-in dense models have dropout disabled. Preserve PyTorch's
        # generators for external native models, including Megatron's tracker.
        rng = None
        if getattr(self, "external_model", False):
            rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
            if self.plan.backend == "megatron":
                from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

                tracker = get_cuda_rng_tracker()
                tracked = {k: v.clone() for k, v in tracker.get_states().items()}
        failures = 0
        while True:
            try:
                return self._train_once(step, batches)
            except NonfiniteScaledGradient as error:
                old = self.loss_scale
                failures += 1
                widened = (failures >= 2 or old <= 1 / 256) and self.use_fp32_residual()
                next_scale = max(old / 2, 1 / 256)
                entry = dict(
                    step=step,
                    slot=self.slot,
                    old_scale=old,
                    attempted_scale=next_scale,
                    widened_residual=widened,
                    invalid_gradients=error.args[0],
                )
                self.scale_retries.append(entry)
                print("FP16_RETRY " + json.dumps(entry), flush=True)
                if old <= 1 / 256 and not widened:
                    raise FloatingPointError(
                        f"Step {step}: gradients remain nonfinite at scale {old}"
                    ) from error
                self._reset_overflow_attempt()
                self.loss_scale = next_scale
                if rng is not None:
                    torch.set_rng_state(rng[0])
                    torch.cuda.set_rng_state(rng[1])
                    if self.plan.backend == "megatron":
                        tracker.set_states({k: v.clone() for k, v in tracked.items()})

    def use_fp32_residual(self):
        if (
            not self.supports_residual_retry
            or getattr(self, "external_model", False)
            or self.fp32_residual
        ):
            return False
        self._configure_fp32_residual()
        self.fp32_residual = True
        return True

    def _reset_overflow_attempt(self):
        self.optimizer.zero_grad(set_to_none=True)

    def inputs(self, step):
        c = self.cfg
        first_sample, _ = self.plan.sample_range(step, self.role, self.lost)
        gen = torch.Generator(device=self.plan.device).manual_seed(c.seed + first_sample)
        ids = torch.randint(
            c.vocab,
            (c.microbatches, c.micro_batch, c.length),
            device=self.plan.device,
            generator=gen,
        )
        self.input_tokens += ids.numel()
        self.observed_steps += 1
        if self.first_ids is None:
            self.first_ids = ids
        self.last_ids = ids
        return [dict(input_ids=t, labels=t) for t in ids.unbind()]

    def checkpoint(self, root, step=1):
        root.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for j in self.stages:
            weights = {
                self.canonical(n): v
                for n, v in self.model.state_dict().items()
                if self.logical_stage(self.canonical(n)) == j
            }
            moment = {n: self.optimizer.state[p] for n, p in self.params[j].items()}
            data = dict(
                weights=weights,
                moment=moment,
                policy=self.policies[j].state_dict(),
                loss_scale=self.loss_scale,
                fp32_residual=self.fp32_residual,
                stage=j,
                step=step,
            )
            # Compare semantic tensor hashes across replicas before committing the seed.
            digest = state_digest(data)
            path = root / f"stage-{j}.pt"
            with path.with_suffix(".partial").open("wb") as f:
                torch.save(data, f)
                f.flush()
                os.fsync(f.fileno())
            path.with_suffix(".partial").replace(path)
            manifest[j] = dict(sha256=sha(path), state=digest)
        return manifest

    def restore(self, root, manifest, step=1):
        by_name = {self.canonical(n): n for n in self.model.state_dict()}
        loaded = set()
        for j in self.stages:
            path = root / f"stage-{j}.pt"
            if sha(path) != manifest[str(j)]["sha256"]:
                raise ValueError(f"Damaged checkpoint {path}")
            data = torch.load(path, map_location="cpu", weights_only=True)
            if (
                data["stage"] != j
                or data["step"] != step
                or set(data["moment"]) != set(self.params[j])
            ):
                raise ValueError("Wrong stage or optimizer state")
            local = {by_name[n]: v for n, v in data["weights"].items()}
            self.model.load_state_dict(local, strict=False)
            loaded.update(local)
            for name, p in self.params[j].items():
                old = data["moment"][name]
                # AdamW with capturable=False keeps its scalar step on CPU.
                self.optimizer.state[p] = {
                    k: (v.to(p.device) if k != "step" else v) for k, v in old.items()
                }
            self.policies[j].load_state_dict(data["policy"])
            self.loss_scale = min(self.loss_scale, data.get("loss_scale", self.loss_scale))
            if data.get("fp32_residual", False):
                self.use_fp32_residual()
            del local, data
        if loaded != set(self.model.state_dict()):
            raise ValueError("Incomplete restored model")
