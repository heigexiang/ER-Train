"""Recover from a single lost training rank using the surviving DP tensors.

A process local to each GPU owns the primary parameter and Adam storage. Native
workers update views of that storage directly. Rebuilding communication groups
therefore does not evict the surviving optimizer state. Each reassigned stage
receives its missing state from a version-matched replica. The supported dense adapters use FP32 AdamW,
untied weights, and no persistent mutable model buffers.
"""

import hashlib
import math
import time

import torch
import torch.distributed as dist


def seal(store):
    """Choose one global optimizer version. A racing gradient vote wins or loses atomically."""
    while True:
        value = store.get("version").decode()
        if value.startswith("sealed/"):
            step = int(value.split("/")[1])
            break
        frozen = "sealed/" + value
        if store.compare_set("version", value, frozen).decode() == frozen:
            step = int(value)
            break
    # The last voter can be killed between the version CAS and publishing 'go'.
    # Re-issue both sides of the decision so survivors can finish the granted update.
    store.set(f"vote/{step}", "go")
    store.set(f"vote/{step + 1}", "stop")
    return step


def await_survivors(store, active, step, timeout):
    until = time.monotonic() + timeout
    keys = [f"applied/{slot}" for slot in active]
    while time.monotonic() < until:
        if store.check(keys) and all(int(v) == step for v in store.multi_get(keys)):
            return
        time.sleep(0.025)
    raise RuntimeError(f"No consistent live DP state at authorized update {step}")


class LiveReplica:
    shadow = None
    promoted = None

    def __init__(
        self,
        engine,
        store,
        active,
        lost,
        start,
        retained=None,
        backup=None,
        returning=None,
        outgoing=None,
    ):
        from . import attention
        from .io import put

        self.engine = engine
        self.store = store
        self.active = active
        self.next_step = start
        self.layout = {}
        for stage in engine.stages:
            self.layout[stage] = sorted(
                (name, tuple(p.shape)) for name, p in engine.params[stage].items()
            )
        if any(p.dtype != torch.float32 for _, p in engine.named_parameters()):
            raise ValueError("Live recovery requires the native FP32 AdamW adapter")
        named = dict(engine.named_parameters())
        if any(
            engine.canonical(name) not in named and value is not None
            for name, value in engine.model.state_dict().items()
        ):
            raise ValueError("Live recovery does not support custom persistent model buffers")
        retained = retained or {}
        self.tensors = {}
        self.attention = {}
        engine.omitted = set()
        initial = lost is None and returning is None
        for stage, layout in self.layout.items():
            share = attention.describe(engine, stage, layout)
            compact = share is not None and share.compact
            if share is not None:
                self.attention[stage] = share
            if compact:
                engine.omitted.update(engine.params[stage][layout[i][0]] for i in share.indices)
            if stage in retained:
                previous, tensors = retained[stage]
                if previous != layout:
                    raise ValueError("Retained tensor layout changed across the placement")
                data, clocks = tensors
                if compact:
                    tensors = share.pack(data, clocks)
                elif returning is not None and data.ndim == 1:
                    # Only a compact stage needs to expand on the surviving neighbor.
                    size = sum(math.prod(shape) for _, shape in layout)
                    full = data.new_empty((3, size))
                    full[0].copy_(data[:size])
                    tensors = full, clocks.new_empty(len(layout))
                self.tensors[stage] = tensors
            else:
                # Surviving workers keep these allocations in their own CUDA context.
                # Allocate storage only for stages that moved to this worker.
                size = sum(math.prod(shape) for _, shape in layout)
                device = next(iter(engine.params[stage].values())).device
                shape = (share.elements,) if compact else (3, size)
                values = torch.empty(shape, dtype=torch.float32, device=device)
                clock_device = device if engine.optimizer.defaults.get("fused") else "cpu"
                clocks = torch.zeros(
                    len(share.kept) if compact else len(layout),
                    dtype=torch.float32,
                    device=clock_device,
                )
                if (
                    backup is not None
                    and backup.stage == stage
                    and backup.step == start
                    and engine.plan.takeover == "bamboo_eager"
                    and backup.layout == layout
                ):
                    values[0].copy_(backup.weights)
                    self.promoted = start
                self.tensors[stage] = values, clocks
        with torch.no_grad():
            for stage, layout in self.layout.items():
                data, clocks = self.tensors[stage]
                share = self.attention.get(stage)
                if share and share.compact:
                    share.bind(engine.params[stage], layout, engine.optimizer, data, clocks)
                    continue
                if initial:
                    data[1:].zero_()
                offset = 0
                for index, (name, shape) in enumerate(layout):
                    p = engine.params[stage][name]
                    size = p.numel()
                    views = [a[offset : offset + size].view(shape) for a in data]
                    if initial:
                        views[0].copy_(p)
                    p.data = views[0]
                    engine.optimizer.state[p] = dict(
                        step=clocks[index], exp_avg=views[1], exp_avg_sq=views[2]
                    )
                    offset += size
        if returning is not None:
            from .rejoin import hand_back

            self.transfers = hand_back(self, returning, outgoing, start)
        else:
            self.transfers = self._receive_changes(lost, start) if lost is not None else []
        if engine.plan.takeover == "bamboo_eager" and engine.pp == engine.plan.pp:
            from .bamboo import EagerShadow

            self.shadow = EagerShadow(self)
            engine.shadow = self.shadow
        self.synchronize()
        self.hooks = []
        self.arm()
        put(store, f"transfers/{engine.slot}", self.transfers)

    def reconnect(self, store, active, lost, start):
        """Preserve all bindings on surviving, unchanged native pipelines."""
        from .io import put

        self.store = store
        self.active = active
        self.next_step = start
        self.transfers = self._receive_changes(lost, start)
        self.arm()
        put(store, f"transfers/{self.engine.slot}", self.transfers)

    def arm(self):
        # Both intact and reduced pipelines commit one version per Adam update.
        if self.hooks:
            raise RuntimeError("Optimizer commit hooks already registered")
        self.store.set(f"applied/{self.engine.slot}", str(self.next_step))
        self.hooks.append(self.engine.optimizer.register_step_pre_hook(self.before_update))
        self.hooks.append(self.engine.optimizer.register_step_post_hook(self.after_update))

    def shadow_metrics(self):
        return dict(
            shadow_forwards=self.shadow.calls if self.shadow else 0,
            shadow_synced_step=self.shadow.snapshot.step if self.shadow else None,
            shadow_bytes_sent=self.shadow.sent_bytes if self.shadow else 0,
            promoted_shadow_step=self.promoted,
        )

    def disarm(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def synchronize(self):
        if self.engine.plan.device == "cuda":
            torch.cuda.current_stream().synchronize()

    def before_update(self, optimizer, args, kwargs):
        if self.shadow is not None:
            self.shadow.before_commit()
        step = self.next_step
        # Gradients for every logical stage must be usable before any rank mutates Adam.
        self.synchronize()
        counter = f"prepared/{step}"
        if self.store.add(counter, 1) == len(self.active):
            decision = self.store.compare_set("version", str(step - 1), str(step)).decode()
            self.store.set(
                f"vote/{step}",
                "go" if decision in (str(step), f"sealed/{step}") else "stop",
            )
            self.store.delete_key(counter)
            # All ranks reached this update, so the previous decision has been consumed.
            if step > 1:
                self.store.delete_key(f"vote/{step - 1}")
        if self.store.get(f"vote/{step}") != b"go":
            raise InterruptedError("Old optimizer generation is sealed")

    def after_update(self, optimizer, args, kwargs):
        if getattr(self, "attention", None):
            from .attention import sync_weights

            sync_weights(self.engine, self.attention)
        self.synchronize()
        self.store.set(f"applied/{self.engine.slot}", str(self.next_step))

        # Each survivor completes its primary update before any
        # neighbor exchange. An interrupted copy cannot be promoted.
        if self.shadow is not None and not self.store.check(["peer_lost"]):
            self.shadow.sync(self.next_step)

    def _receive_changes(self, lost, step):
        plan = self.engine.plan
        if plan.takeover != "template_replan":
            event = self.receive_missing_stage(lost, step)
            return [event] if event else []
        replica = plan.losses(lost)[-1] // plan.pp
        old = plan.owners(replica)
        new = plan.owners(replica, lost)
        events = []
        for stage, (source, target) in enumerate(zip(old, new, strict=True)):
            if source != target:
                event = self.receive_missing_stage(lost, step, stage)
                if event:
                    events.append(event)
        return events

    def receive_missing_stage(self, lost, step, stage=None):
        from .io import get, put

        plan = self.engine.plan
        latest = plan.losses(lost)[-1]
        if stage is None:
            stage = latest % plan.pp
        receiver = plan.owners(latest // plan.pp, lost)[stage]
        candidates = [plan.owners(r, lost)[stage] for r in range(plan.dp) if r != latest // plan.pp]
        donor = min(candidates, key=lambda s: (plan.host(s) != plan.host(receiver), s))
        if self.engine.slot not in (receiver, donor):
            return None
        is_source = self.engine.slot == donor
        channel = dist.PrefixStore(f"handoff/{stage}", self.store)
        layout = self.layout[stage]
        data, clocks = self.tensors[stage]
        sharing = self.attention.get(stage)
        if is_source and sharing:
            data, clocks = sharing.pack(data, clocks)
        moments_only = False
        if plan.takeover == "bamboo_eager":
            # A failure during synchronization or a first-stage loss may leave
            # the new owner without a valid local copy. Agree on the payload
            # before posting a collective so the two endpoints use equal sizes.
            if not is_source:
                put(channel, "promoted", self.promoted == step)
            moments_only = get(channel, "promoted")
            if moments_only:
                data = data[1:]
        if is_source:
            put(
                channel,
                "schema",
                dict(layout=layout, step=step, clocks=clocks.tolist()),
            )
        meta = get(channel, "schema")
        if meta["step"] != step or [(k, tuple(v)) for k, v in meta["layout"]] != layout:
            raise RuntimeError("Live donor has incompatible stage or version")
        from datetime import timedelta

        staged = plan.device == "cuda" and plan.handoff_transport == "gloo"
        backend = dist.ProcessGroupGloo if staged or plan.device == "cpu" else dist.ProcessGroupNCCL
        started = time.monotonic_ns()
        # DP=2 has exactly the two parties that own this logical stage.
        # Its new collective group is already registered for the next update.
        reuse = plan.dp == 2 and not staged and plan.device == "cuda"
        group = self.engine.groups[stage] if reuse else backend(channel, 0 if is_source else 1, 2)
        try:
            if staged:
                # Transfer one stage from the committed GPU storage using bounded host memory.
                # Recovery remains independent of the PP communicator interrupted by the loss.
                count = min(data.numel(), (32 << 20) // data.element_size())
                buffer = torch.empty(count, dtype=data.dtype, device="cpu", pin_memory=True)
                for chunk in data.view(-1).split(count):
                    view = buffer[: chunk.numel()]
                    if is_source:
                        view.copy_(chunk)
                    group.broadcast([view]).wait()
                    if not is_source:
                        chunk.copy_(view)
            else:
                options = dist.BroadcastOptions()
                options.rootRank = donor // plan.pp if reuse else 0
                group.broadcast([data], options).wait()
            self.synchronize()
            if not is_source:
                clocks.copy_(torch.tensor(meta["clocks"], dtype=clocks.dtype))
                channel.set("received", "1")
            channel.wait(["received"], timedelta(minutes=5))
        finally:
            if not reuse:
                group.shutdown()
        return dict(
            stage=stage,
            donor=donor,
            receiver=receiver,
            step=step,
            data_bytes=data.numel() * data.element_size(),
            component="parameters_and_local_moments"
            if sharing
            else ("adam_moments" if moments_only else "parameters_and_adam_moments"),
            transport="gloo-staged" if staged else ("nccl" if plan.device == "cuda" else "gloo"),
            reused_stage_group=reuse,
            duration_ns=time.monotonic_ns() - started,
            adam_steps=len(clocks),
            role="donor" if is_source else "receiver",
        )

    def state_usage(self):
        """Count live Adam tensors, excluding model weights and temporary workspaces."""
        states = self.engine.optimizer.state
        stats = {}
        for j, layout in self.layout.items():
            entries = [states.get(p, {}) for p in self.engine.params[j].values()]
            moment_bytes = sum(
                x.numel() * x.element_size()
                for d in entries
                for k, x in d.items()
                if k in ("exp_avg", "exp_avg_sq")
            )
            expected = 8 * sum(math.prod(shape) for _, shape in layout)
            stats[j] = dict(
                moment_bytes=moment_bytes,
                full_moment_bytes=expected,
                omitted_parameters=sum(not d for d in entries),
                adam_clocks=self.tensors[j][1].numel(),
            )
        return stats

    def digests(self, initial=False):
        """Hash primary storage only at the requested measurement endpoints."""
        results = {}
        for stage, (data, clocks) in self.tensors.items():
            h = hashlib.sha256(repr(self.layout[stage]).encode())
            for chunk in (data[0] if initial else data.view(-1)).split(4 << 20):
                h.update(chunk.detach().cpu().numpy().data)
            h.update(clocks.cpu().numpy().data)
            results[str(stage)] = h.hexdigest()
        return results
