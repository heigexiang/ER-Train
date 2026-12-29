"""Replicated-state backend: logical DP work survives physical worker loss.

One process per usable GPU, with fresh process groups after recovery. TP/EP/PP
execution is outside this backend and is explicitly rejected by its configuration.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from .activation import ActivationPolicy, normalize_attention_contributions
from .optimizer import LogicalGoLore, seed_for
from .storage import CheckpointStore, atomic_json, state_digest
from .workload import batch, build_workload


def semantic_config(config):
    keys = [
        "workload",
        "pretrained",
        "hidden",
        "layers",
        "tied_embeddings",
        "seed",
        "optimizer",
        "lr",
        "beta",
        "rank",
        "refresh",
        "logical_roles",
        "micro_batch",
        "sequence_length",
        "accumulation",
        "precision",
        "checkpoint_every",
        "activation_rank",
        "activation_refresh",
        "activation_basis",
    ]
    return {key: config[key] for key in keys if key in config}


def run(config_path, plan_path, output):
    config = json.loads(Path(config_path).read_text())
    plan = json.loads(Path(plan_path).read_text())
    output = Path(output)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    generation = plan["epoch"]
    slot = plan["slots"][rank]
    status_path = output / "status" / f"epoch-{generation}-rank-{rank}.json"
    rows_path = output / f"epoch-{generation}-rank-{rank}.jsonl"
    device = torch.device("cuda", local) if config["device"] == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(config.get("cpu_threads", 1))

    def emit(phase, step):
        status = dict(
            job=plan["job"],
            epoch=generation,
            rank=rank,
            slot=slot,
            pid=os.getpid(),
            phase=phase,
            step=step,
            monotonic=time.monotonic(),
        )
        atomic_json(status_path, status)

    emit("initializing", -1)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo",
        timeout=timedelta(seconds=config.get("collective_timeout", 90)),
    )
    try:
        torch.manual_seed(config["seed"])
        model, data, workload_meta = build_workload(config)
        policy = ActivationPolicy(
            model,
            config["activation_rank"],
            config["seed"],
            config["activation_refresh"],
            config["activation_basis"],
        )
        model.to(device)
        if config["optimizer"] == "golore":
            optimizer = LogicalGoLore(
                model.named_parameters(),
                lr=config["lr"],
                rank=config["rank"],
                refresh=config["refresh"],
                beta=config["beta"],
                seed=config["seed"],
            )
        elif config["optimizer"] == "momentum":
            # Native SGD's buffer is unnormalized; this lr implements normalized momentum.
            optimizer = torch.optim.SGD(
                model.parameters(), lr=config["lr"] * (1 - config["beta"]), momentum=config["beta"]
            )
        else:
            raise ValueError("unsupported optimizer")
        store = CheckpointStore(output / "checkpoints")
        saved = store.load()
        completed = 0
        fingerprint = semantic_config(config)
        source_root = Path(__file__).parent
        implementation_hash = hashlib.sha256(
            b"".join(
                (source_root / name).read_bytes()
                for name in ["worker.py", "workload.py", "activation.py", "optimizer.py"]
            )
        ).hexdigest()
        metadata_hash = hashlib.sha256(
            json.dumps(workload_meta, sort_keys=True).encode()
        ).hexdigest()
        versions = dict(
            torch=torch.__version__, transformers=importlib.metadata.version("transformers")
        )
        if saved:
            if (
                saved["semantic_config"] != fingerprint
                or saved["workload_hash"] != metadata_hash
                or saved["implementation_hash"] != implementation_hash
                or saved["framework_versions"] != versions
            ):
                raise RuntimeError("run semantics or assets changed across recovery")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            policy.load_state_dict(saved["activation_policy"])
            completed = saved["completed_steps"]

        def payload(version):
            return dict(
                schema=3,
                completed_steps=version,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                semantic_config=fingerprint,
                activation_policy=policy.state_dict(),
                framework_versions=versions,
                implementation_hash=implementation_hash,
                workload_hash=metadata_hash,
                randomness="Per logical role/step and projection key; no unsaved training RNG consumers",
                schedule="constant learning rate; commit at accumulation boundaries",
            )

        def commit(version, expected):
            emit("checking_state", version)
            state = payload(version)
            hashes = [None] * world
            dist.all_gather_object(hashes, state_digest(state))
            if len(set(hashes)) != 1:
                raise RuntimeError("replica state mismatch before commit")
            if rank == 0:
                store.commit(
                    state,
                    version,
                    expected,
                    generation,
                    before_publish=lambda: emit("publish_checkpoint", version),
                    during_write=lambda: emit("writing_checkpoint", version),
                )
            dist.barrier()
            emit("committed", version)

        if saved is None:
            commit(0, -1)
        roles = sorted(int(role) for role, owner in plan["mapping"].items() if owner == slot)
        if not roles:
            raise RuntimeError("worker has no logical work")
        degraded = plan["approximate_roles"] if config["takeover"] == "approximate" else []
        train_seconds = 0.0
        checkpoint_seconds = 0.0
        trained = 0
        peaks = dict(allocated=None, reserved=None)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        job_start = time.perf_counter()

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        while completed < config["steps"]:
            stop = min(config["steps"], completed + config["checkpoint_every"])
            if rank == 0:
                store.recipe(completed, stop, degraded, generation)
            dist.barrier()
            recipe = json.loads((store.root / "RECIPE.json").read_text())
            if recipe["start"] != completed or recipe["stop"] != stop:
                raise RuntimeError("transaction recipe mismatch")
            start_version = completed
            for step in range(completed, stop):
                emit("before_backward", step)
                sync()
                begin = time.perf_counter()
                if recipe["approximate_roles"]:
                    policy.prepare(step)
                optimizer.zero_grad(set_to_none=True)
                local_loss = torch.zeros((), device=device, dtype=torch.float64)
                approximate_count = 0
                model.train()
                for role in roles:
                    approximate = role in recipe["approximate_roles"]
                    policy.set(approximate)
                    approximate_count += int(approximate)
                    for micro in range(config["accumulation"]):
                        rng_seed = seed_for(config["seed"], "model", step, role, micro)
                        torch.manual_seed(rng_seed)
                        if device.type == "cuda":
                            torch.cuda.manual_seed(rng_seed)
                        inputs = batch(config, data, step, role, micro, device)
                        autocast = (
                            torch.autocast(device.type, dtype=torch.bfloat16)
                            if config["precision"] == "bf16"
                            else nullcontext()
                        )
                        with autocast:
                            loss = model(**inputs).loss
                        (loss / (config["logical_roles"] * config["accumulation"])).backward()
                        local_loss += loss.detach().double() / (
                            config["logical_roles"] * config["accumulation"]
                        )
                emit("after_backward", step)
                for parameter in model.parameters():
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                    # SUM over physical ranks, with normalization by logical roles above.
                    dist.all_reduce(parameter.grad)
                normalize_attention_contributions(
                    model,
                    config["logical_roles"],
                    config["logical_roles"] - len(recipe["approximate_roles"]),
                )
                if not all(torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError("nonfinite gradient; update rejected")
                optimizer.step()
                sync()
                elapsed = torch.tensor(
                    time.perf_counter() - begin, device=device, dtype=torch.float64
                )
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                dist.all_reduce(local_loss)
                trained += 1
                train_seconds += elapsed.item()
                emit("after_optimizer", step)
                row = dict(
                    epoch=generation,
                    rank=rank,
                    physical_slot=slot,
                    logical_step=step,
                    logical_roles=roles,
                    approximate_roles=[r for r in roles if r in recipe["approximate_roles"]],
                    loss=local_loss.item(),
                    seconds=elapsed.item(),
                    attempt_tokens=config["logical_roles"]
                    * config["micro_batch"]
                    * config["sequence_length"]
                    * config["accumulation"],
                )
                with rows_path.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
            checkpoint_start = time.perf_counter()
            commit(stop, start_version)
            checkpoint_seconds += time.perf_counter() - checkpoint_start
            completed = stop
        sync()
        if device.type == "cuda":
            peaks = dict(
                allocated=torch.cuda.max_memory_allocated(device),
                reserved=torch.cuda.max_memory_reserved(device),
            )
        policy.set(False)
        model.eval()
        validation = torch.zeros((), device=device, dtype=torch.float64)
        validation_begin = time.perf_counter()
        with torch.no_grad():
            for micro in range(config.get("validation_batches", 2)):
                inputs = batch(config, data, 0, 0, micro, device, validation=True)
                autocast = (
                    torch.autocast(device.type, dtype=torch.bfloat16)
                    if config["precision"] == "bf16"
                    else nullcontext()
                )
                with autocast:
                    validation += model(**inputs).loss.double()
        validation /= config.get("validation_batches", 2)
        sync()
        result = dict(
            epoch=generation,
            rank=rank,
            completed_steps=completed,
            attempted_steps_this_epoch=trained,
            training_seconds=train_seconds,
            checkpoint_seconds=checkpoint_seconds,
            validation_seconds=time.perf_counter() - validation_begin,
            validation_loss=validation.item(),
            local_worker_seconds=time.perf_counter() - job_start,
            peak_training_bytes=peaks,
            model_state_digest=state_digest(model.state_dict()),
            optimizer_tensor_bytes=sum(
                v.numel() * v.element_size()
                for state in optimizer.state.values()
                for v in state.values()
                if isinstance(v, torch.Tensor)
            ),
            workload=workload_meta,
            physical_world=world,
            active_tokens_per_training_second=(
                trained
                * config["logical_roles"]
                * config["micro_batch"]
                * config["sequence_length"]
                * config["accumulation"]
                / train_seconds
                if train_seconds
                else None
            ),
        )
        atomic_json(output / f"result-epoch-{generation}-rank-{rank}.json", result)
        emit("done", completed)
    except BaseException as error:
        atomic_json(
            status_path,
            dict(
                job=plan["job"],
                epoch=generation,
                rank=rank,
                slot=slot,
                pid=os.getpid(),
                phase="error",
                monotonic=time.monotonic(),
                exception=type(error).__name__,
                message=str(error)[:2000],
            ),
        )
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.plan, args.output)
