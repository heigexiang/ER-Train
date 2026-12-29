"""PyTorch data and pipeline parallel worker with process-group recovery."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from .activation import ActivationPolicy, normalize_attention_contributions
from .pipeline import (
    LlamaSegment,
    create_groups,
    gather_state,
    make_optimizer,
    make_schedule,
    reduce_gradients,
    restore_state,
)
from .storage import CheckpointStore, atomic_json
from .worker import semantic_config
from .workload import batch, build_workload


def run(config_path, plan_path, output):
    config = json.loads(Path(config_path).read_text())
    plan = json.loads(Path(plan_path).read_text())
    output = Path(output)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    epoch = plan["epoch"]
    slot = plan["slots"][rank]
    pp = plan["pipeline_size"]
    stage_index = rank % pp
    replica = rank // pp
    if world != pp * plan["data_parallel_size"]:
        raise ValueError("inconsistent pipeline layout")
    path = output / "status" / f"epoch-{epoch}-rank-{rank}.json"
    rows = output / f"epoch-{epoch}-rank-{rank}.jsonl"
    device = torch.device("cuda", local) if config["device"] == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(config["cpu_threads"])

    def emit(phase, step):
        state = dict(
            job=plan["job"],
            epoch=epoch,
            rank=rank,
            slot=slot,
            pid=os.getpid(),
            phase=phase,
            step=step,
            monotonic=time.monotonic(),
            pipeline_stage=stage_index,
            data_replica=replica,
        )
        atomic_json(path, state)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    emit("initializing", -1)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo",
        timeout=timedelta(seconds=config["collective_timeout"]),
    )
    try:
        groups = create_groups(world, pp)
        torch.manual_seed(config["seed"])
        full, data, metadata = build_workload(config)
        model = LlamaSegment(full, stage_index, pp)
        del full
        model.precision = config["precision"]
        policy = ActivationPolicy(
            model,
            rank=config["activation_rank"],
            seed=config["seed"],
            refresh=config["activation_refresh"],
            basis_mode=config["activation_basis"],
            process_group=groups["data"],
            source=groups["data_source"],
        )
        model.to(device).train()
        optimizer = make_optimizer(model, config)
        store = CheckpointStore(output / "checkpoints")
        saved = store.load()
        completed = 0
        fingerprint = semantic_config(config)
        root = Path(__file__).parent
        implementation = hashlib.sha256(
            b"".join(
                (root / name).read_bytes()
                for name in [
                    "pipeline_worker.py",
                    "pipeline.py",
                    "worker.py",
                    "workload.py",
                    "activation.py",
                    "optimizer.py",
                ]
            )
        ).hexdigest()
        asset_hash = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        versions = dict(
            torch=torch.__version__, transformers=importlib.metadata.version("transformers")
        )
        if saved:
            if (
                saved["schema"] != "native-pipeline-1"
                or saved["semantic_config"] != fingerprint
                or saved["implementation_hash"] != implementation
                or saved["workload_hash"] != asset_hash
                or saved["framework_versions"] != versions
            ):
                raise RuntimeError("pipeline semantics, source or assets changed across recovery")
            restore_state(model, optimizer, policy, saved["numerical_state"])
            completed = saved["completed_steps"]
        schedule = make_schedule(model, config, device, groups["pipeline"])

        def commit(version, expected):
            emit("checking_state", version)
            numerical = gather_state(
                model,
                optimizer,
                policy,
                output,
                epoch,
                version,
                during_stage_write=lambda: emit("writing_stage", version),
            )
            if rank == 0:
                state = dict(
                    schema="native-pipeline-1",
                    completed_steps=version,
                    numerical_state=numerical,
                    semantic_config=fingerprint,
                    implementation_hash=implementation,
                    workload_hash=asset_hash,
                    framework_versions=versions,
                    layout=dict(dp=world // pp, pp=pp),
                    randomness="Dropout disabled; stateless data and per-parameter projection keys",
                    schedule="GPipe; constant LR; commit at complete accumulation boundaries",
                )
                store.commit(
                    state,
                    version,
                    expected,
                    epoch,
                    before_publish=lambda: emit("publish_checkpoint", version),
                    during_write=lambda: emit("writing_checkpoint", version),
                )
            dist.barrier()
            emit("committed", version)

        if saved is None:
            commit(0, -1)
        roles = sorted(
            int(role) for role, owner in plan["mapping"].items() if owner == f"replica-{replica}"
        )
        if not roles:
            raise RuntimeError("pipeline replica has no logical data roles")
        degraded = plan["approximate_roles"] if config["takeover"] == "approximate" else []
        trained = 0
        train_seconds = 0.0
        checkpoint_seconds = 0.0
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        while completed < config["steps"]:
            stop = min(config["steps"], completed + config["checkpoint_every"])
            start_version = completed
            if rank == 0:
                store.recipe(completed, stop, degraded, epoch)
            dist.barrier()
            recipe = json.loads((store.root / "RECIPE.json").read_text())
            if recipe["start"] != completed or recipe["stop"] != stop:
                raise RuntimeError("transaction recipe mismatch")
            for step in range(completed, stop):
                emit("before_backward", step)
                sync()
                begin = time.perf_counter()
                if recipe["approximate_roles"]:
                    policy.prepare(step)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=device, dtype=torch.float64)
                for role in roles:
                    model.approximate = role in recipe["approximate_roles"]
                    batches = [
                        batch(config, data, step, role, micro, device)
                        for micro in range(config["accumulation"])
                    ]
                    losses = []
                    schedule.step(
                        arg_mbs=[(b["input_ids"],) for b in batches] if model.first else None,
                        target_mbs=[b["labels"] for b in batches] if model.last else None,
                        losses=losses,
                        return_outputs=False,
                    )
                    if model.last:
                        for item in losses:
                            loss += item.detach().double()
                emit("after_backward", step)
                reduce_gradients(model, groups)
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
                dist.all_reduce(loss)
                trained += 1
                train_seconds += elapsed.item()
                emit("after_optimizer", step)
                row = dict(
                    epoch=epoch,
                    rank=rank,
                    physical_slot=slot,
                    pipeline_stage=stage_index,
                    data_replica=replica,
                    logical_step=step,
                    logical_roles=roles,
                    approximate_roles=[r for r in roles if r in recipe["approximate_roles"]],
                    loss=loss.item(),
                    seconds=elapsed.item(),
                )
                with rows.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
            begin = time.perf_counter()
            commit(stop, start_version)
            checkpoint_seconds += time.perf_counter() - begin
            completed = stop
        sync()
        peaks = (
            dict(
                allocated=torch.cuda.max_memory_allocated(device),
                reserved=torch.cuda.max_memory_reserved(device),
            )
            if device.type == "cuda"
            else dict(allocated=None, reserved=None)
        )
        model.approximate = False
        model.eval()
        validation = torch.zeros((), device=device, dtype=torch.float64)
        begin = time.perf_counter()
        with torch.no_grad():
            for vb in range(config["validation_batches"]):
                batches = [
                    batch(
                        config,
                        data,
                        0,
                        0,
                        vb * config["accumulation"] + micro,
                        device,
                        validation=True,
                    )
                    for micro in range(config["accumulation"])
                ]
                logits = schedule.eval(
                    arg_mbs=[(b["input_ids"],) for b in batches] if model.first else None,
                    target_mbs=[b["labels"] for b in batches] if model.last else None,
                )
                if model.last:
                    labels = torch.cat([b["labels"] for b in batches], dim=0)
                    validation += torch.nn.functional.cross_entropy(
                        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                        labels[:, 1:].reshape(-1),
                    ).double()
        validation /= config["validation_batches"]
        dist.broadcast(validation, src=pp - 1)
        sync()
        atomic_json(
            output / f"result-epoch-{epoch}-rank-{rank}.json",
            dict(
                epoch=epoch,
                rank=rank,
                completed_steps=completed,
                attempted_steps_this_epoch=trained,
                training_seconds=train_seconds,
                checkpoint_seconds=checkpoint_seconds,
                validation_seconds=time.perf_counter() - begin,
                validation_loss=validation.item(),
                peak_training_bytes=peaks,
                local_worker_seconds=time.perf_counter() - started,
                workload=metadata,
                physical_world=world,
                pipeline_size=pp,
                data_parallel_size=world // pp,
                backend="torch.distributed.pipelining.ScheduleGPipe",
            ),
        )
        emit("done", completed)
    except BaseException as error:
        atomic_json(
            path,
            dict(
                job=plan["job"],
                epoch=epoch,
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
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    run(args.config, args.plan, args.output)
