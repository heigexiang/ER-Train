"""Train and checkpoint a pipeline with DeepSpeed or Megatron Core."""

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import shutil
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from .framework_state import merge, snapshot
from .retention import collect, write_budget
from .storage import CheckpointStore, atomic_bytes, atomic_json, state_digest
from .worker import semantic_config
from .workload import batch, build_workload


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(config_path, plan_path, output):
    cfg = json.loads(Path(config_path).read_text())
    plan = json.loads(Path(plan_path).read_text())
    output = Path(output)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    epoch = plan["epoch"]
    slot = plan["slots"][rank]
    pp = plan["pipeline_size"]
    status = output / "status" / f"epoch-{epoch}-rank-{rank}.json"
    rows = output / f"epoch-{epoch}-rank-{rank}.jsonl"
    current_step = -1
    backend = None
    device = torch.device("cuda", local) if cfg["device"] == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(cfg["cpu_threads"])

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
            pipeline_stage=backend.stage if backend else None,
            data_replica=backend.replica if backend else None,
        )
        atomic_json(status, state)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    emit("initializing", -1)
    try:
        if cfg["backend"] == "deepspeed":
            import deepspeed

            deepspeed.init_distributed(
                dist_backend="nccl" if device.type == "cuda" else "gloo",
                timeout=timedelta(seconds=cfg["collective_timeout"]),
            )
            from .deepspeed_backend import DeepSpeedBackend

            backend_type = DeepSpeedBackend
            framework_version = deepspeed.__version__
        else:
            dist.init_process_group("nccl", timeout=timedelta(seconds=cfg["collective_timeout"]))
            import megatron.core

            from .megatron_backend import MegatronBackend

            backend_type = MegatronBackend
            framework_version = megatron.core.__version__
        torch.manual_seed(cfg["seed"])
        full, data, metadata = build_workload(cfg)
        backend = backend_type(
            full, cfg, pp, emit=lambda phase: emit("after_backward", current_step)
        )
        del full
        roles = sorted(
            int(r) for r, owner in plan["mapping"].items() if owner == f"replica-{backend.replica}"
        )
        if len(roles) * cfg["accumulation"] != backend.gas:
            raise RuntimeError("native logical batch coverage mismatch")
        store = CheckpointStore(output / "checkpoints")
        saved = store.load()
        completed = 0
        root = Path(__file__).parent
        backend_source = (
            "deepspeed_backend.py" if cfg["backend"] == "deepspeed" else "megatron_backend.py"
        )
        files = [
            "framework_worker.py",
            "framework_state.py",
            "framework_policy.py",
            backend_source,
            "workload.py",
            "optimizer.py",
            "activation.py",
            "worker.py",
            "pipeline.py",
            "retention.py",
            "storage.py",
        ]
        fingerprint = dict(semantic_config(cfg), backend=cfg["backend"], pp=pp)
        if "golore_implementation" in cfg:
            files.append("golore_variants.py")
            group = backend.optimizer.param_groups[0]
            fingerprint["golore"] = {
                k: group[k]
                for k in (
                    "implementation",
                    "rule",
                    "sampler",
                    "random_from",
                    "beta2",
                    "eps",
                    "momentum_transfer",
                )
            }
        source_hash = hashlib.sha256(b"".join((root / n).read_bytes() for n in files)).hexdigest()
        asset_hash = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        versions = dict(
            torch=torch.__version__,
            transformers=importlib.metadata.version("transformers"),
            native=framework_version,
        )
        if saved:
            if (
                saved["schema"] != "native-framework-1"
                or saved["semantic_config"] != fingerprint
                or saved["implementation_hash"] != source_hash
                or saved["framework_versions"] != versions
                or saved["workload_hash"] != asset_hash
            ):
                raise RuntimeError("native recovery semantics, code, environment or assets changed")
            native = saved["native_checkpoint"]
            directory = output / native["root"]
            for name, digest in native["files"].items():
                if file_hash(directory / name) != digest:
                    raise RuntimeError("native checkpoint file checksum mismatch: " + name)
            client = backend.load(directory, native["tag"])
            completed = saved["completed_steps"]
            if client["completed_steps"] != completed:
                raise RuntimeError("native and published progress disagree")

        def maintenance(version, writing):
            error = None
            if rank == 0:
                try:
                    collect(
                        output,
                        cfg.get("checkpoint_keep", 0),
                        epoch,
                        after_delete=lambda path: emit("pruning_checkpoint", version),
                    )
                except Exception as exc:
                    error = "checkpoint retention failed: " + str(exc)
            message = [error]
            dist.broadcast_object_list(message, src=0)
            if message[0]:
                raise RuntimeError(message[0])
            if writing:
                count = torch.tensor(
                    sum(p.numel() * p.element_size() for p in backend.model.parameters()),
                    device=device,
                    dtype=torch.int64,
                )
                dist.all_reduce(count)
                required = write_budget(
                    count.item() // backend.dp, backend.dp, cfg.get("disk_reserve_gib", 0)
                )
                free = torch.tensor(
                    shutil.disk_usage(output).free if rank == 0 else 0,
                    device=device,
                    dtype=torch.int64,
                )
                dist.broadcast(free, src=0)
                if rank == 0:
                    with (output / "storage.jsonl").open("a") as log:
                        log.write(
                            json.dumps(
                                dict(
                                    epoch=epoch,
                                    version=version,
                                    free_bytes=free.item(),
                                    required_bytes=required,
                                )
                            )
                            + "\n"
                        )
                if free.item() < required:
                    raise RuntimeError(
                        "insufficient checkpoint disk capacity; latest complete version preserved"
                    )

        def commit(version, expected):
            emit("checking_state", version)
            maintenance(version, True)
            state = snapshot(backend)
            digest = state_digest(state)
            staged = output / "staged" / f"epoch-{epoch}-step-{version}-rank-{rank}.pt"
            stream = io.BytesIO()
            torch.save(state, stream)
            atomic_bytes(
                staged, stream.getvalue(), mid_write=lambda: emit("writing_stage", version)
            )
            infos = [None] * world
            dist.all_gather_object(
                infos, dict(stage=backend.stage, path=str(staged), digest=digest)
            )
            native_root = output / "framework-checkpoints" / f"epoch-{epoch}"
            tag = f"step-{version}"
            emit("native_checkpoint", version)
            backend.save(native_root, tag, dict(completed_steps=version))
            if rank == 0:
                stages = {}
                for info in infos:
                    if (
                        info["stage"] in stages
                        and stages[info["stage"]]["digest"] != info["digest"]
                    ):
                        raise RuntimeError("native DP replicas disagree before publication")
                    stages[info["stage"]] = info
                if sorted(stages) != list(range(pp)):
                    raise RuntimeError("native pipeline checkpoint is incomplete")
                states = []
                for info in stages.values():
                    value = torch.load(info["path"], map_location="cpu", weights_only=False)
                    if state_digest(value) != info["digest"]:
                        raise RuntimeError("staged native state changed")
                    states.append(value)
                files = {
                    p.relative_to(native_root).as_posix(): file_hash(p)
                    for p in (native_root / tag).rglob("*")
                    if p.is_file()
                }
                if not files:
                    raise RuntimeError("native framework wrote no checkpoint files")
                payload = dict(
                    schema="native-framework-1",
                    completed_steps=version,
                    numerical_state=merge(states),
                    semantic_config=fingerprint,
                    implementation_hash=source_hash,
                    workload_hash=asset_hash,
                    framework_versions=versions,
                    native_checkpoint=dict(
                        root=native_root.relative_to(output).as_posix(), tag=tag, files=files
                    ),
                    layout=dict(dp=backend.dp, pp=pp),
                    randomness="Dropout0; stateless logical data and projection keys",
                    checkpoint_scope="Native model/optimizer/policy plus fenced all-stage commit; fixed PP",
                )
                store.commit(
                    payload,
                    version,
                    expected,
                    epoch,
                    before_publish=lambda: emit("publish_checkpoint", version),
                    during_write=lambda: emit("writing_checkpoint", version),
                )
            dist.barrier()
            maintenance(version, False)
            dist.barrier()
            emit("committed", version)

        maintenance(completed, False)
        if saved is None:
            commit(0, -1)
        degraded = plan["approximate_roles"] if cfg["takeover"] == "approximate" else []
        train_seconds = 0.0
        checkpoint_seconds = 0.0
        trained = 0
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        while completed < cfg["steps"]:
            stop = min(cfg["steps"], completed + cfg["checkpoint_every"])
            start = completed
            if rank == 0:
                store.recipe(start, stop, degraded, epoch)
            dist.barrier()
            recipe = json.loads((store.root / "RECIPE.json").read_text())
            if recipe["start"] != start or recipe["stop"] != stop:
                raise RuntimeError("native transaction recipe changed")
            for current_step in range(start, stop):
                emit("before_backward", current_step)
                sync()
                begin = time.perf_counter()
                if recipe["approximate_roles"]:
                    backend.policy.prepare(current_step)
                batches = [
                    batch(cfg, data, current_step, role, micro, device)
                    for role in roles
                    for micro in range(cfg["accumulation"])
                ]
                modes = [
                    role in recipe["approximate_roles"]
                    for role in roles
                    for _ in range(cfg["accumulation"])
                ]
                loss = backend.train_step(batches, modes, recipe["approximate_roles"])
                sync()
                if not torch.isfinite(loss).all():
                    raise ValueError("nonfinite native training loss")
                elapsed = torch.tensor(
                    time.perf_counter() - begin, device=device, dtype=torch.float64
                )
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                train_seconds += elapsed.item()
                trained += 1
                emit("after_optimizer", current_step)
                row = dict(
                    epoch=epoch,
                    rank=rank,
                    physical_slot=slot,
                    pipeline_stage=backend.stage,
                    data_replica=backend.replica,
                    logical_step=current_step,
                    logical_roles=roles,
                    approximate_roles=[r for r in roles if r in recipe["approximate_roles"]],
                    approximate_layer_forwards=backend.policy.approximate_forwards,
                    loss=loss.item(),
                    seconds=elapsed.item(),
                )
                with rows.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
            begin = time.perf_counter()
            commit(stop, start)
            checkpoint_seconds += time.perf_counter() - begin
            completed = stop
        peaks = (
            dict(
                allocated=torch.cuda.max_memory_allocated(device),
                reserved=torch.cuda.max_memory_reserved(device),
            )
            if device.type == "cuda"
            else dict(allocated=None, reserved=None)
        )
        validation = 0.0
        begin = time.perf_counter()
        for vb in range(cfg["validation_batches"]):
            batches = [
                batch(cfg, data, 0, 0, vb * cfg["accumulation"] + micro, device, validation=True)
                for micro in range(cfg["accumulation"])
            ]
            validation += backend.validate(batches).item()
        validation /= cfg["validation_batches"]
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
                validation_loss=validation,
                peak_training_bytes=peaks,
                local_worker_seconds=time.perf_counter() - started,
                backend=cfg["backend"],
                workload=metadata,
                physical_world=world,
                pipeline_size=pp,
                data_parallel_size=backend.dp,
                native_framework_version=framework_version,
            ),
        )
        emit("done", completed)
    except BaseException as error:
        atomic_json(
            status,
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
