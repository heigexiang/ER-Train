"""Single-host TorchElastic supervisor with local checkpoint recovery.

The supervisor and checkpoint store must survive worker failures.
The replacement group starts with fresh communicators.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import psutil

from .placement import choose_pipeline_mesh, place_roles
from .processes import OwnedProcessTree
from .storage import CheckpointStore, atomic_json

DEFAULTS = dict(
    device="cpu",
    workload="tiny_llama",
    hidden=32,
    seed=19,
    backend="replicated",
    pp=1,
    layers=2,
    tied_embeddings=False,
    optimizer="momentum",
    lr=0.01,
    beta=0.9,
    rank=4,
    refresh=3,
    activation_rank=4,
    activation_refresh=3,
    activation_basis="weight_svd",
    logical_roles=2,
    initial_workers=2,
    max_roles_per_worker=2,
    micro_batch=1,
    accumulation=1,
    sequence_length=8,
    precision="fp32",
    steps=8,
    checkpoint_every=2,
    takeover="exact",
    validation_batches=2,
    collective_timeout=60,
    stall_timeout=90,
    startup_timeout=180,
    wall_time_limit=900,
    max_restarts=2,
    cpu_threads=1,
    checkpoint_keep=0,
    disk_reserve_gib=0,
)


def read_config(path):
    config = dict(DEFAULTS, **json.loads(Path(path).read_text()))
    if (
        not isinstance(config["checkpoint_keep"], int)
        or config["checkpoint_keep"] not in [0]
        and config["checkpoint_keep"] < 2
        or not isinstance(config["disk_reserve_gib"], (int, float))
        or not math.isfinite(config["disk_reserve_gib"])
        or config["disk_reserve_gib"] < 0
    ):
        raise ValueError(
            "checkpoint_keep is 0 or at least 2; disk reserve must be finite and nonnegative"
        )
    if config["checkpoint_keep"] and config["backend"] not in ["deepspeed", "megatron_core"]:
        raise ValueError("checkpoint retention currently requires a native backend")
    for key in [
        "logical_roles",
        "initial_workers",
        "max_roles_per_worker",
        "micro_batch",
        "accumulation",
        "sequence_length",
        "steps",
        "checkpoint_every",
        "validation_batches",
        "rank",
        "refresh",
        "activation_rank",
        "activation_refresh",
        "wall_time_limit",
        "stall_timeout",
        "startup_timeout",
    ]:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["device"] not in ["cpu", "cuda"] or config["precision"] not in ["fp32", "bf16"]:
        raise ValueError("only cpu/cuda and fp32/bf16 profiles are supported")
    if config["takeover"] not in ["exact", "approximate"]:
        raise ValueError("invalid takeover policy")
    if config["activation_basis"] not in ["weight_svd", "random"]:
        raise ValueError("invalid activation basis")
    if not 0 <= config["beta"] < 1 or config["lr"] <= 0 or config["max_restarts"] < 0:
        raise ValueError("invalid optimizer/recovery settings")
    if "golore_implementation" in config:
        if config["optimizer"] != "golore" or config["backend"] not in (
            "deepspeed",
            "megatron_core",
        ):
            raise ValueError(
                "Select a native backend and optimizer=golore for the requested GoLore implementation"
            )
        if config["golore_implementation"] not in ("projected", "factorized"):
            raise ValueError("golore_implementation must be projected or factorized")
    if "fault" in config:
        raise ValueError("Remove the unsupported 'fault' field from the training configuration")
    if config["backend"] in ("deepspeed", "megatron_core") and config["optimizer"] == "golore":
        config.setdefault("golore_implementation", "projected")
    if "golore_momentum_transfer" in config and (
        config.get("golore_implementation") != "projected"
        or config["golore_momentum_transfer"] not in ("upstream", "persistent")
    ):
        raise ValueError(
            "golore_momentum_transfer requires projected GoLore and upstream or persistent"
        )
    if config.get("fault_tolerant_strategy") not in (None, "none"):
        raise ValueError("Use ert-mecefo run for live recovery")
    if config.get("workload") not in ["tiny_llama", "causal_lm"]:
        raise ValueError("unsupported workload")
    if config["backend"] not in ["replicated", "pytorch_pipeline", "deepspeed", "megatron_core"]:
        raise ValueError("unsupported execution backend")
    if any(config.get(key, 1) != 1 for key in ["tp", "ep"]) or (
        config["backend"] == "replicated" and config["pp"] != 1
    ):
        raise ValueError(
            "replicated runtime is DP-only; TP/PP/EP require a different execution backend"
        )
    if (
        not isinstance(config["pp"], int)
        or config["pp"] < 1
        or not isinstance(config["layers"], int)
        or config["layers"] < 1
    ):
        raise ValueError("pipeline and layer counts must be positive integers")
    if config["backend"] in ["deepspeed", "megatron_core"]:
        if config["precision"] != "fp32":
            raise ValueError("native GoLore and momentum profiles require FP32")
        if config["activation_basis"] != "weight_svd":
            raise ValueError("native framework profiles require the declared weight-SVD policy")
        if config["initial_workers"] % config["pp"]:
            raise ValueError("native fixed PP must divide initial worker count")
        if config["backend"] == "megatron_core" and config["device"] != "cuda":
            raise ValueError("Megatron Core pipeline parallelism requires CUDA")
    if config["workload"] == "causal_lm":
        config["assets"] = str(Path(config["assets"]).resolve())
        if not (Path(config["assets"]) / "manifest.json").exists():
            raise ValueError("prepare local data/model assets before training")
        assets = Path(config["assets"])
        manifest = json.loads((assets / "manifest.json").read_text())
        if config.get("pretrained", False) and not manifest.get("includes_pretrained"):
            raise ValueError("pretrained weights are missing from prepared assets")
        for name, expected in manifest["files"].items():
            file = (assets / name).resolve()
            if not file.is_relative_to(assets):
                raise ValueError("Asset path outside the selected directory")
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected:
                raise ValueError("asset checksum mismatch: " + name)
    return config


def execution_slots(config, active, initial=False):
    if config["backend"] in ["deepspeed", "megatron_core"]:
        if len(active) % config["pp"]:
            raise ValueError("native worker count must preserve fixed PP")
        dp = len(active) // config["pp"]
        if config["logical_roles"] % dp:
            raise ValueError("native data-parallel degree must divide the logical role count")
        return [f"replica-{i}" for i in range(dp)], config["pp"]
    if config["backend"] != "pytorch_pipeline":
        return active, 1
    layers = config["layers"]
    if config["workload"] == "causal_lm":
        layers = json.loads((Path(config["assets"]) / "model/config.json").read_text())[
            "num_hidden_layers"
        ]
    dp, pp = choose_pipeline_mesh(
        len(active), config["pp"], config["logical_roles"], layers, initial
    )
    return [f"replica-{i}" for i in range(dp)], pp


def software_failure(state):
    if state.get("phase") != "error":
        return None
    message = state.get("message", "")
    if "out of memory" in message.lower() or state.get("exception") == "OutOfMemoryError":
        return "execution capacity exhausted: " + message
    if not any(
        word in message.lower()
        for word in ["nccl", "cuda", "connection", "peer", "timeout", "closed", "gloo"]
    ):
        return message
    return None


def _healthy(slot, timeout=20):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=slot)
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; x=torch.ones((8,8),device='cuda'); y=x@x; torch.cuda.synchronize(); assert y.sum().item()==512",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def run(config_path, output, slots, resume=False):
    config = read_config(config_path)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("output is not empty; choose a fresh directory or explicitly resume")
    output.mkdir(parents=True, exist_ok=True)
    (output / "status").mkdir(exist_ok=True)
    config_path = output / "run_config.json"
    if resume and config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("resume configuration changed")
    atomic_json(config_path, config)
    if (
        any(not s for s in slots)
        or len(slots) < config["initial_workers"]
        or len(set(slots)) != len(slots)
    ):
        raise ValueError("not enough distinct worker slots")
    initial_active = slots[: config["initial_workers"]]
    initial_execution, _ = execution_slots(config, initial_active, initial=True)
    if len(initial_execution) > config["logical_roles"]:
        raise ValueError("more initial workers than logical roles")
    job_path = output / "job.json"
    old_job = json.loads(job_path.read_text()) if job_path.exists() else None
    job = old_job["job"] if old_job else uuid.uuid4().hex
    initial_mapping = (
        old_job["initial_mapping"]
        if old_job
        else place_roles(config["logical_roles"], initial_execution, config["max_roles_per_worker"])
    )
    atomic_json(
        job_path,
        {
            "job": job,
            "device": config["device"],
            "initial_slots": slots,
            "initial_mapping": initial_mapping,
        },
    )
    store = CheckpointStore(output / "checkpoints")
    events_path = output / "events.jsonl"
    started = time.monotonic()
    restart = 0
    previous = {}
    quarantined = set()
    active = slots[: config["initial_workers"]]
    existing_epochs = list(output.glob("plan-*.json"))
    epoch = 1 + max((int(p.stem.split("-")[-1]) for p in existing_epochs), default=-1)

    def event(kind, **kwargs):
        with events_path.open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        kind=kind,
                        monotonic=time.monotonic(),
                        seconds=time.monotonic() - started,
                        epoch=epoch,
                        **kwargs,
                    )
                )
                + "\n"
            )

    failure = None
    process = None
    process_tree = None
    first_commits = []
    try:
        while True:
            if time.monotonic() - started > config["wall_time_limit"]:
                raise TimeoutError("job wall-time cap reached")
            execution, pp = execution_slots(config, active, initial=(epoch == 0))
            mapping = place_roles(
                config["logical_roles"], execution, config["max_roles_per_worker"], previous
            )
            counts = {slot: list(mapping.values()).count(slot) for slot in execution}
            approximate_roles = [
                int(role)
                for role, owner in mapping.items()
                if counts[owner] > 1 and initial_mapping[role] != owner
            ]
            # Preserve one exact role per surviving physical worker. In particular,
            # do not freeze all attention matrices after a 2->1 DP shrink.
            for owner in execution:
                hosted = sorted(int(role) for role, slot in mapping.items() if slot == owner)
                if hosted and all(role in approximate_roles for role in hosted):
                    approximate_roles.remove(hosted[0])
            plan = dict(
                job=job,
                epoch=epoch,
                slots=active,
                mapping=mapping,
                pipeline_size=pp,
                data_parallel_size=len(execution),
                approximate_roles=approximate_roles,
            )
            plan_path = output / f"plan-{epoch}.json"
            atomic_json(plan_path, plan)
            store.set_epoch(epoch)
            env = dict(
                os.environ,
                OMP_NUM_THREADS=str(config["cpu_threads"]),
                TOKENIZERS_PARALLELISM="false",
                CUDA_VISIBLE_DEVICES=",".join(active) if config["device"] == "cuda" else "",
                TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
                TORCH_FR_BUFFER_SIZE="4096",
            )
            if config["device"] == "cpu":
                # Use loopback for single-host CPU jobs to avoid repeated hostname
                # resolution when creating the PP/DP subgroups.
                env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
            if config["backend"] == "deepspeed":
                env["DS_ACCELERATOR"] = "cuda" if config["device"] == "cuda" else "cpu"
                env["LOCAL_SIZE"] = str(len(active))
            if config["backend"] == "megatron_core":
                env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
            worker_module = (
                "er_train.runtime.framework_worker"
                if config["backend"] in ["deepspeed", "megatron_core"]
                else "er_train.runtime.pipeline_worker"
                if config["backend"] == "pytorch_pipeline"
                else "er_train.runtime.worker"
            )
            # Let the rendezvous store bind and retain the free port. Probing a
            # port and closing it before torchrun creates a startup race.
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                f"--nproc-per-node={len(active)}",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1",
                f"--rdzv-id={job}-{epoch}",
                "--max-restarts=0",
                "--monitor-interval=0.1",
                "--module",
                worker_module,
                "--config",
                str(config_path),
                "--plan",
                str(plan_path),
                "--output",
                str(output),
            ]
            log = (output / f"launcher-{epoch}.log").open("w")
            process = subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            process_tree = OwnedProcessTree(process)
            event("workers_launched", pid=process.pid, slots=active, mapping=mapping)
            epoch_start = time.monotonic()
            starting_manifest = store.latest()
            restored_version = starting_manifest["version"] if starting_manifest else -1
            first_commit_recorded = False
            first_dead_slot = None
            software_error = None
            while process.poll() is None:
                process_tree.observe()
                now = time.monotonic()
                manifest = store.latest()
                if (
                    not first_commit_recorded
                    and manifest
                    and manifest["epoch"] == epoch
                    and manifest["version"] > max(0, restored_version)
                ):
                    record = dict(
                        epoch=epoch,
                        version=manifest["version"],
                        restored_version=restored_version,
                        seconds_since_launch=now - epoch_start,
                        seconds_since_job_start=now - started,
                    )
                    first_commits.append(record)
                    event(
                        "first_training_commit_observed",
                        **{k: v for k, v in record.items() if k != "epoch"},
                    )
                    first_commit_recorded = True
                states = []
                for path in (output / "status").glob(f"epoch-{epoch}-rank-*.json"):
                    try:
                        state = json.loads(path.read_text())
                    except (OSError, json.JSONDecodeError):
                        continue
                    if state.get("job") != job:
                        continue
                    states.append(state)
                    software_error = software_failure(state) or software_error
                    if (
                        state["phase"] not in ["done", "error"]
                        and not psutil.pid_exists(state["pid"])
                        and first_dead_slot is None
                    ):
                        first_dead_slot = state["slot"]
                initialized = len(states) == len(active)
                overdue = (
                    [
                        s
                        for s in states
                        if s["phase"] != "done"
                        and now - s["monotonic"]
                        > (
                            config["startup_timeout"]
                            if s["phase"] == "initializing"
                            else config["stall_timeout"]
                        )
                    ]
                    if initialized
                    else []
                )
                if overdue or (not initialized and now - epoch_start > config["startup_timeout"]):
                    event("watchdog_timeout", states=states)
                    process_tree.stop()
                    break
                if now - started > config["wall_time_limit"]:
                    raise TimeoutError("job wall-time cap reached")
                time.sleep(0.03)
            code = process.wait()
            process_tree.stop()
            # A fast failure can exit between two status polls. Drain final
            # worker errors before deciding whether another launch is sensible.
            for path in (output / "status").glob(f"epoch-{epoch}-rank-*.json"):
                state = json.loads(path.read_text())
                if state.get("job") == job:
                    software_error = software_failure(state) or software_error
            log.close()
            event("worker_group_exited", returncode=code)
            if code == 0:
                break
            if software_error:
                raise RuntimeError("worker software/numerical error: " + software_error)
            if restart >= config["max_restarts"]:
                raise RuntimeError("recovery attempt budget exhausted")
            bad = set()
            if config["device"] == "cuda":
                bad = {slot for slot in active if not _healthy(slot)}
            if not bad and first_dead_slot is not None:
                bad = {first_dead_slot}
            # A collective/network stall may be recoverable with a fresh group;
            # do not arbitrarily discard healthy GPUs to fix a software error.
            quarantined.update(bad)
            survivors = [slot for slot in active if slot not in quarantined]
            spares = [slot for slot in slots if slot not in active and slot not in quarantined]
            replacements = spares[: len(bad)]
            next_active = survivors + replacements
            if config["backend"] in ["deepspeed", "megatron_core"]:
                # Preserve the framework's PP partition. Any remaining healthy
                # surplus slot stays available as a standby.
                count = len(next_active) // config["pp"] * config["pp"]
                next_active = next_active[:count]
            if not next_active:
                raise RuntimeError("no healthy execution slot remains")
            next_execution, _ = execution_slots(config, next_active)
            place_roles(
                config["logical_roles"], next_execution, config["max_roles_per_worker"], mapping
            )
            event(
                "recovery_selected",
                quarantined=sorted(quarantined),
                next_slots=next_active,
                committed_version=store.latest()["version"] if store.latest() else None,
            )
            previous = mapping
            active = next_active
            restart += 1
            epoch += 1
        latest = store.latest()
        if latest is None or latest["version"] != config["steps"]:
            raise RuntimeError("workers exited without the target committed version")
        final_results = [
            json.loads(path.read_text())
            for path in output.glob(f"result-epoch-{epoch}-rank-*.json")
        ]
        if len(final_results) != len(active) or {r["rank"] for r in final_results} != set(
            range(len(active))
        ):
            raise RuntimeError("missing final worker result")
        if any(
            r["completed_steps"] != config["steps"] or not math.isfinite(r["validation_loss"])
            for r in final_results
        ):
            raise RuntimeError("incomplete progress or nonfinite validation loss")
        seconds = time.monotonic() - started
        tokens = (
            config["steps"]
            * config["logical_roles"]
            * config["micro_batch"]
            * config["sequence_length"]
            * config["accumulation"]
        )
        summary = dict(
            status="passed",
            job=job,
            restarts=restart,
            final_epoch=epoch,
            elapsed_seconds=seconds,
            committed_steps=latest["version"],
            committed_tokens=tokens,
            effective_tokens_per_end_to_end_second=tokens / seconds,
            quarantined_slots=sorted(quarantined),
            final_slots=active,
            takeover=config["takeover"],
            first_training_commits=first_commits,
            backend=config["backend"],
            storage_scope=(
                "native framework + all-stage checkpoint"
                if config["backend"] in ["deepspeed", "megatron_core"]
                else "all-stage canonical POSIX checkpoint"
                if config["backend"] == "pytorch_pipeline"
                else "replicated-state POSIX checkpoint"
            )
            + "; supervisor/storage survive worker failure",
        )
        atomic_json(output / "summary.json", summary)
        event("job_completed", committed_steps=latest["version"])
        return summary
    except BaseException as error:
        failure = str(error)
        event("job_failed", error=failure)
        atomic_json(
            output / "summary.json",
            dict(
                status="failed",
                error=failure,
                epoch=epoch,
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        raise
    finally:
        if process_tree is not None:
            process_tree.stop()


def main(argv=None):
    """Run a single-node training job with configured workers and checkpoints."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--slots",
        required=True,
        help="CUDA physical IDs or distinct CPU worker labels, comma separated",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run(
                args.config,
                args.output,
                [slot.strip() for slot in args.slots.split(",")],
                args.resume,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
