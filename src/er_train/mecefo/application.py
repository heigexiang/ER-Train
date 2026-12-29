"""Opt-in application entry point. Supervisors live outside the framework rank world."""

import json
import math
import multiprocessing as mp
import os
import signal
import time
import traceback
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import current_thread, main_thread

from .plan import STRATEGIES, default_storage, positive, resolve


@dataclass(frozen=True)
class BatchRequest:
    """A replayable range of dataset records, shared by all stages of one replica."""

    step: int
    replica: int
    first_sample: int
    microbatches: int
    micro_batch: int
    length: int


def _batches(provider, plan, step, replica, lost=None):
    import torch

    m = plan.model
    first, count = plan.sample_range(step, replica, lost)
    request = BatchRequest(step, replica, first, count, m.micro_batch, m.length)
    items = list(provider(request))
    if len(items) != count:
        raise ValueError("batch_provider returned the wrong number of microbatches")
    result = []
    for item in items:
        batch = {}
        for key in ("input_ids", "labels"):
            t = item[key]
            if t.dtype != torch.long or tuple(t.shape) != (m.micro_batch, m.length):
                raise ValueError(f"{key} must be int64 [micro_batch, sequence_length]")
            if key == "labels" and t is item["input_ids"]:
                batch[key] = batch["input_ids"]
            else:
                batch[key] = t.to(plan.device)
        result.append(batch)
    return result


def _snapshot(engine, store, active, leader, folder, step, source, previous):
    from er_train.runtime.storage import atomic_json

    from .io import get, put

    path = folder / f"step-{step}"
    outputs = engine.checkpoint(path, step) if engine.role == source else {}
    key = f"checkpoint/{step}/"
    put(store, key + str(engine.slot), outputs)
    if engine.slot == leader:
        parts = {}
        for slot in active:
            parts.update(get(store, key + str(slot)))
        if set(parts) != {str(j) for j in range(engine.plan.pp)}:
            raise RuntimeError("Incomplete logical-stage checkpoint")
        root = folder.parent
        latest = dict(step=step, shards=parts, directory=str(path.relative_to(root)))
        atomic_json(root / "latest.json", latest)
        store.set(key + "committed", "1")
        # Previous snapshots are internal restart images owned by this run.
        if previous is not None:
            import shutil

            shutil.rmtree(root / previous)
    store.wait([key + "committed"])
    return str(path.relative_to(folder.parent))


def _record_boundary(store, folder, active, engine, step, calls, live=None):
    """Time a completed update on each host after every live worker has finished it."""
    from er_train.runtime.storage import atomic_json

    key = f"measurement/{step}"
    if store.add(key + "/arrived", 1) == len(active):
        store.set(key + "/done", "1")
    store.wait([key + "/done"])
    if store.check(["peer_lost"]) and int(store.get("version").decode().split("/")[-1]) < step:
        raise InterruptedError("Timing boundary interrupted before commit")
    stamp = time.monotonic_ns()
    atomic_json(
        folder / f"boundary-{step}-{engine.slot}.json",
        dict(
            step=step,
            slot=engine.slot,
            monotonic_ns=stamp,
            pid=os.getpid(),
            tokens=step * engine.plan.tokens,
            approximate_layer_forwards=calls,
            **(live.shadow_metrics() if live and live.shadow else {}),
        ),
    )


def _write_final_manifest(root, store, active, pp, step):
    from er_train.runtime.storage import atomic_json

    from .io import get

    manifest = {}
    for slot in active:
        manifest.update(get(store, f"final-model/{slot}"))
    if set(manifest) != set(map(str, range(pp))):
        raise RuntimeError("Final model is missing a logical stage")
    root.mkdir(exist_ok=True)
    atomic_json(root / "manifest.json", dict(step=step, stages=manifest))


def _export_final_weights(engine, store, active, folder, step):
    """Write a requested final model once, after the final timing boundary."""
    import torch

    from .io import put, sha

    replica = (
        0
        if engine.lost is None or engine.plan.dp == 1
        else (engine.plan.losses(engine.lost)[-1] // engine.plan.pp + 1) % engine.plan.dp
    )
    root = folder.parent / "final-model"
    root.mkdir(exist_ok=True)
    shards = {}
    if engine.role == replica:
        for j in engine.stages:
            path = root / f"stage-{j}.pt"
            tmp = path.with_suffix(".partial")
            # A parameter view shares an allocation with Adam. Export independent tensors
            # so that serialization cannot include the unused optimizer storage.
            weights = {
                name: parameter.detach().to("cpu", copy=True)
                for name, parameter in engine.params[j].items()
            }
            torch.save(weights, tmp)
            del weights
            tmp.replace(path)
            shards[str(j)] = dict(
                node=engine.plan.host(engine.slot), file=path.name, sha256=sha(path)
            )
    put(store, f"final-model/{engine.slot}", shards)
    if engine.slot == min(
        s for s in active if engine.plan.host(s) == engine.plan.host(engine.slot)
    ):
        _write_final_manifest(root, store, active, engine.plan.pp, step)


def _persistent_worker(first, control):
    """A surviving trainer owns the same OS process until the job completes."""
    resident = {}
    try:
        while first is not None:
            first = _persistent_generation(first, control, resident)
    finally:
        control.close()


def _persistent_generation(first, control, resident):
    os.environ["CUDA_VISIBLE_DEVICES"] = first[4]
    if first[1].device == "cuda":
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
        if first[1].comm_timeout_seconds is not None:
            os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
        bounded = first[1].comm_timeout_seconds is not None
        os.environ.setdefault("TORCH_NCCL_USE_COMM_NONBLOCKING", "0" if bounded else "1")
        os.environ.setdefault("NCCL_COMM_BLOCKING", "1" if bounded else "0")
    from datetime import timedelta

    import torch.distributed as dist

    from .io import connect

    address, port, scope = first[11]
    initial = dist.PrefixStore(scope, connect(address, port))
    from threading import Event, Thread

    done = Event()

    def transition(phase):
        from er_train.runtime.storage import atomic_json

        atomic_json(
            first[0] / f"handoff-{first[2]}-{phase}.json",
            dict(slot=first[2], pid=os.getpid(), phase=phase, monotonic_ns=time.monotonic_ns()),
        )

    def interrupt_transport():
        # A dead peer can strand the training thread inside a collective.
        # Abort only after the last globally granted Adam update has finished locally.
        while not done.wait(0.025):
            if not initial.check(["peer_lost"]):
                continue
            engine = resident.get("engine")
            if engine is None:
                continue
            frozen = int(initial.get("version").decode().split("/")[-1])
            applied = f"applied/{engine.slot}"
            if not initial.check([applied]) or int(initial.get(applied)) != frozen:
                continue
            transition("comm-interrupt-start")

            def abort_dp():
                for group in tuple(engine.groups.values()):
                    group.abort()
                transition("dp-interrupted")

            if engine.plan.device == "cuda" and dist.is_initialized():
                # PP and DP use independent communicators. A blocked PP send can
                # keep a DP stream from making progress, and vice versa.
                dp_thread = Thread(target=abort_dp, daemon=True)
                dp_thread.start()
                if (
                    engine.plan.backend == "deepspeed"
                    and engine.plan.comm_timeout_seconds is not None
                ):
                    # The DeepSpeed schedule may still own Python communication
                    # state. Only its training thread should tear that state down.
                    dist.group.WORLD.abort()
                else:
                    dist.distributed_c10d._abort_process_group()
                transition("pp-interrupted")
                dp_thread.join()
            else:
                abort_dp()
                if dist.is_initialized():
                    dist.group.WORLD.abort()
                transition("pp-interrupted")
            return

    watch = Thread(target=interrupt_transport, daemon=True)
    watch.start()
    try:
        try:
            if _worker(*first, resident=resident) != "rejoin":
                return
            # Every participant has completed the agreed boundary. No failed
            # collective needs interrupting during a voluntary reconfiguration.
            done.set()
        except Exception:
            # A failed collective can return before the supervisor observes SIGKILL.
            try:
                initial.wait(
                    ["peer_lost"], timedelta(seconds=30 if os.getenv("ERT_FENCED_HOST") else 3)
                )
            except RuntimeError:
                raise
        args = control.recv()
        transition("noticed")
        watch.join(125)
        if watch.is_alive():
            raise TimeoutError("Training communication did not terminate")
        engine = resident.get("engine")
        if engine is None:
            raise RuntimeError("Training worker failed before model initialization")
        live = resident["live"]
        live.disarm()
        precision_state = (engine.loss_scale, engine.fp32_residual)
        lost = args[3]
        owners = engine.plan.owners(engine.role, lost)
        kept = {
            j: (live.layout[j], tensors)
            for j, tensors in live.tensors.items()
            if owners[j] == engine.slot
        }
        returning = args[7].get("returning")
        if returning is not None:
            j = returning % engine.plan.pp
            if j in live.tensors and owners[j] != engine.slot:
                resident["outgoing"] = (live.layout[j], live.tensors[j])
        backup = None
        if live.shadow is not None:
            from er_train.runtime.storage import atomic_json

            atomic_json(first[0] / f"shadow-{engine.slot}.json", live.shadow_metrics())
            snapshot = live.shadow.detach()
            if owners[snapshot.stage] == engine.slot:
                backup = snapshot
            del snapshot
            engine.shadow = live.shadow = None
        del live
        transition("release-dp-start")
        if returning is not None:
            engine.close_reduction_groups()
        else:
            engine.groups.clear()
        transition("released-dp")
        if engine.plan.backend == "megatron":
            from megatron.core import parallel_state

            parallel_state.destroy_model_parallel()
        transition("released-framework")
        if dist.is_initialized():
            if engine.plan.device == "cuda" and returning is None:
                dist.distributed_c10d._abort_process_group()
            else:
                dist.destroy_process_group()
        transition("released-pp")
        if engine.plan.backend == "deepspeed":
            import deepspeed.comm.comm as comm

            comm.cdb = None
        outgoing = resident.get("outgoing")
        resident.clear()
        resident["outgoing"] = outgoing
        del engine
        import gc

        gc.collect()
        transition("transport-closed")
        if (
            first[1].backend == "deepspeed"
            and first[1].device == "cuda"
            and first[1].comm_timeout_seconds is not None
        ):
            initial.set(f"closed-native/{first[2]}", "1")
            initial.wait(
                [
                    f"closed-native/{slot}"
                    for slot in range(first[1].total)
                    if slot not in first[1].losses(lost) and slot != returning
                ],
                timedelta(seconds=60),
            )
        resident["backup"] = backup
        resident["storage"] = kept
        resident["precision_state"] = precision_state
        return args
    finally:
        done.set()
        if watch.is_alive():
            watch.join(3)


def _worker(
    folder,
    plan,
    slot,
    lost,
    device,
    steps,
    interval,
    restart,
    batch_provider,
    model_provider,
    timing_steps,
    remote_store=None,
    use_live_replica=False,
    export_final_weights=False,
    resident=None,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    if plan.backend == "deepspeed":
        os.environ["DS_ACCELERATOR"] = plan.device
    else:
        os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    with ExitStack() as resources:
        log = resources.enter_context((folder / f"slot-{slot}.log").open("w", buffering=1))
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            import torch
            import torch.distributed as dist

            from er_train.runtime.storage import atomic_json

            from .io import get, put

            if plan.backend == "deepspeed":
                from .deepspeed import Engine
            else:
                from .megatron import Engine
            torch.set_num_threads(1)
            active = [s for s in range(plan.total) if s not in plan.losses(lost)]
            if remote_store is None:
                store = dist.FileStore(str(folder / "rendezvous"), -1)
            else:
                from . import network_storage
                from .io import connect

                address, port, scope = remote_store
                store = dist.PrefixStore(scope, connect(address, port))
            checkpoint = _snapshot if remote_store is None else network_storage.snapshot
            engine = resident.get("engine") if resident is not None else None
            reused = engine is not None
            retained_dp = resident.pop("groups", {}) if resident is not None else {}
            if reused:
                engine.reconnect_dp(store, lost, retained_dp)
            else:
                engine = Engine(
                    plan, slot, lost, store, model_provider=model_provider, retained_dp=retained_dp
                )
            if resident is not None:
                resident["engine"] = engine
            engine.external_model = model_provider is not None
            leader = active[0]
            source = 0 if lost is None else plan.losses(lost)[-1] // plan.pp
            start = 0 if restart is None else restart["step"]
            returning = restart.get("returning") if restart else None
            previous = None
            live = None
            if use_live_replica:
                from .live_replica import LiveReplica

                retained = resident.pop("storage", None) if resident is not None else None
                backup = resident.pop("backup", None) if resident is not None else None
                if reused:
                    live = resident["live"]
                    live.reconnect(store, active, lost, start)
                else:
                    outgoing = resident.pop("outgoing", None) if resident is not None else None
                    live = LiveReplica(
                        engine, store, active, lost, start, retained, backup, returning, outgoing
                    )
                    del outgoing
                del backup, retained
                if resident is not None:
                    resident["live"] = live
            if restart is not None:
                previous = restart.get("directory")
            if previous is not None:
                engine.restore(folder.parent / previous, restart["shards"], start)
            if restart is not None and plan.model.precision == "fp16_flash":
                precision_state = (engine.loss_scale, engine.fp32_residual)
                if resident is not None:
                    precision_state = resident.pop("precision_state", precision_state)
                put(store, f"resume-precision/{slot}", precision_state)
                states = [get(store, f"resume-precision/{s}") for s in active]
                engine.loss_scale = min(scale for scale, _ in states)
                if any(wide for _, wide in states):
                    engine.use_fp32_residual()
            if restart is not None and plan.backend == "deepspeed":
                engine.engine.global_steps = start
                engine.engine.global_samples = (
                    start * plan.model.micro_batch * plan.model.microbatches
                )
            if restart is not None and live:
                atomic_json(
                    folder / f"handoff-{slot}-state-ready.json",
                    dict(
                        slot=slot,
                        pid=os.getpid(),
                        monotonic_ns=time.monotonic_ns(),
                        committed_version=start,
                        stages=engine.stages,
                        reused_pipeline=reused,
                        transfers=[x for x in live.transfers if x["step"] == start],
                    ),
                )
            uid = str(torch.cuda.get_device_properties(0).uuid) if plan.device == "cuda" else "cpu"
            if live is not None and lost is None:
                put(store, f"seed/{slot}", live.digests(initial=returning is None))
            put(
                store,
                f"ready/{slot}",
                dict(
                    pid=os.getpid(),
                    device=uid,
                    stages=engine.stages,
                    reused_pipeline=reused,
                    reused_dp_stages=sorted(retained_dp),
                    **(
                        dict(optimizer_storage=live.state_usage())
                        if live and (plan.skip_attention_optimizer or plan.rejoin_after_steps)
                        else {}
                    ),
                ),
            )
            if slot == leader or (
                remote_store is not None and network_storage.local_leader(plan, active, slot)
            ):
                members = {s: get(store, f"ready/{s}") for s in active}
                if plan.device == "cuda" and len({v["device"] for v in members.values()}) != len(
                    active
                ):
                    raise ValueError("Duplicate training GPU")
                if live is not None and lost is None:
                    seeds = {}
                    for s in active:
                        for stage, digest in get(store, f"seed/{s}").items():
                            if seeds.setdefault(stage, digest) != digest:
                                raise RuntimeError(
                                    f"DP state differs before training stage {stage}"
                                )
                    if timing_steps:
                        atomic_json(folder / "initial-state.json", seeds)
                atomic_json(folder / "membership.json", members)
                store.set("go", "1")
            store.wait(["go"])
            if plan.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if restart is None and live is None:
                previous = checkpoint(engine, store, active, leader, folder, 0, source, None)
                if timing_steps and slot == leader:
                    initial = json.loads((folder.parent / "latest.json").read_text())
                    atomic_json(
                        folder / "initial-state.json",
                        {j: v["state"] for j, v in initial["shards"].items()},
                    )
            calls = 0
            loss_value = None
            if start in timing_steps and (live is None or (lost is None and returning is None)):
                _record_boundary(store, folder, active, engine, start, calls, live)
            for step in range(start + 1, steps + 1):
                batches = _batches(batch_provider, plan, step, engine.role, lost)
                if live is not None:
                    live.next_step = step
                if plan.model.precision == "fp16_flash":
                    # Keep weight casts across native pipeline microbatches; drop them after Adam updates.
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss, added = engine.train(step, batches=batches)
                else:
                    loss, added = engine.train(step, batches=batches)
                loss_value = loss.detach().item()
                if not math.isfinite(loss_value):
                    raise ValueError(f"Nonfinite loss at step {step}")
                calls += added
                if live is None and (step % interval == 0 or step == steps):
                    previous = checkpoint(
                        engine, store, active, leader, folder, step, source, previous
                    )
                if step in timing_steps:
                    _record_boundary(store, folder, active, engine, step, calls, live)
                if live is not None and store.check(["peer_lost"]):
                    raise InterruptedError("Peer lost after committed update")
                if (
                    live is not None
                    and lost is not None
                    and plan.rejoin_after_steps
                    and start + plan.rejoin_after_steps <= step < steps
                ):
                    from .rejoin import boundary

                    if boundary(live, step):
                        atomic_json(
                            folder / f"return-{slot}.json",
                            dict(
                                slot=slot,
                                pid=os.getpid(),
                                step=step,
                                stages=engine.stages,
                                optimizer_storage=live.state_usage(),
                                approximate_layer_forwards=calls,
                                last_loss=loss_value,
                            ),
                        )
                        return "rejoin"
            committed = None
            if live is not None:
                agreed = int(store.get("version"))
                applied = int(store.get(f"applied/{slot}"))
                if agreed != steps or applied != steps:
                    raise RuntimeError(
                        f"Adam update mismatch: committed={agreed}, applied={applied}, expected={steps}"
                    )
                committed = applied
            if export_final_weights:
                _export_final_weights(engine, store, active, folder, steps)
            atomic_json(
                folder / f"result-{slot}.json",
                dict(
                    slot=slot,
                    stages=engine.stages,
                    replica_microbatches=engine.counts,
                    sample_offset=sum(engine.counts[: engine.role]) * plan.model.micro_batch,
                    resumed_at=start,
                    completed=steps,
                    optimizer_committed_step=committed,
                    approximate_layer_forwards=calls,
                    last_loss=loss_value,
                    precision=plan.model.precision,
                    final_loss_scale=engine.loss_scale,
                    residual_dtype=(
                        "float32"
                        if engine.fp32_residual or plan.model.precision != "fp16_flash"
                        else "float16"
                    ),
                    fp16_retries=engine.scale_retries,
                    recompute_takeover_ffn=plan.model.recompute_takeover_ffn,
                    ffn_replays=sum(p.ffn_replay_calls for p in engine.policies.values()),
                    peak_cuda_bytes=(
                        torch.cuda.max_memory_allocated() if plan.device == "cuda" else None
                    ),
                    projection_rank=plan.model.projection_rank,
                    refresh_interval=plan.model.refresh,
                    last_projection_refresh={j: p.prepared for j, p in engine.policies.items()},
                    projection_refresh_steps={
                        j: p.refresh_steps for j, p in engine.policies.items()
                    },
                    flash_layer_calls=sum(
                        getattr(mod, "flash_calls", 0)
                        + (mod.calls if type(mod).__name__ == "CoreFlashAttention" else 0)
                        for mod in engine.model.modules()
                    ),
                    **(
                        dict(
                            live_transfers=live.transfers,
                            **(
                                dict(optimizer_storage=live.state_usage())
                                if plan.skip_attention_optimizer or plan.rejoin_after_steps
                                else {}
                            ),
                            **live.shadow_metrics(),
                            final_state=live.digests() if timing_steps else {},
                        )
                        if live
                        else {}
                    ),
                ),
            )
            engine.close_reduction_groups()
            dist.destroy_process_group()
        except BaseException:
            traceback.print_exc()
            raise


def _close(children):
    for p in children:
        if p.is_alive():
            p.terminate()
    end = time.monotonic() + 3
    for p in children:
        p.join(max(0, end - time.monotonic()))
        if p.is_alive():
            p.kill()
        p.join()
        p.close()


def _wait(store, keys, timeout):
    end = time.monotonic() + timeout
    while not store.check(keys):
        if store.check(["abort"]):
            from .io import get

            raise RuntimeError(get(store, "abort"))
        if time.monotonic() >= end:
            raise TimeoutError(f"Waiting for supervisors: {keys}")
        time.sleep(0.03)


def run_training(
    *,
    fault_tolerant_strategy=None,
    native_train,
    config,
    batch_provider,
    steps,
    output,
    checkpoint_interval=1,
    model_provider=None,
    startup_timeout=180,
    timing_steps=(),
):
    """Run at the application boundary, once per node when enabled.

    The disabled strategy calls native_train(). Choose 'mecefo' to reduce the
    backward work on overloaded stages or 'exact' for full computation.
    DeepSpeed also supports 'template_replan' and 'bamboo_eager'.
    Spawned workers must be able to import and unpickle the data and model
    providers. Live recovery uses a surviving data replica. File-based modes
    restart from shared storage or a checkpoint copied to each host.
    """
    config = dict(config)
    setting = config.pop("fault_tolerant_strategy", None)
    if fault_tolerant_strategy is None:
        fault_tolerant_strategy = setting
    elif setting is not None and setting != fault_tolerant_strategy:
        raise ValueError("Conflicting fault_tolerant_strategy values")
    if fault_tolerant_strategy in (None, "none"):
        return native_train()
    if fault_tolerant_strategy not in STRATEGIES:
        raise ValueError("Unknown fault_tolerant_strategy")
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError(
            "Start the enabled entry once per node, before torchrun/deepspeed creates GPU ranks"
        )
    if "takeover" in config and config["takeover"] != fault_tolerant_strategy:
        raise ValueError("Conflicting takeover and fault_tolerant_strategy")
    positive(steps, "steps")
    positive(startup_timeout, "startup_timeout")
    if any(type(i) is not int or not 0 <= i <= steps for i in timing_steps):
        raise ValueError("timing_steps must be integer boundaries in the training job")
    timing_steps = tuple(sorted(set(timing_steps)))
    export_final_weights = config.get("export_final_weights", False)
    if type(export_final_weights) is not bool:
        raise ValueError("export_final_weights must be a boolean")
    storage = config.pop(
        "checkpoint_storage",
        default_storage(fault_tolerant_strategy),
    )
    if storage == "live_replica":
        checkpoint_interval = None
    else:
        positive(checkpoint_interval, "checkpoint_interval")
    plan = resolve(dict(config, takeover=fault_tolerant_strategy, checkpoint_storage=storage))
    if plan.takeover == "bamboo_eager" and model_provider is not None:
        raise ValueError("bamboo_eager requires the built-in dense Llama layer specifications")
    fault_limit = config.get("max_live_failures", 1)
    replacement_id = os.getenv("ERT_REJOIN_RUN_ID")
    root = Path(output).resolve()
    node = int(os.environ.get("NODE_RANK", "0"))
    if not 0 <= node < len(plan.widths):
        raise ValueError("Invalid NODE_RANK")
    if replacement_id and (
        not plan.rejoin_after_steps or not os.getenv("ERT_FENCED_HOST") or not node
    ):
        raise ValueError("Host rejoin requires a configured, fenced non-coordinator host")
    hosts = len(plan.widths)
    if hosts > 1 and not all(k in os.environ for k in ("MASTER_ADDR", "MASTER_PORT", "NODE_RANK")):
        raise ValueError("Multi-node applications require NODE_RANK, MASTER_ADDR and MASTER_PORT")
    import torch

    from er_train.runtime.storage import atomic_json

    from .io import connect, get, put

    address = os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = int(os.environ.get("MASTER_PORT", 0))
    ctl = connect(address, port, node == 0)
    if node == 0 and port == 0:
        port = ctl.port

    def terminated(signum, frame):
        raise SystemExit(128 + signum)

    listen = (
        current_thread() is main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    )
    if listen:
        signal.signal(signal.SIGTERM, terminated)
    use_live_replica = storage == "live_replica"
    persistent = {}
    controls = {}
    try:
        if hosts > 1:
            if not replacement_id:
                put(ctl, f"storage-policy/{node}", storage)
            _wait(ctl, [f"storage-policy/{h}" for h in range(hosts)], startup_timeout)
            if any(get(ctl, f"storage-policy/{h}") != storage for h in range(hosts)):
                raise ValueError("Supervisors must agree on checkpoint_storage")
        if node == 0:
            root.mkdir(exist_ok=False, parents=True)
            token = uuid.uuid4().hex
            atomic_json(
                root / "run.json",
                dict(
                    token=token,
                    config=config,
                    strategy=fault_tolerant_strategy,
                    steps=steps,
                    checkpoint_interval=checkpoint_interval,
                    timing_steps=list(timing_steps),
                ),
            )
            put(ctl, "token", token)
        _wait(ctl, ["token"], startup_timeout)
        if storage != "shared":
            if node == 0:
                meta = json.loads((root / "run.json").read_text())
                meta["checkpoint_storage"] = storage
                atomic_json(root / "run.json", meta)
                put(ctl, "node-local-meta", meta)
            else:
                _wait(ctl, ["node-local-meta"], startup_timeout)
                metadata = get(ctl, "node-local-meta")
                if root.exists():
                    if json.loads((root / "run.json").read_text()) != metadata:
                        raise RuntimeError("Output directory belongs to another run")
                else:
                    root.mkdir(parents=True)
                    atomic_json(root / "run.json", metadata)
        meta = json.loads((root / "run.json").read_text())
        if (
            get(ctl, "token"),
            config,
            fault_tolerant_strategy,
            steps,
            checkpoint_interval,
            list(timing_steps),
        ) != (
            meta["token"],
            meta["config"],
            meta["strategy"],
            meta["steps"],
            meta["checkpoint_interval"],
            meta["timing_steps"],
        ):
            raise ValueError(
                "All supervisors need the same job settings and shared output directory"
            )
        fence = None
        if os.getenv("ERT_FENCED_HOST"):
            from .fenced_host import FencedHost

            fence = FencedHost(
                os.environ["ERT_FENCED_HOST"],
                plan.widths,
                node,
                root,
                ctl,
                meta["token"],
                storage,
                fault_limit,
            )
        n = plan.widths[node]
        devices = [""] * n
        if plan.device == "cuda":
            if torch.cuda.device_count() < n:
                raise ValueError("Not enough visible GPUs")
            devices = [str(torch.cuda.get_device_properties(i).uuid) for i in range(n)]
            devices = [v if v.startswith("GPU-") else "GPU-" + v for v in devices]
        if storage == "live_replica":
            import torch.distributed as dist

            from .live_replica import await_survivors, seal

        lost = None
        restart = None
        handback = None
        first_generation = 0
        if replacement_id:
            endpoint = (address, port, f"{meta['token']}/world/1")
            handback = fence.rejoin(
                replacement_id,
                endpoint,
                dict(zip(plan.local_slots(node), devices)),
                persistent,
                controls,
                startup_timeout,
            )
            restart = dict(step=handback["step"], returning=handback["slot"])
            replacement_id = None
            fence = None
            first_generation = 2
        for generation in range(
            first_generation, fault_limit + 1 + int(bool(plan.rejoin_after_steps))
        ):
            folder = root / f"generation-{generation}"
            folder.mkdir(exist_ok=True)
            prefix = f"g{generation}/"
            local = {}
            version_store = None
            if use_live_replica:
                version_store = dist.PrefixStore(f"{meta['token']}/world/{generation}", ctl)
                version_store.compare_set(
                    "version", "", str(0 if restart is None else restart["step"])
                )
            with ExitStack() as stack:
                if not use_live_replica:
                    stack.callback(_close, local.values())
                ctx = mp.get_context("spawn")
                for slot, dev in zip(plan.local_slots(node), devices):
                    if slot in plan.losses(lost):
                        continue
                    args = (
                        folder,
                        plan,
                        slot,
                        lost,
                        dev,
                        steps,
                        checkpoint_interval,
                        restart,
                        batch_provider,
                        model_provider,
                        timing_steps,
                        (address, port, f"{meta['token']}/world/{generation}")
                        if storage != "shared"
                        else None,
                        use_live_replica,
                        export_final_weights,
                    )
                    if use_live_replica and generation:
                        proc = persistent[slot]
                        if not proc.is_alive():
                            raise RuntimeError(f"Surviving trainer {slot} exited before handoff")
                        controls[slot].send(args)
                    elif use_live_replica:
                        recv, send = ctx.Pipe(duplex=False)
                        proc = ctx.Process(target=_persistent_worker, args=(args, recv))
                        proc.start()
                        recv.close()
                        persistent[slot] = proc
                        controls[slot] = send
                    else:
                        proc = ctx.Process(target=_worker, args=args)
                        proc.start()
                    local[slot] = proc
                can_return = bool(
                    plan.rejoin_after_steps
                    and lost is not None
                    and restart["step"] + plan.rejoin_after_steps < steps
                )
                next_probe = 0
                nonzero_since = None
                started = time.monotonic()
                while True:
                    if ctl.check(["abort"]):
                        raise RuntimeError(get(ctl, "abort"))
                    if can_return:
                        if version_store.check(["rejoin"]):
                            break
                        if plan.host(lost) == node and time.monotonic() >= next_probe:
                            from .rejoin import spawn_standby

                            endpoint = (address, port, f"{meta['token']}/world/{generation}")
                            spawn_standby(
                                ctx,
                                lost,
                                dict(zip(plan.local_slots(node), devices)),
                                endpoint,
                                persistent,
                                controls,
                            )
                            next_probe = time.monotonic() + 5
                    if fence is not None and generation == 0:
                        fence.poll()
                    killed = [s for s, p in local.items() if p.exitcode == -signal.SIGKILL]
                    if len(killed) > 1 or (killed and generation >= fault_limit):
                        raise RuntimeError("More than one training slot was lost")
                    if killed:
                        put(ctl, prefix + "loss/" + str(node), killed[0])
                        ctl.set(prefix + "fault", "1")
                    if ctl.check([prefix + "fault"]):
                        if fence is not None:
                            fence.apply_membership()
                        if use_live_replica:
                            frozen = seal(version_store)
                            version_store.set("peer_lost", "1")
                            for measured in timing_steps:
                                if measured >= frozen:
                                    version_store.set(f"measurement/{measured}/done", "1")
                            losses = [
                                get(ctl, prefix + "loss/" + str(h))
                                for h in range(hosts)
                                if ctl.check([prefix + "loss/" + str(h)])
                            ]
                            if len(losses) != 1:
                                raise RuntimeError("Expected one externally terminated rank")
                            await_survivors(
                                version_store,
                                [
                                    s
                                    for s in range(plan.total)
                                    if s not in plan.losses(lost) and s != losses[0]
                                ],
                                frozen,
                                startup_timeout,
                            )
                            restart = dict(step=frozen)
                        break
                    errors = {
                        s: p.exitcode for s, p in local.items() if p.exitcode not in (0, None)
                    }
                    if errors:
                        if nonzero_since is None:
                            nonzero_since = time.monotonic()
                        if time.monotonic() - nonzero_since > (30 if fence is not None else 2):
                            raise RuntimeError(f"Worker failed {errors}; see {folder}")
                    if all(p.exitcode == 0 for p in local.values()):
                        ctl.set(prefix + "done/" + str(node), "1")
                    if ctl.check(
                        [
                            prefix + "done/" + str(h)
                            for h in (fence.participants(hosts) if fence else range(hosts))
                        ]
                    ):
                        break
                    if (
                        local
                        and not (folder / "membership.json").exists()
                        and time.monotonic() - started > startup_timeout
                    ):
                        raise TimeoutError("Native workers did not register in time")
                    time.sleep(0.025)
            ctl.set(prefix + "closed/" + str(node), "1")
            _wait(
                ctl,
                [
                    prefix + "closed/" + str(h)
                    for h in (fence.participants(hosts) if fence else range(hosts))
                ],
                startup_timeout,
            )
            if can_return and version_store.check(["rejoin"]):
                from .live_replica import await_survivors, seal

                step = int(version_store.get("rejoin"))
                if seal(version_store) != step:
                    raise RuntimeError("A newer update raced the handback")
                await_survivors(
                    version_store,
                    [s for s in range(plan.total) if s != lost],
                    step,
                    startup_timeout,
                )
                handback = dict(
                    slot=lost,
                    step=step,
                    neighbor=plan.owners(lost // plan.pp, lost)[lost % plan.pp],
                )
                if node == 0 or storage != "shared":
                    atomic_json(folder / "rejoin.json", handback)
                if fence and fence.removed:
                    if node == 0:
                        put(ctl, "g1/handback", handback)
                    fence = None
                restart = dict(step=step, returning=lost)
                lost = None
                continue
            latest_path = root / "latest.json"
            if storage == "node_local":
                import torch.distributed as dist

                from .network_storage import published

                group = dist.PrefixStore(f"{meta['token']}/world/{generation}", ctl)
                committed = published(root, group)
                if committed is not None:
                    atomic_json(latest_path, committed)
                elif generation == 0:
                    raise RuntimeError("Workers exited before a common checkpoint became available")
            if use_live_replica:
                if not ctl.check([prefix + "fault"]):
                    restart = dict(step=steps)
            elif not latest_path.exists():
                raise RuntimeError(
                    "Worker exited before the initial model checkpoint was committed"
                )
            else:
                restart = json.loads(latest_path.read_text())
            if restart["step"] == steps and (
                not use_live_replica or not ctl.check([prefix + "fault"])
            ):
                if export_final_weights and use_live_replica and not local:
                    # The supervisor on the host that lost its only slot still returns a manifest.
                    _write_final_manifest(
                        root / "final-model",
                        version_store,
                        [slot for slot in range(plan.total) if slot not in plan.losses(lost)],
                        plan.pp,
                        steps,
                    )
                result = dict(
                    completed_steps=steps,
                    lost=lost,
                    generations=generation + 1,
                    **(dict(rejoined=handback) if plan.rejoin_after_steps else {}),
                    latest=restart.get("directory"),
                    checkpoint_storage=storage,
                    final_model="final-model/manifest.json" if export_final_weights else None,
                    strategy=fault_tolerant_strategy,
                )
                if node == 0:
                    atomic_json(root / "result.json", result)
                ctl.set("finished/" + str(node), "1")
                if node == 0:
                    _wait(
                        ctl,
                        [
                            "finished/" + str(h)
                            for h in (fence.participants(hosts) if fence else range(hosts))
                        ],
                        startup_timeout,
                    )
                return result
            losses = [
                get(ctl, prefix + "loss/" + str(h))
                for h in range(hosts)
                if ctl.check([prefix + "loss/" + str(h)])
            ]
            if len(losses) != 1 or generation >= fault_limit:
                raise RuntimeError("No unique recoverable worker failure")
            history = (*plan.losses(lost), losses[0])
            plan.losses(history)  # Reject an unsupported second loss before assigning any stage.
            lost = history[0] if len(history) == 1 else history
            if node == 0 or storage != "shared":
                atomic_json(
                    folder / "failure.json",
                    dict(
                        slot=losses[0],
                        failed_slots=list(history),
                        signal="PLATFORM_POD_REMOVED" if fence and fence.removed else "SIGKILL",
                        restart_step=restart["step"],
                    ),
                )
        raise RuntimeError("Recovery exhausted")
    except BaseException as exc:
        local_retirement = (
            isinstance(exc, SystemExit)
            and exc.code == 128 + signal.SIGTERM
            and os.getenv("ERT_FENCED_HOST")
            and node == json.loads(os.environ["ERT_FENCED_HOST"])["rank"]
        )
        # An unadmitted replacement cannot terminate the surviving job.
        if not local_retirement and not replacement_id:
            put(ctl, "abort", str(exc))
        raise
    finally:
        for conn in controls.values():
            conn.close()
        _close(persistent.values())
        if listen:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
