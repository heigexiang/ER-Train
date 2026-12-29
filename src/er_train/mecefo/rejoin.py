"""Re-admit a replacement process at an agreed optimizer boundary."""

import os
import time
from math import prod


def standby(device, endpoint, control):
    """Check the original device in a fresh process while the survivors train."""
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    import torch
    import torch.distributed as dist

    from .application import _persistent_worker
    from .io import connect

    address, port, scope = endpoint
    store = dist.PrefixStore(scope, connect(address, port))
    if device:
        try:
            torch.cuda.set_device(0)
            probe = torch.ones(1, device="cuda")
            probe.add_(1)
            torch.cuda.synchronize()
            del probe
        except RuntimeError:
            # The supervisor retries in a clean CUDA context.
            return
    store.set("standby-ready", "1")
    try:
        # Answer a fresh challenge at the chosen boundary. A stale registration
        # left by a dead replacement must never trigger a change of membership.
        while not control.poll(0.05):
            if store.check(["standby-request"]):
                requested = store.get("standby-request")
                if device:
                    torch.cuda.synchronize()
                store.set("standby-ack", requested)
        args = control.recv()
    except EOFError:
        return
    _persistent_worker(args, control)


def boundary(live, step):
    """All survivors either continue or finish the same update before releasing PP."""
    store = live.store
    key = f"return/{step}"
    if store.add(key + "/arrived", 1) == len(live.active):
        ready = store.check(["standby-ready"])
        if ready:
            store.set("standby-request", str(step))
            deadline = time.monotonic() + 1
            ready = False
            while time.monotonic() < deadline:
                if store.check(["standby-ack"]) and int(store.get("standby-ack")) == step:
                    ready = True
                    break
                time.sleep(0.01)
        if ready:
            if int(store.get("version")) != step or any(
                int(value) != step
                for value in store.multi_get([f"applied/{s}" for s in live.active])
            ):
                raise RuntimeError("Disagreement on the version to hand back")
            store.set("rejoin", str(step))
        store.set(key, "return" if ready else "continue")
        store.delete_key(key + "/arrived")
    decision = store.get(key) == b"return"
    if store.add(key + "/read", 1) == len(live.active):
        store.delete_key(key)
        store.delete_key(key + "/read")
    return decision


def spawn_standby(ctx, slot, devices, endpoint, persistent, controls):
    """Replace only the failed worker, never a surviving trainer."""
    if slot in persistent:
        if persistent[slot].is_alive():
            return
        persistent[slot].join()
        persistent[slot].close()
        controls[slot].close()
    receive, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=standby, args=(devices[slot], endpoint, receive))
    proc.start()
    receive.close()
    persistent[slot] = proc
    controls[slot] = send


def hand_back(live, returning, outgoing, step):
    """The temporary owner sends the latest stage back on the rebuilt pipeline."""
    import torch.distributed as dist

    from .io import get, put

    engine = live.engine
    plan = engine.plan
    role, stage = divmod(returning, plan.pp)
    neighbor = plan.owners(role, returning)[stage]
    own_stage = engine.slot % plan.pp
    compact = plan.skip_attention_optimizer
    events = []
    if engine.slot in (neighbor, returning):
        source = engine.slot == neighbor
        if source:
            layout, (data, clocks) = outgoing
            put(live.store, "handback", dict(layout=layout, step=step, clocks=clocks.tolist()))
        else:
            layout = live.layout[stage]
            data, clocks = live.tensors[stage]
        meta = get(live.store, "handback")
        if meta["step"] != step or [(n, tuple(s)) for n, s in meta["layout"]] != layout:
            raise RuntimeError("Handback stage schema or version differs")
        if compact:
            # Both stages regain their complete Adam state from the exact replica below.
            width = sum(prod(shape) for _, shape in layout)
            payload = data[:width] if source else data[0]
        else:
            payload = data
        if source:
            dist.send(payload, dst=stage)
        else:
            dist.recv(payload, src=neighbor % plan.pp)
            if not compact:
                clocks.copy_(clocks.new_tensor(meta["clocks"]))
        events.append(
            dict(
                stage=stage,
                step=step,
                donor=neighbor,
                receiver=returning,
                component="parameters" if compact else "parameters_and_adam_moments",
                data_bytes=payload.numel() * payload.element_size(),
                role="donor" if source else "receiver",
            )
        )
    if compact and own_stage in (stage, neighbor % plan.pp):
        # Restore both moments and the per-parameter Adam clocks at the same committed step.
        source_role = next(r for r in range(plan.dp) if r != role)
        donor = plan.owners(source_role)[own_stage]
        data, clocks = live.tensors[own_stage]
        key = f"return-clocks/{own_stage}"
        if engine.slot == donor:
            put(live.store, key, clocks.tolist())
        options = dist.BroadcastOptions()
        options.rootRank = source_role
        engine.groups[own_stage].broadcast([data[1:]], options).wait()
        if engine.role == role:
            clocks.copy_(clocks.new_tensor(get(live.store, key)))
            events.append(
                dict(
                    stage=own_stage,
                    step=step,
                    donor=donor,
                    receiver=engine.slot,
                    component="adam_moments",
                    role="receiver",
                    data_bytes=data[1:].numel() * data.element_size(),
                )
            )
    live.synchronize()
    return events
