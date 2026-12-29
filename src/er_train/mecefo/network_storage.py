"""Publish one restart image per supervisor on nodes without a common checkpoint volume."""

import shutil
from pathlib import Path

import torch.distributed as dist

from er_train.runtime.storage import atomic_json

from .io import complete_shards, get, put


def local_leader(plan, active, slot):
    host = plan.host(slot)
    return slot == min(s for s in active if plan.host(s) == host)


def snapshot(engine, store, active, leader, folder, step, source, previous):
    plan = engine.plan
    slot = engine.slot
    node = plan.host(slot)
    root = folder.parent
    path = folder / f"step-{step}"
    path.mkdir(exist_ok=True)
    cp = dist.PrefixStore(f"checkpoint/{step}", store)
    # Healthy replicas on different nodes can provide identical semantic state. After
    # takeover the affected replica owns the approximation state needed for replay.
    if engine.lost is None:
        replica = next(
            (r for r in range(plan.dp) if all(plan.host(s) == node for s in plan.owners(r))),
            source,
        )
        donor = engine.role == replica
    else:
        donor = engine.role == source
    shards = engine.checkpoint(path, step) if donor else {}
    put(cp, f"slot/{slot}", {"shards": shards})
    relative = str(path.relative_to(root))
    if local_leader(plan, active, slot):
        rows = [get(cp, f"slot/{s}") if s in active else {"shards": {}} for s in range(plan.total)]
        manifest = complete_shards(plan, rows, node, path, cp)
        entry = dict(step=step, shards=manifest, directory=relative)
        atomic_json(path / "manifest.json", entry)
        cp.set(f"ready/{node}", "1")
        if slot == leader:
            cp.wait([f"ready/{n}" for n in range(len(plan.widths))])
            # All local copies and manifests are durable before this single publication.
            store.set("latest-directory", relative)
            cp.set("committed", "1")
        cp.wait(["committed"])
        atomic_json(root / "latest.json", entry)
        if previous is not None and previous != relative:
            shutil.rmtree(root / previous, ignore_errors=True)
        cp.set(f"visible/{node}", "1")
    cp.wait([f"visible/{node}"])
    return relative


def published(root, store):
    if not store.check(["latest-directory"]):
        return None
    import json

    name = store.get("latest-directory").decode()
    return json.loads((Path(root) / name / "manifest.json").read_text())
