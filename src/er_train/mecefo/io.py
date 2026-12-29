import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path


def connect(host, port, server=False):
    import torch.distributed as dist

    return dist.TCPStore(host, port, None, server, timedelta(minutes=8), wait_for_workers=False)


def put(store, key, data):
    store.set(key, json.dumps(data))


def get(store, key):
    return json.loads(store.get(key))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def complete_shards(plan, rows, host, root, store):
    """Each node keeps one complete restart image. Transfer only missing stages."""
    root.mkdir(exist_ok=True)
    local_manifest = {}
    for j in range(plan.pp):
        key = str(j)
        copies = {plan.host(s): r["shards"][key] for s, r in enumerate(rows) if key in r["shards"]}
        if not copies or len({c["state"] for c in copies.values()}) != 1:
            raise ValueError(f"Missing or inconsistent donors for stage {j}")
        source = min(copies)
        missing = sorted(set(range(len(plan.widths))) - copies.keys())
        entry = copies.get(host, copies[source])
        path = root / f"stage-{j}.pt"
        prefix = f"copy/{j}/"
        if missing and host == source:
            size = path.stat().st_size
            put(store, prefix + "size", size)
            with path.open("rb") as stream:
                for i, buf in enumerate(iter(lambda: stream.read(2 << 20), b"")):
                    label = prefix + str(i)
                    store.set(label, buf)
                    store.wait([f"{label}/ack/{h}" for h in missing])
                    store.delete_key(label)
        if host in missing:
            size = get(store, prefix + "size")
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                for i in range((size + (2 << 20) - 1) // (2 << 20)):
                    label = prefix + str(i)
                    stream.write(store.get(label))
                    store.set(f"{label}/ack/{host}", "1")
                stream.flush()
                os.fsync(stream.fileno())
            if tmp.stat().st_size != size or sha(tmp) != entry["sha256"]:
                raise ValueError("Transferred stage failed checksum")
            tmp.replace(path)
        local_manifest[key] = entry
    return local_manifest
