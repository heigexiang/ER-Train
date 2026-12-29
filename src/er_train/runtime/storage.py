"""Fenced single-writer POSIX store for a replicated training state.

Storage must survive worker/GPU failure. Node/disk loss requires an external replicated
filesystem. TP and EP checkpoints are not supported.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch


def atomic_bytes(path, data, mid_write=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            if mid_write:
                cut = len(data) // 2
                stream.write(data[:cut])
                stream.flush()
                mid_write()
                stream.write(data[cut:])
            else:
                stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2) + "\n").encode())


def state_digest(value):
    digest = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            tensor = x.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            digest.update(b"dict{")
            for key in sorted(x, key=lambda key: (type(key).__name__, repr(key))):
                visit(key)
                visit(x[key])
            digest.update(b"}")
        elif isinstance(x, (list, tuple)):
            digest.update(type(x).__name__.encode())
            for item in x:
                visit(item)
        else:
            digest.update((type(x).__name__ + ":" + repr(x)).encode())

    visit(value)
    return digest.hexdigest()


class CheckpointStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _locked(self):
        import fcntl

        stream = (self.root / ".lock").open("a+")
        fcntl.flock(stream, fcntl.LOCK_EX)
        return stream

    def set_epoch(self, epoch):
        with self._locked():
            atomic_json(self.root / "epoch.json", {"epoch": epoch})

    def _fence(self, epoch):
        if json.loads((self.root / "epoch.json").read_text())["epoch"] != epoch:
            raise RuntimeError("stale writer epoch")

    def latest(self):
        path = self.root / "LATEST.json"
        return json.loads(path.read_text()) if path.exists() else None

    def load(self):
        manifest = self.latest()
        if manifest is None:
            return None
        blob = (self.root / manifest["file"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != manifest["sha256"]:
            raise RuntimeError("checkpoint checksum mismatch")
        import io

        payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        if state_digest(payload) != manifest["state_digest"]:
            raise RuntimeError("checkpoint semantic digest mismatch")
        return payload

    def commit(self, payload, version, expected, epoch, before_publish=None, during_write=None):
        import io

        with self._locked():
            self._fence(epoch)
            latest = self.latest()
            current = latest["version"] if latest else -1
            semantic = state_digest(payload)
            if current == version:
                if latest["state_digest"] != semantic:
                    raise RuntimeError("conflicting duplicate commit")
                return latest
            if current != expected or version <= current:
                raise RuntimeError("stale checkpoint version")
            stream = io.BytesIO()
            torch.save(payload, stream)
            blob = stream.getvalue()
            checksum = hashlib.sha256(blob).hexdigest()
            name = f"state-{version:08d}-{checksum[:16]}.pt"
            atomic_bytes(self.root / name, blob, mid_write=during_write)
            manifest = dict(
                version=version, epoch=epoch, file=name, sha256=checksum, state_digest=semantic
            )
            record = dict(manifest)
            if "native_checkpoint" in payload:
                record["native_checkpoint"] = payload["native_checkpoint"]
            atomic_json(self.root / "commits" / f"{version:08d}.json", record)
            if before_publish:
                before_publish()
            atomic_json(self.root / "LATEST.json", manifest)
            return manifest

    def recipe(self, start, stop, approximate_roles, epoch):
        """The already prepared block wins across retries, including membership changes."""
        with self._locked():
            self._fence(epoch)
            path = self.root / "RECIPE.json"
            old = json.loads(path.read_text()) if path.exists() else None
            if old and old["start"] == start:
                if old["stop"] != stop:
                    raise RuntimeError("prepared transaction size changed")
                return old
            if old and old["start"] > start:
                raise RuntimeError("recipe is ahead of committed state")
            recipe = dict(start=start, stop=stop, approximate_roles=sorted(approximate_roles))
            atomic_json(path, recipe)
            return recipe
