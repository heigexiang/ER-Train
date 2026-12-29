"""Fenced reclamation of this run's native checkpoints after durable publication."""

import hashlib
import json
import re
import shutil
from pathlib import Path

from .storage import CheckpointStore, atomic_json


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inside(root, path):
    path = Path(path)
    if path.resolve() != path.absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("checkpoint path escapes its owned run")
    return path


def native_folder(output, native):
    if not re.fullmatch(r"framework-checkpoints/epoch-\d+", native["root"]):
        raise ValueError("invalid native checkpoint root")
    if not re.fullmatch(r"step-\d+", native["tag"]):
        raise ValueError("invalid native checkpoint tag")
    return inside(output, output / native["root"] / native["tag"])


def collect(output, keep, epoch, after_delete=None):
    """Only call while all workers are parked, before starting another write."""
    if keep == 0:
        return dict(enabled=False)
    if keep < 2:
        raise ValueError("keep at least two complete versions")
    output = Path(output).resolve()
    store = CheckpointStore(output / "checkpoints")
    with store._locked():
        store._fence(epoch)
        latest = store.latest()
        if latest is None:
            return dict(enabled=True, retained_versions=[], removed_bytes=0)
        records = []
        for path in (store.root / "commits").glob("*.json"):
            record = json.loads(path.read_text())
            if record["version"] <= latest["version"]:
                records.append(record)
        records.sort(key=lambda value: value["version"], reverse=True)
        retained = records[:keep]
        if not retained or retained[0]["file"] != latest["file"]:
            raise RuntimeError("published checkpoint lacks a retention record")
        protected, native_paths = set(), set()
        # Validate both surviving versions before deleting anything.
        for record in retained:
            if Path(record["file"]).name != record["file"]:
                raise ValueError("invalid checkpoint filename")
            path = inside(output, store.root / record["file"])
            if checksum(path) != record["sha256"]:
                raise RuntimeError("retained canonical checkpoint checksum mismatch")
            protected.add(path)
            native = record.get("native_checkpoint")
            if native:
                folder = native_folder(output, native)
                for name, digest in native["files"].items():
                    file = inside(output, output / native["root"] / name)
                    if (
                        not file.resolve().is_relative_to(folder.resolve())
                        or checksum(file) != digest
                    ):
                        raise RuntimeError("retained native checkpoint checksum mismatch")
                native_paths.add(folder)
        candidates = [p for p in store.root.glob("state-*.pt") if p not in protected]
        candidates += list(store.root.glob(".pending-*"))
        candidates += list((output / "staged").glob("*.pt"))
        candidates += list((output / "staged").glob(".pending-*"))
        candidates += [
            p
            for p in (output / "framework-checkpoints").glob("epoch-*/step-*")
            if p not in native_paths
        ]
        candidates += [
            p
            for p in (store.root / "commits").glob("*.json")
            if p.stem not in {str(x["version"]).zfill(8) for x in retained}
        ]
        # Resolve the entire deletion set first, including corrupted symlinks.
        for path in candidates:
            inside(output, path)
        removed = 0
        for path in candidates:
            if path.is_dir():
                removed += sum(
                    p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink()
                )
                shutil.rmtree(path)
            else:
                removed += path.stat().st_size
                path.unlink()
            if after_delete:
                after_delete(path)
        result = dict(
            enabled=True, retained_versions=[r["version"] for r in retained], removed_bytes=removed
        )
        atomic_json(output / "retention.json", result)
        return result


def write_budget(model_bytes, dp, reserve_gib):
    # Dense FP32/ZeRO0 only. Allow up to 4 model-sized state sets (model,
    # optimizer incl. full-rank projection, activation bases), staged replicas,
    # native save, canonical save, and serialization slack.
    transient = int(model_bytes * 4 * (2 * dp + 1) * 1.1) + 64 * 2**20
    return transient + int(reserve_gib * 2**30)
