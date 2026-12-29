"""Exclude an unavailable one-slot supervisor only after the platform confirms that its original workload is gone."""

import json
from pathlib import Path


class FencedHost:
    def __init__(self, expected, widths, node, root, ctl, token, storage, fault_limit):
        self.identity = json.loads(expected)
        self.host = self.identity["rank"]
        if type(self.host) is not int or not 0 < self.host < len(widths) or widths[self.host] != 1:
            raise ValueError("Fencing requires one slot on a non-coordinator host")
        if storage != "live_replica" or fault_limit != 1:
            raise ValueError("This adapter supports one fenced host with live replicas")
        for key in ("pod_uid", "job_uid", "pod", "job"):
            if not isinstance(self.identity.get(key), str) or not self.identity[key]:
                raise ValueError("Missing fenced workload identity")
        self.slot = sum(widths[: self.host])
        self.node = node
        self.root = Path(root)
        self.ctl = ctl
        self.token = token
        self.removed = False

    def poll(self):
        if self.node or self.removed:
            return
        p = self.root / "platform-fence.json"
        if not p.is_file():
            return
        receipt = json.loads(p.read_text())
        if (
            receipt["identity"] != self.identity
            or receipt["token"] != self.token
            or receipt["platform_job_suspended"] is not True
            or receipt["live_original_pod_uids"] != []
        ):
            raise ValueError("Unconfirmed or unrelated workload retirement")
        self.ctl.set("g0/retired-identity", json.dumps(self.identity))
        self.ctl.set("g0/fenced-host", str(self.host))
        self.ctl.set("g0/loss/" + str(self.host), json.dumps(self.slot))
        self.ctl.set("g0/fault", "1")

    def apply_membership(self):
        if self.removed or not self.ctl.check(["g0/fenced-host"]):
            return
        if int(self.ctl.get("g0/fenced-host")) != self.host:
            raise RuntimeError("Conflicting retired host")
        self.removed = True

    def participants(self, hosts):
        return [h for h in range(hosts) if not self.removed or h != self.host]

    def rejoin(self, run_id, endpoint, devices, persistent, controls, timeout):
        """Admit one new supervisor after external confirmation that the old one is gone."""
        import multiprocessing as mp
        import time
        import uuid

        from .application import _wait
        from .io import get
        from .rejoin import spawn_standby

        if run_id != self.token or self.host != self.node:
            raise ValueError("Replacement must match the original run and non-coordinator rank")
        _wait(self.ctl, ["g0/fenced-host", "g0/retired-identity"], timeout)
        self.apply_membership()
        if get(self.ctl, "g0/retired-identity") != self.identity:
            raise ValueError("Replacement does not match the retired workload")
        claim = uuid.uuid4().hex
        if self.ctl.compare_set("g1/candidate", "", claim).decode() != claim:
            raise RuntimeError("A replacement supervisor already holds this slot")
        start = time.monotonic()
        next_probe = start
        while not self.ctl.check(["g1/handback"]):
            if self.ctl.check(["abort"]):
                raise RuntimeError(get(self.ctl, "abort"))
            if self.ctl.check(["g1/done/0"]):
                raise RuntimeError("Training finished before a handback was possible")
            if time.monotonic() >= next_probe:
                spawn_standby(
                    mp.get_context("spawn"), self.slot, devices, endpoint, persistent, controls
                )
                next_probe = time.monotonic() + 5
            time.sleep(0.025)
        state = get(self.ctl, "g1/handback")
        if state["slot"] != self.slot:
            raise RuntimeError("Coordinator assigned a different returning slot")
        return state
