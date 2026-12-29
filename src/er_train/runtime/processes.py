"""Track launcher descendants by PID/birth time, including detached workers."""

import time

import psutil


def _live(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class OwnedProcessTree:
    def __init__(self, launcher):
        self.launcher = launcher
        self.root = psutil.Process(launcher.pid)
        self.children = {}

    def observe(self):
        if _live(self.root):
            try:
                for child in self.root.children(recursive=True):
                    # psutil handles check birth time again before sending a
                    # signal, so a reused PID cannot become a cleanup target.
                    self.children[(child.pid, child.create_time())] = child
            except psutil.NoSuchProcess:
                pass

    def stop(self, grace=3.0):
        self.observe()
        signalled = set()

        def signal_new():
            for key, child in self.children.items():
                if key in signalled or not _live(child):
                    continue
                try:
                    if child.status() == psutil.STATUS_STOPPED:
                        child.kill()  # SIGTERM cannot be handled while stopped.
                    else:
                        child.terminate()
                except psutil.NoSuchProcess:
                    pass
                signalled.add(key)

        signal_new()
        if _live(self.root):
            try:
                self.root.terminate()
            except psutil.NoSuchProcess:
                pass
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            self.launcher.poll()  # Reap our direct child.
            self.observe()
            signal_new()
            if not any(_live(p) for p in [self.root, *self.children.values()]):
                break
            time.sleep(0.03)
        targets = [self.root, *self.children.values()]
        for child in targets:
            if _live(child):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        deadline = time.monotonic() + grace
        while any(_live(p) for p in targets) and time.monotonic() < deadline:
            self.launcher.poll()
            time.sleep(0.03)
        self.launcher.wait(timeout=max(grace, 0.1))
        remaining = [p.pid for p in targets if _live(p)]
        if remaining:
            raise RuntimeError(f"owned worker cleanup incomplete: {remaining}")
