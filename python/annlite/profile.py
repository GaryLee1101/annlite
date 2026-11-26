"""Device profile: how the storage serves rounds of concurrent 4 KiB reads (docs/tuning.md)."""
import json
import os
import platform
import time
from pathlib import Path

from .runner import find_tool, iobench

WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
PROBE_NAME = ".annlite_probe.bin"


def _make_probe(path, size_gb):
    total = int(size_gb * (1 << 30))
    block = os.urandom(1 << 20)
    with open(path, "wb") as f:
        for i in range(total >> 20):
            f.write(block[i % 251:] + block[:i % 251])  # shifted copies; the device sees distinct data
        f.flush()
        os.fsync(f.fileno())


def profile(directory, size_gb=1.0, widths=WIDTHS, io_modes=(0, 1, 2), keep_probe=False, affinity=None, backend="auto"):
    """Measure the storage under `directory`; returns the profile dict.

    The probe file is created in `directory` (put it on the device that will hold the index)
    and removed afterwards. `affinity` pins the benchmark to one CPU, e.g. 2.
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    probe = d / PROBE_NAME
    find_tool("annlite_iobench")
    t0 = time.time()
    _make_probe(probe, size_gb)
    single = sqpoll = None
    if affinity is not None and hasattr(os, "sched_setaffinity"):
        cpu = int(affinity)
        single = {cpu}
        peers = os.sched_getaffinity(0) - single
        if peers:
            other = min(peers, key=lambda peer: (abs(peer - cpu), peer < cpu))
            sqpoll = {cpu, other}

    def pin(cpus):
        return (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
    try:
        rounds, info = iobench(probe, widths, io_mode=0, backend=backend, preexec=pin(single))
        modes = []
        for m in io_modes:
            # SQPOLL uses a kernel thread in addition to the busy-polling query thread.
            if m == 2 and single and not sqpoll:
                continue
            try:
                iobench(probe, [1], io_mode=m, backend=backend,
                        preexec=pin(sqpoll if m == 2 else single), timeout=120)
                modes.append(m)
            except Exception:
                pass
    finally:
        if not keep_probe:
            probe.unlink(missing_ok=True)
    return {
        "version": 1,
        "created": time.strftime("%F %T"),
        "host": {"system": platform.system(), "machine": platform.machine(), "release": platform.release(),
                 "cpus": os.cpu_count()},
        "storage": {"path": str(d), "probe_gb": size_gb},
        "io": {"backend": info["backend"], "direct": info["direct"], "modes": modes, "round_us": {str(w): rounds[w]["mean_us"] for w in widths},
               "p99_round_us": {str(w): rounds[w]["p99_us"] for w in widths}},
        "seconds": round(time.time() - t0, 1),
    }


def save(prof, path):
    Path(path).write_text(json.dumps(prof, indent=1))


def load(path):
    return json.loads(Path(path).read_text())
