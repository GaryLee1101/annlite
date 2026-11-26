"""Locate the native tools and run them."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_tool(name):
    """annlite_bench / annlite_iobench: $ANNLITE_BIN, the build tree next to the sources, or PATH."""
    cands = []
    if os.environ.get("ANNLITE_BIN"):
        cands.append(Path(os.environ["ANNLITE_BIN"]) / name)
    cands += [ROOT / "build" / name, ROOT / "build" / "bin" / name]
    for c in cands:
        if c.exists():
            return str(c)
    p = shutil.which(name)
    if p:
        return p
    raise FileNotFoundError(f"{name} not found: build it (cmake -S . -B build && cmake --build build) or set ANNLITE_BIN")


def find_library():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    cands = []
    if os.environ.get("ANNLITE_BIN"):
        bin_dir = Path(os.environ["ANNLITE_BIN"])
        cands += [bin_dir / f"libannlite{suffix}", bin_dir.parent / "lib" / f"libannlite{suffix}"]
    cands += [ROOT / "build" / f"libannlite{suffix}", ROOT / "build" / "lib" / f"libannlite{suffix}"]
    for c in cands:
        if c.exists():
            return str(c)
    raise FileNotFoundError("libannlite not found: build it (cmake -S . -B build && cmake --build build) or set ANNLITE_BIN")


def bench(cfg, timeout=None):
    """Run annlite_bench on a config dict; returns one result dict per params entry."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
    try:
        p = subprocess.run([find_tool("annlite_bench"), f.name], capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(f.name)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or f"annlite_bench exited with {p.returncode}")
    return [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]


def iobench(path, widths, pages_per_read=1, io_mode=0, backend="auto", timeout=None, preexec=None):
    """Round latency for each width: ({width: {mean_us, p50_us, ...}}, {backend, direct})."""
    cmd = [find_tool("annlite_iobench"), str(path), str(pages_per_read), *[str(w) for w in widths],
           "--io-mode", str(io_mode), "--backend", backend]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, preexec_fn=preexec)
    if p.returncode:
        raise RuntimeError(p.stderr.strip())
    lines = p.stdout.strip().splitlines()
    keys = lines[0].split(",")
    out = {int(r.split(",")[0]): dict(zip(keys[1:], map(float, r.split(",")[1:]))) for r in lines[1:]}
    info = p.stderr.strip().split()  # "backend <name>, direct <0|1>"
    return out, {"backend": info[1].rstrip(","), "direct": info[3] == "1"}
