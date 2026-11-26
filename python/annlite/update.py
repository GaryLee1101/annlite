"""Insert, delete and compact: wrappers around the annlite_update tool (tools/update.cpp).

    annlite.update.insert("sift.idx", "new.fbin")             # ids continue after the largest id
    annlite.update.delete("sift.idx", [3, 17, 42], mode="log")
    annlite.update.compact("sift.idx")

Every call returns the tool's JSON statistics as a dict. Searchers that are already open do
not see the changes; reopen the index afterwards.
"""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .runner import find_tool


def _run(op, index, *args, timeout=None):
    cmd = [find_tool("annlite_update"), op, str(index), *[str(a) for a in args]]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or f"annlite_update exited with {p.returncode}")
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError("annlite_update printed no statistics")
    return json.loads(lines[-1])


def _common(buffer_mb, io_threads, direct):
    args = ["--buffer-mb", buffer_mb]
    if io_threads is not None:
        args += ["--io-threads", io_threads]
    if direct is not None:
        args += ["--direct", int(direct)]
    return args


def insert(index, vectors, first_id=None, buffer_mb=4.0, copies=None, eps=None, beam=None, io_threads=None, direct=None):
    """Insert the vectors of a bin file (or an array) of the index's dtype.

    first_id: id of the first new vector (default: largest existing id + 1).
    buffer_mb: vectors are applied and flushed in batches of about this much memory.
    copies: boundary copies placed per inserted vector (tool default 2, 0 = none).
    """
    with tempfile.TemporaryDirectory() as tmp:
        if not isinstance(vectors, (str, Path)):
            from .binio import write_bin

            path = Path(tmp) / "vectors.bin"
            write_bin(path, np.asarray(vectors))
        else:
            path = vectors
        args = ["--vectors", path, *_common(buffer_mb, io_threads, direct)]
        if first_id is not None:
            args += ["--first-id", int(first_id)]
        for flag, v in (("--copies", copies), ("--eps", eps), ("--beam", beam)):
            if v is not None:
                args += [flag, v]
        return _run("insert", index, *args)


def delete(index, ids, mode="log", buffer_mb=4.0, io_threads=None, direct=None):
    """Delete vectors by id. ids: a text file (one id per line), a .u32 file, or a sequence of ids.

    mode "log" appends 4 bytes per delete to dellog.bin; mode "flag" also sets the DELETED flag
    in the raw records (and writes their pages).
    """
    if mode not in ("log", "flag"):
        raise ValueError("mode must be 'log' or 'flag'")
    with tempfile.TemporaryDirectory() as tmp:
        if isinstance(ids, (str, Path)):
            path = ids
        else:
            path = Path(tmp) / "ids.u32"
            np.asarray(ids, dtype="<u4").tofile(path)
        return _run("delete", index, "--ids", path, "--mode", mode, *_common(buffer_mb, io_threads, direct))


def compact(index, raw=False, leaf=True, io_threads=None, direct=None):
    """Fold dellog.bin into tomb.bin (raw=True: also into the raw flags) and drop dead leaf entries."""
    args = _common(4.0, io_threads, direct)
    if raw:
        args.append("--raw")
    if not leaf:
        args.append("--no-leaf")
    return _run("compact", index, *args)


def mkidmap(index):
    """(Re)build idmap.bin from raw.bin; insert and delete create it when it is missing."""
    return _run("mkidmap", index)
