"""Readers and writers for the `bin` vector format used by the ANN benchmarks.

A file is two int32 (count, dimension) followed by the row-major data. The element type
comes from the extension: .fbin float32, .u8bin / .bbin uint8, .ibin int32 (ground truth).
"""
from pathlib import Path

import numpy as np

_EXT = {".fbin": np.float32, ".u8bin": np.uint8, ".bbin": np.uint8, ".ibin": np.int32, ".i8bin": np.int8}


def dtype_of(path, dtype=None):
    if dtype is not None:
        return np.dtype(dtype)
    ext = Path(path).suffix
    if ext not in _EXT:
        raise ValueError(f"cannot infer the element type of {path}; pass dtype= (float32 or uint8)")
    return np.dtype(_EXT[ext])


def read_bin(path, dtype=None, mmap=True):
    """Rows of a bin file as an array (memory-mapped by default)."""
    dt = dtype_of(path, dtype)
    n, d = np.fromfile(path, dtype=np.int32, count=2)
    if mmap:
        return np.memmap(path, dtype=dt, mode="r", offset=8, shape=(int(n), int(d)))
    return np.fromfile(path, dtype=dt, offset=8).reshape(int(n), int(d))


def write_bin(path, array):
    a = np.ascontiguousarray(array)
    with open(path, "wb") as f:
        np.array(a.shape, dtype=np.int32).tofile(f)
        a.tofile(f)


def convert_int8_to_uint8(src, dst, chunk=1_000_000):
    """int8 data (e.g. SPACEV) to uint8 by adding 128; squared L2 distances are unchanged."""
    x = read_bin(src, np.int8)
    with open(dst, "wb") as f:
        np.array(x.shape, dtype=np.int32).tofile(f)
        for s in range(0, len(x), chunk):
            (x[s:s + chunk].astype(np.int16) + 128).astype(np.uint8).tofile(f)
