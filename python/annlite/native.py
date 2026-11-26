"""Python binding of the engine (ctypes over libannlite).

    index = annlite.Index("sift.idx", cache_mb=64)
    searcher = index.searcher()                    # one per thread
    ids = searcher.search(query, probe=[48], leaf_probe=192, rerank=90)
    ids = searcher.search(query, tuned=annlite.load_tuned("sift.idx/tuned.json"))
"""
import ctypes as C
import json
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

from .runner import find_library

_lib = None


class _Params(C.Structure):
    _fields_ = [("probe", C.POINTER(C.c_int)), ("nprobe", C.c_int), ("leaf_probe", C.c_int), ("rerank", C.c_int),
                ("k", C.c_int), ("slack", C.c_double), ("merge_gap", C.c_int), ("merge_max", C.c_int),
                ("merge_gap_raw", C.c_int)]


def _load():
    global _lib
    if _lib is not None:
        return _lib
    lib = C.CDLL(find_library())
    vp, cp = C.c_void_p, C.c_char_p
    lib.annlite_open.restype = vp
    lib.annlite_open.argtypes = [cp, C.c_size_t, C.c_int, C.c_char_p, C.c_size_t]
    lib.annlite_close.argtypes = [vp]
    for name, res in [("dim", C.c_int), ("size", C.c_uint64), ("is_uint8", C.c_int), ("route_levels", C.c_int),
                      ("resident_bytes", C.c_size_t)]:
        f = getattr(lib, f"annlite_{name}")
        f.restype, f.argtypes = res, [vp]
    lib.annlite_searcher_new.restype = vp
    lib.annlite_searcher_new.argtypes = [vp, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_char_p, C.c_size_t]
    lib.annlite_searcher_free.argtypes = [vp]
    lib.annlite_search.restype = C.c_int
    lib.annlite_search.argtypes = [vp, vp, C.POINTER(_Params), C.POINTER(C.c_uint32), C.c_char_p, C.c_size_t]
    _lib = lib
    return lib


@dataclass
class Tuned:
    """Search parameters and runtime options chosen by `annlite tune`."""
    probe: list
    leaf_probe: int
    rerank: int
    slack: float = 1.0
    io_mode: int = 0
    adc_workers: int = 0
    backend: str = "auto"
    pread_threads: int = 16
    arena_pages: int = 256
    merge_gap: int = -1
    merge_max: int = 8
    merge_gap_raw: int = 0
    extra: dict = field(default_factory=dict)


def load_tuned(path):
    """Read a tuned.json written by `annlite tune`."""
    t = json.loads(Path(path).read_text())
    p, r = t["params"], t.get("runtime", {})
    return Tuned(probe=p["probe"], leaf_probe=p["leaf_probe"], rerank=p["rerank"], slack=p.get("slack", 1.0),
                 io_mode=r.get("io_mode", 0), adc_workers=r.get("adc_workers", 0),
                 backend=r.get("backend", "auto"), pread_threads=r.get("pread_threads", 16),
                 arena_pages=r.get("arena_pages", 256), merge_gap=p.get("merge_gap", -1),
                 merge_max=p.get("merge_max", 8), merge_gap_raw=p.get("merge_gap_raw", 0))


def _err():
    return C.create_string_buffer(512)


class Index:
    def __init__(self, path, cache_mb=0.0, direct_io=True):
        self._lib = _load()
        err = _err()
        self._h = self._lib.annlite_open(str(path).encode(), int(cache_mb * 1048576), int(direct_io), err, len(err))
        if not self._h:
            raise RuntimeError(err.value.decode())
        self.dim = self._lib.annlite_dim(self._h)
        self.size = self._lib.annlite_size(self._h)
        self.dtype = np.dtype(np.uint8 if self._lib.annlite_is_uint8(self._h) else np.float32)
        self.route_levels = self._lib.annlite_route_levels(self._h)
        self.resident_bytes = self._lib.annlite_resident_bytes(self._h)

    def searcher(self, tuned=None, io_mode=0, arena_pages=256, adc_workers=0, backend="auto", pread_threads=16):
        """A per-thread searcher; create it in the thread that will use it.

        `tuned` (from load_tuned) supplies the runtime options chosen by `annlite tune`.
        """
        if tuned is not None:
            io_mode, arena_pages, adc_workers = tuned.io_mode, tuned.arena_pages, tuned.adc_workers
            backend, pread_threads = tuned.backend, tuned.pread_threads
        return Searcher(self, io_mode, arena_pages, adc_workers, backend, pread_threads)

    def close(self):
        if self._h:
            self._lib.annlite_close(self._h)
            self._h = None

    def __del__(self):
        self.close()


class Searcher:
    def __init__(self, index, io_mode=0, arena_pages=256, adc_workers=0, backend="auto", pread_threads=16):
        self._index = index
        self._lib = index._lib
        err = _err()
        be = {"auto": 0, "io_uring": 1, "pread": 2}[backend]
        self._h = self._lib.annlite_searcher_new(index._h, io_mode, arena_pages, adc_workers, be, pread_threads, err, len(err))
        if not self._h:
            raise RuntimeError(err.value.decode())

    def search(self, query, probe=None, leaf_probe=64, rerank=64, k=10, slack=1.0, merge_gap=-1, merge_max=8,
               merge_gap_raw=0, tuned=None):
        """Ids of the k nearest vectors of one query, nearest first."""
        if tuned is not None:
            probe, leaf_probe, rerank, slack = tuned.probe, tuned.leaf_probe, tuned.rerank, tuned.slack
            merge_gap, merge_max, merge_gap_raw = tuned.merge_gap, tuned.merge_max, tuned.merge_gap_raw
        elif probe is None:
            raise ValueError("pass probe=[...] (one width per routing level) or tuned=")
        q = np.ascontiguousarray(query, dtype=self._index.dtype)
        if q.shape != (self._index.dim,):
            raise ValueError(f"query must have {self._index.dim} values")
        arr = (C.c_int * max(len(probe), 1))(*probe)
        p = _Params(arr, len(probe), leaf_probe, rerank, k, slack, merge_gap, merge_max, merge_gap_raw)
        out = (C.c_uint32 * k)()
        err = _err()
        n = self._lib.annlite_search(self._h, q.ctypes.data_as(C.c_void_p), C.byref(p), out, err, len(err))
        if n < 0:
            raise RuntimeError(err.value.decode())
        return np.frombuffer(out, dtype=np.uint32, count=n).copy()

    def close(self):
        if self._h:
            self._lib.annlite_searcher_free(self._h)
            self._h = None

    def __del__(self):
        self.close()
