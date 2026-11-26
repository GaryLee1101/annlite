"""Bounded-memory (out-of-core) index builder. Same index format as build.py.

The working memory is governed by `budget_mb` (chunk sizes, sample size, number of cells
processed at the same time), not by the number of vectors. The base file is read only with
explicit preads (never memory-mapped); temporary data are per-cell spill files holding u32
ids, and vectors are read back from the base file when a cell is processed.

  0  sample -> PQ codebook, coarse k-means (C cells)
  1  pass 1 (stream): nearest coarse cell, spill ids per cell
  2  per cell: fine k-means -> leaf centers
  3  in-memory IVF index over the leaf centers (stands in for the global HNSW of build.py)
  4  pass 2 (stream): nearest leaves; spill (id, leaf) per primary cell and boundary-copy
     candidates (leaf, ratio, slot, PQ code) per target cell
  5  per cell: split oversize leaves, boundary copies into spare slots in ratio order, PQ codes,
     pwrite raw records and leaf pages at their final offsets
  6  routing levels and root: build.build_routing over the final leaf centers
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .binio import dtype_of, write_bin
from .build import (HEADER, PAGE, BuildConfig, build_routing, default_coarse, default_pq_m, default_threads, log,
                    make_pages, split_to_pages)
from .ground_truth import pseudo_queries

COPY_BIT = 1 << 31          # top bit of the u32 raw slot marks a boundary copy
HNSW_QUANTIZER_MIN = 4096   # IVF lists above which the leaf-center index finds lists with HNSW


def _load_libc():
    """glibc's malloc_trim returns freed per-thread arenas to the OS (not available elsewhere)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        libc.malloc_trim
        return libc
    except (OSError, AttributeError, ImportError):
        return None


_LIBC = _load_libc()


def trim():
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


def peak_rss_mb():
    """Peak resident set of this process in MiB (0 where `resource` is unavailable)."""
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (ImportError, ValueError):
        return 0.0
    return r / (1 << 20) if sys.platform == "darwin" else r / 1024


def _read_exact(fd, view, off):
    """Fill the byte memoryview `view` from file offset `off`."""
    got, total = 0, len(view)
    preadv = getattr(os, "preadv", None)
    while got < total:
        if preadv is not None:
            r = preadv(fd, [view[got:]], off + got)
        else:
            buf = os.pread(fd, total - got, off + got)
            r = len(buf)
            view[got:got + r] = buf
        if r <= 0:
            raise EOFError("short read from the base file")
        got += r


def _pwrite_all(fd, buf, off):
    view = memoryview(buf).cast("B")
    while len(view):
        w = os.pwrite(fd, view, off)
        view, off = view[w:], off + w


class BaseFile:
    """Rows of a bin file through preads. Also looks like an array for ground_truth.pseudo_queries."""

    def __init__(self, path, dtype):
        n, d = np.fromfile(path, dtype=np.int32, count=2)
        self.n, self.d, self.dtype = int(n), int(d), np.dtype(dtype)
        self.row = self.d * self.dtype.itemsize
        if os.path.getsize(path) < 8 + self.n * self.row:
            raise ValueError(f"{path} is shorter than its header says ({self.n} x {self.d} {self.dtype})")
        self.fd = os.open(path, os.O_RDONLY)

    def close(self):
        os.close(self.fd)

    shape = property(lambda self: (self.n, self.d))
    __len__ = lambda self: self.n  # noqa: E731

    def read(self, s, e):
        out = np.empty((e - s, self.d), dtype=self.dtype)
        if e > s:
            _read_exact(self.fd, memoryview(out.reshape(-1).view(np.uint8)), 8 + s * self.row)
        return out

    def gather(self, ids):
        """Rows of the given ids, in the given order. Runs of consecutive ids are read at once."""
        ids = np.asarray(ids)
        out = np.empty((len(ids), self.d), dtype=self.dtype)
        if len(ids) == 0:
            return out
        rb = self.row
        mv = memoryview(out.reshape(-1).view(np.uint8))
        order = np.argsort(ids, kind="stable")
        sid = ids[order].astype(np.int64)
        brk = np.nonzero(np.diff(sid) != 1)[0] + 1
        starts = np.concatenate([[0], brk]).tolist()
        ends = np.concatenate([brk, [len(sid)]]).tolist()
        offs = (8 + sid[starts] * rb).tolist()
        dest = order.tolist()
        for a, b, off in zip(starts, ends, offs):
            if b - a == 1:
                _read_exact(self.fd, mv[dest[a] * rb:(dest[a] + 1) * rb], off)
            else:
                tmp = np.empty(((b - a), rb), dtype=np.uint8)
                _read_exact(self.fd, memoryview(tmp.reshape(-1)), off)
                out[order[a:b]] = tmp.view(self.dtype).reshape(b - a, self.d)
        return out

    def __getitem__(self, key):
        if isinstance(key, slice):
            s, e, _ = key.indices(self.n)
            return self.read(s, e)
        return self.gather(key)


class Buckets:
    """Per-cell lists of records. Pieces are buffered in memory; when the buffer exceeds `cap`
    bytes every cell's pieces are appended to its spill file. take() returns file part + buffer,
    i.e. the records in arrival order."""

    def __init__(self, tmp, name, ncell, cap, dtype):
        self.tmp, self.name, self.cap, self.dtype = tmp, name, cap, np.dtype(dtype)
        self.ncell = ncell
        self.parts = [[] for _ in range(ncell)]
        self.used = 0
        self.spilled = 0                      # cumulative bytes written to spill files
        self.has_file = np.zeros(ncell, dtype=bool)
        self.lock = threading.Lock()

    def path(self, c):
        return self.tmp / f"{self.name}_{c}.bin"

    def add(self, cells, recs):
        """recs sorted by cell (cells ascending)."""
        b = np.searchsorted(cells, np.arange(self.ncell + 1))
        for c in np.nonzero(np.diff(b))[0].tolist():
            seg = recs[b[c]:b[c + 1]].copy()
            self.parts[c].append(seg)
            self.used += seg.nbytes + 128     # array header and list slot count too
        if self.used > self.cap:
            self.flush()

    def flush(self):
        for c in range(self.ncell):
            if self.parts[c]:
                arr = np.concatenate(self.parts[c])
                with open(self.path(c), "ab") as f:
                    f.write(arr.view(np.uint8))
                self.spilled += arr.nbytes
                self.has_file[c] = True
                self.parts[c] = []
        self.used = 0

    def take(self, c):
        with self.lock:
            parts, self.parts[c] = self.parts[c], []
            self.used -= sum(p.nbytes + 128 for p in parts)
        nf = 0
        p = self.path(c)
        if self.has_file[c]:
            nf = os.path.getsize(p) // self.dtype.itemsize
        out = np.empty(nf + sum(len(x) for x in parts), dtype=self.dtype)
        if nf:
            with open(p, "rb") as f:
                f.readinto(memoryview(out[:nf].view(np.uint8)))
            os.unlink(p)
        pos = nf
        for x in parts:
            out[pos:pos + len(x)] = x
            pos += len(x)
        return out


class MemGate:
    """Counting semaphore on bytes: a task waits until its estimated working set fits the budget."""

    def __init__(self, cap):
        self.cap, self.used, self.cv = cap, 0, threading.Condition()

    def acquire(self, nbytes):
        nbytes = min(int(nbytes), self.cap)
        with self.cv:
            while self.used + nbytes > self.cap:
                self.cv.wait()
            self.used += nbytes
        return nbytes

    def release(self, nbytes):
        with self.cv:
            self.used -= nbytes
            self.cv.notify_all()


def train_pq(faiss, x, m, threads):
    """Product quantizer (8 bits) with its m independent sub-quantizers trained in parallel."""
    d = x.shape[1]
    dsub = d // m

    def train_sub(j):
        faiss.omp_set_num_threads(1)
        k = faiss.Kmeans(dsub, 256, niter=25, seed=1234)
        k.train(np.ascontiguousarray(x[:, j * dsub:(j + 1) * dsub]))
        return k.centroids

    with ThreadPoolExecutor(min(threads, 4)) as pool:      # each worker costs ~10 MB; more does not speed it up
        cb = list(pool.map(train_sub, range(m)))
    faiss.omp_set_num_threads(threads)
    pq = faiss.ProductQuantizer(d, m, 8)
    faiss.copy_array_to_vector(np.stack(cb).astype(np.float32).ravel(), pq.centroids)
    pq.set_derived_values()
    return pq


def pages_for(size, cap):
    """Pages after the recursive halving of build.split_to_pages."""
    if size <= cap:
        return 1
    h = size // 2
    return pages_for(h, cap) + pages_for(size - h, cap)


def build_lowmem(base, out, dtype=None, cfg=None, budget_mb=1024, tmp=None, pseudo=500, cache_frac=0.1):
    """Build an index of the vectors in `base` into `out` with working memory of about `budget_mb`.

    `tmp` is a directory for spill files (default: next to `out`); they are removed at the end.
    `cache_frac` (fraction of the budget buffered per spill file set before it is written; 0 = always
    spill) is meant for tests.
    """
    import faiss

    t_start = time.time()
    cfg = cfg or BuildConfig()
    T = cfg.threads or default_threads()
    faiss.omp_set_num_threads(T)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dt = dtype_of(base, dtype)
    if dt not in (np.dtype(np.uint8), np.dtype(np.float32)):
        raise ValueError("vectors must be uint8 or float32 (convert int8 data with `annlite convert`)")
    src = BaseFile(base, dt)
    n, d, elem = src.n, src.d, dt.itemsize
    if n >= 1 << 31:
        raise ValueError("at most 2^31 - 1 vectors (the top bit of a raw slot marks boundary copies)")
    m = cfg.pq_m or default_pq_m(d)
    if d % m:
        raise ValueError(f"pq_m={m} does not divide the dimension {d}")
    cfg = BuildConfig(**{**asdict(cfg), "pq_m": m, "coarse": cfg.coarse or default_coarse(n), "threads": T})
    entry = 4 + m
    kp = cfg.leaf_node_pages
    per = (PAGE - HEADER) // entry            # entries per page
    cap = kp * per                            # entries per leaf node
    rec_bytes = d * elem + 4
    per_raw = PAGE // rec_bytes
    if per_raw < 1:
        raise ValueError(f"a vector of {d} x {dt} does not fit a {PAGE}-byte page")
    nraw_pages = (n + per_raw - 1) // per_raw
    K, eps, avg = max(1, cfg.leaf_maxrep), cfg.leaf_eps, cfg.leaf_avg
    budget = int(budget_mb * (1 << 20))
    work = Path(tempfile.mkdtemp(prefix="annlite_lowmem_", dir=_ensure_dir(tmp or out.parent)))
    phases = {}
    mark = [time.time()]

    def phase(name):
        now = time.time()
        phases[name] = dict(seconds=round(now - mark[0], 2), peak_rss_mb=round(peak_rss_mb()))
        mark[0] = now
        log("phase", name, phases[name])

    try:
        # ---- sizing: everything below follows from the budget
        est = int(1.25 * max(8 * d + d * elem + 16,           # cell k-means: float32 copies + gathered rows
                             d * elem + 2 * m + 160))         # cell write: rows, codes, id arrays, pages
        gate_cap = int(0.4 * budget)
        cell_cap = max(1000, gate_cap // est // 2)            # vectors per average cell
        C = max(cfg.coarse, -(-n // cell_cap))
        per_row = int(1.5 * d * (elem + 4)) + 12 * K + 3 * (K - 1) * (16 + m) + 64
        chunk = int(np.clip(0.1 * budget / per_row, 2048, 1_000_000))
        ssz = min(n, max(39 * C, min(int(0.12 * budget / (4 * d)), max(256 * C, 200_000))))
        bucket_cap = int(cache_frac * budget)
        log(f"lowmem build n={n} d={d} {dt} budget={budget_mb} MB threads={T}: "
            f"{C} coarse cells (~{n // C} vectors), chunk {chunk}, sample {ssz}, leaf capacity {cap}")

        # ---- 0. sample, PQ codebook, coarse k-means
        rng = np.random.default_rng(cfg.seed)
        sid = np.sort(rng.choice(n, ssz, replace=False))
        sf = src.gather(sid).astype(np.float32, copy=False)
        km = faiss.Kmeans(d, C, niter=20, seed=cfg.seed, max_points_per_centroid=max(256, -(-ssz // C)))
        km.train(sf)
        cidx = faiss.IndexFlatL2(d)
        cidx.add(km.centroids)
        del km
        pq = train_pq(faiss, sf if ssz <= 200_000 else sf[np.random.default_rng(1).choice(ssz, 200_000, replace=False)], m, T)
        del sf
        faiss.vector_to_array(pq.centroids).astype(np.float32).tofile(out / "pq.bin")
        phase("0_sample_pq_coarse")

        # ---- 1. pass 1: coarse assignment, spill the ids of every cell
        B1 = Buckets(work, "c1", C, bucket_cap, "<u4")
        csize = np.zeros(C, dtype=np.int64)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            xf = src.read(s, e).astype(np.float32, copy=False)
            asg = cidx.search(xf, 1)[1][:, 0]
            o = np.argsort(asg, kind="stable")
            B1.add(asg[o], (o + s).astype("<u4"))
            csize += np.bincount(asg, minlength=C)
            del xf, o
        del cidx
        phase("1_pass1_coarse_spill")

        # ---- 2. per cell: fine k-means into leaf centers
        kcnt = np.where(csize > 0, np.minimum(csize, np.maximum(1, np.round(csize / avg))), 0).astype(np.int64)
        koff = np.concatenate([[0], np.cumsum(kcnt)])
        nk = int(koff[-1])
        in_mem_limit = 0.1 * budget
        if nk * d * 4 > in_mem_limit:
            centers = np.lib.format.open_memmap(str(work / "centers.npy"), mode="w+", dtype=np.float32, shape=(nk, d))
        else:
            centers = np.empty((nk, d), dtype=np.float32)
        gate = MemGate(gate_cap)

        def cell_centers(c):
            if csize[c] == 0:
                return
            got = gate.acquire(csize[c] * est)
            try:
                faiss.omp_set_num_threads(1)
                pts = src.gather(B1.take(c)).astype(np.float32, copy=False)
                k = int(kcnt[c])
                if k == 1:
                    centers[koff[c]:koff[c + 1]] = pts.mean(axis=0, keepdims=True)
                else:
                    sub = faiss.Kmeans(d, k, niter=10, seed=cfg.seed + c, max_points_per_centroid=1 << 20)
                    sub.train(pts)
                    centers[koff[c]:koff[c + 1]] = sub.centroids
                del pts
            finally:
                gate.release(got)
            trim()

        with ThreadPoolExecutor(T) as pool:
            list(pool.map(cell_centers, np.argsort(-csize).tolist()))   # biggest cells first
        faiss.omp_set_num_threads(T)
        phase("2_cell_leaf_centers")

        # ---- 3. IVF over the leaf centers: the descent structure of pass 2
        G = max(1, int(round(nk / 85)))
        trs = np.sort(np.random.default_rng(3).choice(nk, min(nk, G * 64), replace=False))
        gk = faiss.Kmeans(d, G, niter=10, seed=cfg.seed + 3)
        gk.train(np.ascontiguousarray(centers[trs]))
        quant = faiss.IndexHNSWFlat(d, 32) if G > HNSW_QUANTIZER_MIN else faiss.IndexFlatL2(d)
        quant.add(gk.centroids)
        if G > HNSW_QUANTIZER_MIN:
            quant.hnsw.efSearch = 64
        ivf = faiss.IndexIVFFlat(quant, d, G)
        ivf.is_trained = True
        for s0 in range(0, nk, 200_000):
            ivf.add(np.ascontiguousarray(centers[s0:s0 + 200_000]))
        del gk
        # Lists probed per query: ~99.9% of the true nearest leaf at 28 of 196 lists (SIFT1M); the
        # default of 1 finds it for only 66% of the vectors and badly hurts recall.
        nprobe = min(G, max(24, int(2 * np.sqrt(G))))
        ivf.nprobe = nprobe
        phase("3_center_index")

        # ---- 4. pass 2: nearest K leaves per vector; spill primaries and copy candidates
        cell_of_leaf = np.repeat(np.arange(C, dtype=np.int32), kcnt)       # leaves are numbered cell by cell
        lcount = np.zeros(nk, dtype=np.int64)
        rec2 = np.dtype([("id", "<u4"), ("leaf", "<u4")])
        rec3 = np.dtype([("leaf", "<u4"), ("ratio", "<f4"), ("pleaf", "<u4"), ("rank", "<u4"), ("code", "u1", (m,))])
        B2 = Buckets(work, "p2", C, bucket_cap, rec2)
        B3 = Buckets(work, "c2", C, bucket_cap, rec3)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            xf = src.read(s, e).astype(np.float32, copy=False)
            D = np.empty((len(xf), K), dtype=np.float32)
            I = np.empty((len(xf), K), dtype=np.int64)
            for q0 in range(0, len(xf), 16384):
                D[q0:q0 + 16384], I[q0:q0 + 16384] = ivf.search(xf[q0:q0 + 16384], K)
            bad = I[:, 0] < 0
            if bad.any():                                    # probed lists too short: scan every list for these rows
                ivf.nprobe = G
                D[bad], I[bad] = ivf.search(xf[bad], K)
                ivf.nprobe = nprobe
            prim = I[:, 0]
            o = np.argsort(prim, kind="stable")
            ps = prim[o]
            first = np.concatenate([[True], ps[1:] != ps[:-1]])
            run_start = np.maximum.accumulate(np.where(first, np.arange(len(ps)), 0))
            rank = np.empty(len(prim), dtype=np.int64)       # position of the vector inside its leaf (id order)
            rank[o] = lcount[ps] + (np.arange(len(ps)) - run_start)
            lcount += np.bincount(prim, minlength=nk)
            pc = cell_of_leaf[prim]
            oc = np.argsort(pc, kind="stable")
            r = np.empty(len(oc), dtype=rec2)
            r["id"] = oc + s
            r["leaf"] = prim[oc]
            B2.add(pc[oc], r)
            del r
            if K > 1:
                ratio = D[:, 1:] / np.maximum(D[:, :1], 1e-6)
                rows, js = np.nonzero((I[:, 1:] >= 0) & (ratio <= eps))
                if len(rows):
                    urows, inv = np.unique(rows, return_inverse=True)
                    codes = pq.compute_codes(np.ascontiguousarray(xf[urows]))
                    r3 = np.empty(len(rows), dtype=rec3)
                    r3["leaf"] = I[rows, js + 1]
                    r3["ratio"] = ratio[rows, js]
                    r3["pleaf"] = prim[rows]
                    r3["rank"] = rank[rows]
                    r3["code"] = codes[inv]
                    tc = cell_of_leaf[r3["leaf"]]
                    oc = np.argsort(tc, kind="stable")
                    B3.add(tc[oc], r3[oc])
                    del r3, codes
            del xf, D, I
        del ivf, quant
        trim()
        phase("4_pass2_assign_spill")

        # ---- layout: leaf sizes, page numbering, raw slot offsets
        size0 = lcount
        assert size0.sum() == n
        big = size0 > cap
        unsplit = ~big
        n_unsplit = int(unsplit.sum())
        newid = np.full(nk, -1, dtype=np.int64)
        newid[unsplit] = np.arange(n_unsplit)
        npg = np.array([pages_for(int(v), cap) if v > cap else 0 for v in size0], dtype=np.int64)
        split_off = n_unsplit + np.concatenate([[0], np.cumsum(npg)])     # first node of every oversize leaf
        nleaf = int(split_off[-1])
        off = np.concatenate([[0], np.cumsum(size0)])                     # first raw slot of every k-means leaf
        room_all = cap - size0
        cell_n2 = off[koff[1:]] - off[koff[:-1]]
        fd_raw = os.open(out / "raw.bin", os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        fd_leaf = os.open(out / "leaf.bin", os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        os.ftruncate(fd_raw, nraw_pages * PAGE)
        os.ftruncate(fd_leaf, nleaf * kp * PAGE)
        if nleaf * d * 4 > in_mem_limit:
            lcenters = np.lib.format.open_memmap(str(work / "lcenters.npy"), mode="w+", dtype=np.float32, shape=(nleaf, d))
        else:
            lcenters = np.empty((nleaf, d), dtype=np.float32)
        copies = [0]
        lock = threading.Lock()

        def raw_write(slot0, rb):
            """rb: (r, rec_bytes) uint8 records of slots slot0.. . Partial pages are written record
            by record: another cell may share the page."""
            nrec, pos, s = len(rb), 0, slot0
            while pos < nrec:
                pg, inpg = divmod(s, per_raw)
                if inpg == 0 and nrec - pos >= per_raw:
                    npages = (nrec - pos) // per_raw
                    blk = np.zeros((npages, PAGE), dtype=np.uint8)
                    blk[:, :per_raw * rec_bytes] = rb[pos:pos + npages * per_raw].reshape(npages, per_raw * rec_bytes)
                    _pwrite_all(fd_raw, blk, pg * PAGE)
                    take = npages * per_raw
                else:
                    take = min(per_raw - inpg, nrec - pos)
                    _pwrite_all(fd_raw, np.ascontiguousarray(rb[pos:pos + take]), pg * PAGE + inpg * rec_bytes)
                s += take
                pos += take

        def node_pages(own, slots, codes, nnodes):
            """Leaf nodes (kp pages each) from entries sorted by owning node: (nnodes * kp, PAGE) bytes."""
            sz = np.bincount(own, minlength=nnodes)
            assert sz.max() <= cap
            psz = np.clip(sz[:, None] - np.arange(kp)[None, :] * per, 0, per)
            offs = np.concatenate([[0], np.cumsum(psz.ravel())])

            def fill(mem, lo, hi):
                r = np.empty((len(mem), entry), dtype=np.uint8)
                r[:, :4] = slots[mem].astype("<u4").view(np.uint8).reshape(-1, 4)
                r[:, 4:] = codes[mem]
                return r

            return make_pages(np.arange(len(own)), offs, entry, fill)

        def write_cell(c):
            lo, hi = int(koff[c]), int(koff[c + 1])
            if hi == lo:
                return
            nl, nvec = hi - lo, int(cell_n2[c])
            got = gate.acquire(nvec * est)
            try:
                faiss.omp_set_num_threads(1)
                slot0 = int(off[lo])
                r = B2.take(c)
                assert len(r) == nvec
                o = np.lexsort((r["id"], r["leaf"]))                  # by leaf, id order inside a leaf = rank order
                ids = r["id"][o]
                leaf = r["leaf"][o].astype(np.int64) - lo
                del r, o
                assert np.array_equal(np.bincount(leaf, minlength=nl), size0[lo:hi])
                slots = slot0 + np.arange(nvec, dtype=np.int64)
                g = src.gather(ids)                                   # vectors in slot order
                codes = np.empty((nvec, m), dtype=np.uint8)
                for a in range(0, nvec, 16384):
                    b = min(nvec, a + 16384)
                    codes[a:b] = pq.compute_codes(np.ascontiguousarray(g[a:b], dtype=np.float32))
                    rb = np.empty((b - a, rec_bytes), dtype=np.uint8)
                    rb[:, :d * elem] = g[a:b].view(np.uint8).reshape(b - a, -1)
                    rb[:, d * elem:] = ids[a:b].astype("<u4").view(np.uint8).reshape(-1, 4)
                    raw_write(slot0 + a, rb)
                    del rb
                # boundary copies into the spare slots of unsplit leaves, most ambiguous first
                r3 = B3.take(c)
                r3 = r3[unsplit[r3["leaf"]]]
                r3 = r3[np.argsort(r3["ratio"], kind="stable")]
                tl = r3["leaf"].astype(np.int64) - lo
                o = np.argsort(tl, kind="stable")
                r3, tl = r3[o], tl[o]
                st = np.searchsorted(tl, np.arange(nl + 1))
                r3 = r3[(np.arange(len(tl)) - st[tl]) < room_all[lo:hi][tl]]
                c_leaf = r3["leaf"].astype(np.int64) - lo
                c_slot = (off[r3["pleaf"].astype(np.int64)] + r3["rank"].astype(np.int64)).astype(np.uint32) | np.uint32(COPY_BIT)
                c_code = r3["code"]
                del r3
                # unsplit leaves: primaries (slot order) then copies
                unsplit_c = unsplit[lo:hi]
                ul = np.nonzero(unsplit_c)[0]
                if len(ul):
                    loc = np.full(nl, -1, dtype=np.int64)
                    loc[ul] = np.arange(len(ul))
                    pm = unsplit_c[leaf]
                    own = np.concatenate([loc[leaf[pm]], loc[c_leaf]])
                    sl = np.concatenate([slots[pm].astype(np.uint32), c_slot])
                    cd = np.concatenate([codes[pm], c_code])
                    o = np.argsort(own, kind="stable")
                    pages = node_pages(own[o], sl[o], cd[o], len(ul))
                    first = int(newid[lo + ul[0]])
                    _pwrite_all(fd_leaf, pages, first * kp * PAGE)
                    lcenters[first:first + len(ul)] = centers[lo + ul]
                    del pages
                # oversize leaves: split their primaries into page-sized nodes
                lbounds = np.concatenate([[0], np.cumsum(np.bincount(leaf, minlength=nl))])
                for l in np.nonzero(big[lo:hi])[0].tolist():
                    sel = np.arange(lbounds[l], lbounds[l + 1])
                    vf = g[sel].astype(np.float32)
                    mem, offs, cen = split_to_pages(np.arange(len(sel)), np.array([0, len(sel)]),
                                                    np.zeros((1, d), dtype=np.float32), lambda i: vf[i], cap)
                    assert len(cen) == npg[lo + l]
                    gi = sel[mem]
                    own = np.repeat(np.arange(len(cen)), np.diff(offs))
                    pages = node_pages(own, slots[gi].astype(np.uint32), codes[gi], len(cen))
                    first = int(split_off[lo + l])
                    _pwrite_all(fd_leaf, pages, first * kp * PAGE)
                    lcenters[first:first + len(cen)] = cen
                with lock:
                    copies[0] += len(c_leaf)
            finally:
                gate.release(got)
            trim()

        with ThreadPoolExecutor(T) as pool:
            list(pool.map(write_cell, np.argsort(-cell_n2).tolist()))
        faiss.omp_set_num_threads(T)
        os.close(fd_raw)
        os.close(fd_leaf)
        phase("5_write_raw_leaf")

        # ---- 6. routing over the leaf centers (shared with build.py), pseudo-queries
        lc = np.array(lcenters) if isinstance(lcenters, np.memmap) else lcenters
        lcenters = None
        np.save(out / "leaf_centers.npy", lc)
        np.save(out / "pq_centroids.npy", faiss.vector_to_array(pq.centroids))
        centers = None
        stats = dict(kmeans_leaves=nk, leaves=nleaf, leaf_copies=(n + copies[0]) / n,
                     leaf_fill=float((n + copies[0]) / (nleaf * cap)),
                     lowmem=dict(budget_mb=budget_mb, threads=T, coarse_cells=C, split_leaves=int(big.sum()), chunk=chunk, sample=ssz,
                                 spilled_bytes=int(B1.spilled + B2.spilled + B3.spilled), phases=phases))
        build_routing(faiss, cfg, out, lc, pq, n, d, dt, cap, stats, per_raw, nraw_pages, nleaf, t_start)
        phase("6_routing")
        if pseudo:
            _write_pseudo(out, src, pseudo, int(np.clip(0.1 * budget / (8 * d), 4096, 2_000_000)))
            phase("7_pseudo")
        meta = json.loads((out / "meta.json").read_text())
        meta["stats"]["lowmem"].update(peak_rss_mb=round(peak_rss_mb()), phases=phases)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        log("lowmem done", f"{time.time() - t_start:.1f}s", f"peak RSS {peak_rss_mb():.0f} MB")
    finally:
        src.close()
        shutil.rmtree(work, ignore_errors=True)


def _ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)


def _write_pseudo(out, src, nq, chunk):
    """Pseudo-queries (see build.write_pseudo), scanning the base file in budget-sized chunks."""
    log("pseudo-queries", nq)
    q, gt, ids = pseudo_queries(src, nq=nq, chunk=chunk)
    write_bin(Path(out) / "pseudo_query.bin", q)
    write_bin(Path(out) / "pseudo_gt.bin", gt)
    ids.tofile(Path(out) / "pseudo_ids.bin")
