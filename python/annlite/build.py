"""Index builder. Every SSD node is one 4 KiB page, as in a B+-tree (docs/format.md):

  raw.bin        vectors stored once, in primary-leaf order; record = vector + u32 original id
  leaf.bin       leaf pages: entry = u32 raw slot + PQ code
  route.bin      routing pages: entry = u32 child page + PQ code of the child's centroid;
                 levels are stored bottom-up (level 0 children are leaf pages)
  root_codes.bin, root_ptr.bin   in-memory top level: PQ codes and the page of each entry
  pq.bin         PQ codebook (m x 256 x d/m float32)
  meta.json      shapes, parameters and build statistics
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .binio import dtype_of, read_bin, write_bin
from .ground_truth import pseudo_queries

PAGE = 4096
HEADER = 4
FORMAT = 3
DATA_FILES = ["raw.bin", "leaf.bin", "route.bin", "root_codes.bin", "root_ptr.bin", "pq.bin"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@dataclass
class BuildConfig:
    pq_m: int = 0               # bytes per PQ code; 0 = divisor of d that is a multiple of 4, closest to 32
    leaf_avg: int = 64          # target vectors per leaf before replicas fill the spare slots
    leaf_maxrep: int = 4        # nearest leaves considered when placing a boundary copy
    leaf_eps: float = 2.0       # copy only if dist(x, other leaf) <= leaf_eps * dist(x, own leaf)
    leaf_node_pages: int = 1    # pages per leaf node (more pages = wider leaves, fewer reads on serial storage)
    coarse: int = 0             # first-stage k-means cells; 0 = from N
    root_max: int = 4096        # entries the resident root may hold; more become an extra routing level
    route_fill: float = 0.75    # fill factor of routing pages
    threads: int = 0            # 0 = all cores
    seed: int = 0


def default_threads():
    """Faiss slows down sharply when OpenMP threads outnumber the free cores, so stay modest."""
    return max(1, min(8, os.cpu_count() or 1))


def default_pq_m(d):
    """Divisor of d that is a multiple of 4 and closest to 32 (any divisor if there is none)."""
    divs = [m for m in range(1, d + 1) if d % m == 0]
    cand = [m for m in divs if m % 4 == 0] or divs
    return min(cand, key=lambda m: (abs(m - 32), -m))


def default_coarse(n):
    c = int(2 ** round(np.log2(max(8.0, np.sqrt(n) / 3))))
    return max(1, min(c, n // 500))


def chunks(n, step=1_000_000):
    for s in range(0, n, step):
        yield s, min(n, s + step)


def fine_leaves(faiss, x, avg, coarse, threads, seed=0):
    """Two-stage k-means: coarse cells, then per-cell leaves of ~avg points."""
    n, d = x.shape
    rng = np.random.default_rng(seed)
    sample = np.asarray(x[np.sort(rng.choice(n, min(n, coarse * 256), replace=False))], dtype=np.float32)
    km = faiss.Kmeans(d, coarse, niter=20, seed=seed)
    km.train(sample)
    cidx = faiss.IndexFlatL2(d)
    cidx.add(km.centroids)
    assign = np.empty(n, dtype=np.int32)
    for s, e in chunks(n):
        assign[s:e] = cidx.search(np.asarray(x[s:e], dtype=np.float32), 1)[1][:, 0]
    log("coarse assigned")
    order = np.argsort(assign, kind="stable")
    bounds = np.searchsorted(assign[order], np.arange(coarse + 1))

    def cell(c):
        faiss.omp_set_num_threads(1)
        ids = np.sort(order[bounds[c]:bounds[c + 1]])
        if len(ids) == 0:
            return np.empty((0, d), dtype=np.float32)
        k = max(1, int(round(len(ids) / avg)))
        pts = np.asarray(x[ids], dtype=np.float32)
        if k == 1:
            return pts.mean(axis=0, keepdims=True)
        sub = faiss.Kmeans(d, k, niter=10, seed=seed + c, max_points_per_centroid=1 << 20)
        sub.train(pts)
        return sub.centroids

    with ThreadPoolExecutor(threads) as pool:
        centers = list(pool.map(cell, range(coarse)))
    faiss.omp_set_num_threads(threads)
    return np.concatenate(centers).astype(np.float32)


def nearest(faiss, x, centers, k, ef=96):
    """k nearest centers of every row of x (HNSW over the centers)."""
    d = centers.shape[1]
    index = faiss.IndexHNSWFlat(d, 32)
    index.hnsw.efConstruction = 80
    index.add(centers)
    index.hnsw.efSearch = ef
    n = x.shape[0]
    I = np.empty((n, k), dtype=np.int32)
    D = np.empty((n, k), dtype=np.float32)
    for s, e in chunks(n, 500_000):
        D[s:e], I[s:e] = index.search(np.asarray(x[s:e], dtype=np.float32), k)
    return I, D


def lists_from(owner, item, nlist):
    """Group items by owner: returns members sorted by owner and CSR offsets."""
    order = np.argsort(owner, kind="stable")
    return item[order], np.searchsorted(owner[order], np.arange(nlist + 1)).astype(np.int64)


def split_to_pages(members, offsets, centers, vec, cap):
    """Split every list larger than cap by recursive median cuts on its member vectors.

    vec(ids) returns float32 vectors of member ids. Lists within cap keep their center;
    split parts use the mean of their members. Returns (members, offsets, centers).
    """
    sizes = np.diff(offsets)
    big = np.nonzero(sizes > cap)[0]
    if len(big) == 0:
        return members, offsets, centers
    out_lists, out_centers = [], []

    def cut(ids, pts):
        if len(ids) <= cap:
            out_lists.append(ids)
            out_centers.append(pts.mean(axis=0))
            return
        axis = int(pts.var(axis=0).argmax())
        o = np.argsort(pts[:, axis], kind="stable")
        h = len(ids) // 2
        cut(ids[o[:h]], pts[o[:h]])
        cut(ids[o[h:]], pts[o[h:]])

    keep = np.ones(len(sizes), dtype=bool)
    keep[big] = False
    for l in big:
        ids = members[offsets[l]:offsets[l + 1]]
        cut(ids, vec(ids))
    small = np.nonzero(keep)[0]
    lists = [members[offsets[l]:offsets[l + 1]] for l in small] + out_lists
    cen = np.concatenate([centers[small], np.asarray(out_centers, dtype=np.float32)])
    sz = np.array([len(a) for a in lists], dtype=np.int64)
    return np.concatenate(lists), np.concatenate([[0], np.cumsum(sz)]), cen


def make_pages(members, offsets, entry, fill):
    """One list per page, as an (nlist, PAGE) uint8 array.

    fill(members, lo, hi) -> (E, entry) uint8 records of entries lo..hi."""
    nlist = len(offsets) - 1
    sizes = np.diff(offsets)
    assert sizes.max() * entry + HEADER <= PAGE
    out = np.zeros((nlist, PAGE), dtype=np.uint8)
    out[:, 0:2] = sizes.astype("<u2").view(np.uint8).reshape(-1, 2)
    owner = np.repeat(np.arange(nlist, dtype=np.int64), sizes)
    pos = np.arange(len(members), dtype=np.int64) - offsets[owner]
    base = owner * PAGE + HEADER + pos * entry
    flat = out.reshape(-1)
    for s, e in chunks(len(members), 20_000_000):
        rec = fill(members[s:e], s, e)
        for j in range(entry):
            flat[base[s:e] + j] = rec[:, j]
    return out


def write_pages(path, members, offsets, entry, fill):
    """make_pages written to a file; returns the number of pages."""
    make_pages(members, offsets, entry, fill).tofile(path)
    return len(offsets) - 1


def build(base, out, dtype=None, cfg=None, pseudo=500, cache=None):
    """Build an index of the vectors in `base` (a bin file) into directory `out`."""
    import faiss

    cfg = cfg or BuildConfig()
    threads = cfg.threads or default_threads()
    faiss.omp_set_num_threads(threads)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dt = dtype_of(base, dtype)
    if dt not in (np.dtype(np.uint8), np.dtype(np.float32)):
        raise ValueError("vectors must be uint8 or float32 (convert int8 data with `annlite convert`)")
    x = read_bin(base, dt)
    n, d = x.shape
    elem = dt.itemsize
    m = cfg.pq_m or default_pq_m(d)
    if d % m:
        raise ValueError(f"pq_m={m} does not divide the dimension {d}")
    cfg = BuildConfig(**{**asdict(cfg), "pq_m": m, "coarse": cfg.coarse or default_coarse(n), "threads": threads})
    entry = 4 + m
    k_pages = cfg.leaf_node_pages
    cap = k_pages * ((PAGE - HEADER) // entry)
    log("data", n, d, dt, "page capacity", cap)
    t_start = time.time()
    stats = {}

    # 1. Fine leaves and memberships: nearest leaf plus bounded extra copies.
    cache_file = None
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
        cache_file = Path(cache) / f"{Path(base).stem}_avg{cfg.leaf_avg}_c{cfg.coarse}_k{cfg.leaf_maxrep}.npz"
    if cache_file and cache_file.exists():
        z = np.load(cache_file)
        centers, I, D = z["centers"], z["I"], z["D"]
        log("cached leaves", cache_file)
    else:
        centers = fine_leaves(faiss, x, cfg.leaf_avg, cfg.coarse, threads, cfg.seed)
        I, D = nearest(faiss, x, centers, cfg.leaf_maxrep)
        if cache_file:
            np.savez(cache_file, centers=centers, I=I, D=D)
    primary = I[:, 0].copy()
    # Primaries first (oversize leaves split to a page), then boundary copies fill the spare
    # slots of each page, most ambiguous vectors (smallest D_j / D_1) first.
    rows = np.arange(n, dtype=np.int64)
    lmembers, loffs = lists_from(primary, rows, len(centers))
    unsplit = np.diff(loffs) <= cap

    def vec_of(ids):
        return np.asarray(x[np.sort(ids)], dtype=np.float32)[np.argsort(np.argsort(ids))]

    lmembers, loffs, lcenters = split_to_pages(lmembers, loffs, centers, vec_of, cap)
    # Unsplit leaves keep their relative order at the front of the new numbering.
    newid = np.full(len(centers), -1, dtype=np.int64)
    newid[unsplit] = np.arange(int(unsplit.sum()))
    ratio = D[:, 1:] / np.maximum(D[:, :1], 1e-6)
    tgt = newid[I[:, 1:]]
    ok = (tgt >= 0) & (ratio <= cfg.leaf_eps)
    cv = np.repeat(rows[:, None], I.shape[1] - 1, axis=1)[ok]
    cl, cr = tgt[ok], ratio[ok]
    order = np.argsort(cr, kind="stable")
    cv, cl = cv[order], cl[order]
    room = cap - np.diff(loffs)
    # Keep the first room[l] copies of each leaf in ratio order.
    o2 = np.argsort(cl, kind="stable")
    cl_s, cv_s = cl[o2], cv[o2]
    start = np.searchsorted(cl_s, np.arange(len(room) + 1))
    rank = np.arange(len(cl_s)) - start[cl_s]
    take = rank < room[cl_s]
    extra_l, extra_v = cl_s[take], cv_s[take]
    own = np.concatenate([np.repeat(np.arange(len(loffs) - 1), np.diff(loffs)), extra_l])
    mem = np.concatenate([lmembers, extra_v])
    is_copy = np.concatenate([np.zeros(len(lmembers), dtype=bool), np.ones(len(extra_v), dtype=bool)])
    o = np.argsort(own, kind="stable")
    lmembers, lcopy = mem[o], is_copy[o]
    loffs = np.searchsorted(own[o], np.arange(len(loffs))).astype(np.int64)
    copies = len(lmembers) / n
    del I, D, rows, ratio, tgt, ok, cv, cl, cr
    nleaf = len(loffs) - 1
    stats.update(kmeans_leaves=len(centers), leaves=nleaf, leaf_copies=copies,
                 leaf_fill=float(len(lmembers) / (nleaf * cap)))
    log("leaves", stats)

    # 2. PQ codebook trained on data; codes for every vector.
    rng = np.random.default_rng(1)
    s = np.sort(rng.choice(n, min(n, 200_000), replace=False))
    pq = faiss.ProductQuantizer(d, m, 8)
    pq.train(np.asarray(x[s], dtype=np.float32))
    faiss.vector_to_array(pq.centroids).astype(np.float32).tofile(out / "pq.bin")
    codes = np.empty((n, m), dtype=np.uint8)
    for a, b in chunks(n):
        codes[a:b] = pq.compute_codes(np.asarray(x[a:b], dtype=np.float32))
    log("codes")

    # 3. Raw vectors once, ordered by primary leaf (the vector's nearest k-means leaf).
    order = np.argsort(primary, kind="stable")
    slot_of = np.empty(n, dtype=np.uint32)
    slot_of[order] = np.arange(n, dtype=np.uint32)
    rec = d * elem + 4
    per_raw = PAGE // rec
    nraw_pages = (n + per_raw - 1) // per_raw
    with open(out / "raw.bin", "wb") as f:
        for p0 in range(0, nraw_pages, 8192):
            p1 = min(nraw_pages, p0 + 8192)
            s0, s1 = p0 * per_raw, min(n, p1 * per_raw)
            ids = order[s0:s1]
            srt = np.argsort(ids)
            vecs = np.empty((s1 - s0, d), dtype=x.dtype)
            vecs[srt] = x[ids[srt]]
            recs = np.zeros(((p1 - p0) * per_raw, rec), dtype=np.uint8)
            recs[:s1 - s0, :d * elem] = vecs.view(np.uint8).reshape(s1 - s0, -1)
            recs[:s1 - s0, d * elem:] = ids.astype("<u4").view(np.uint8).reshape(-1, 4)
            buf = np.zeros((p1 - p0, PAGE), dtype=np.uint8)
            buf[:, :per_raw * rec] = recs.reshape(p1 - p0, per_raw * rec)
            buf.tofile(f)
    log("raw written", nraw_pages)

    # 4. Leaf pages: (slot, code). A node of k pages holds one list split into k page-sized chunks.
    def leaf_fill(mem, lo, hi):
        r = np.empty((len(mem), entry), dtype=np.uint8)
        slots = slot_of[mem] | (lcopy[lo:hi].astype(np.uint32) << 31)  # top bit marks a boundary copy
        r[:, :4] = slots.astype("<u4").view(np.uint8).reshape(-1, 4)
        r[:, 4:] = codes[mem]
        return r

    if k_pages > 1:
        per = (PAGE - HEADER) // entry
        sizes = np.diff(loffs)
        psz = np.zeros((len(sizes), k_pages), dtype=np.int64)
        for c in range(k_pages):
            psz[:, c] = np.clip(sizes - c * per, 0, per)
        write_pages(out / "leaf.bin", lmembers, np.concatenate([[0], np.cumsum(psz.ravel())]), entry, leaf_fill)
    else:
        write_pages(out / "leaf.bin", lmembers, loffs, entry, leaf_fill)
    del codes, lmembers, lcopy
    log("leaf pages", nleaf)

    np.save(out / "leaf_centers.npy", lcenters)
    np.save(out / "pq_centroids.npy", faiss.vector_to_array(pq.centroids))
    build_routing(faiss, cfg, out, lcenters, pq, n, d, dt, cap, stats, per_raw, nraw_pages, nleaf, t_start)
    if pseudo:
        write_pseudo(out, base, dt, pseudo)


def write_pseudo(out, base, dt, nq):
    """Pseudo-queries sampled from the data, for tuning and heat tracing (docs/tuning.md)."""
    log("pseudo-queries", nq)
    q, gt, ids = pseudo_queries(read_bin(base, dt), nq=nq)
    write_bin(Path(out) / "pseudo_query.bin", q)
    write_bin(Path(out) / "pseudo_gt.bin", gt)
    ids.tofile(Path(out) / "pseudo_ids.bin")


def build_routing(faiss, cfg, out, lcenters, pq, n, d, dt, cap, stats, per_raw, nraw_pages, nleaf, t_start):
    """Routing levels bottom-up until the top level fits the root budget, then the root."""
    m, elem = cfg.pq_m, dt.itemsize
    entry = 4 + m
    threads = cfg.threads or default_threads()
    k_pages = cfg.leaf_node_pages
    child_c = lcenters
    child_page = np.arange(nleaf, dtype=np.int64) * k_pages
    levels = []
    route_pages = 0
    rcap = (PAGE - HEADER) // entry
    with open(out / "route.bin", "wb") as rf:
        while len(child_c) > cfg.root_max:
            nc = len(child_c)
            ngroup = max(1, int(np.ceil(nc / (rcap * cfg.route_fill))))
            if ngroup > 4096:  # two-stage clustering, like the leaves, then HNSW assignment
                gcent = fine_leaves(faiss, child_c, nc / ngroup, max(64, int(np.sqrt(ngroup))), threads, seed=7 + len(levels))
            else:
                km = faiss.Kmeans(d, ngroup, niter=20, seed=7 + len(levels), max_points_per_centroid=1 << 20)
                km.train(child_c)
                gcent = km.centroids
            ngroup = len(gcent)
            owner = nearest(faiss, child_c, gcent, 1)[0].ravel()
            gm, go = lists_from(owner, np.arange(nc, dtype=np.int64), ngroup)
            nonempty = np.diff(go) > 0
            go = np.concatenate([[0], np.cumsum(np.diff(go)[nonempty])])
            gc = gcent[nonempty].astype(np.float32)
            gm, go, gc = split_to_pages(gm, go, gc, lambda ids: child_c[ids], rcap)
            ccodes = pq.compute_codes(child_c)

            def route_fill(mem, lo, hi):
                r = np.empty((len(mem), entry), dtype=np.uint8)
                r[:, :4] = child_page[mem].astype("<u4").view(np.uint8).reshape(-1, 4)
                r[:, 4:] = ccodes[mem]
                return r

            tmp = out / "route.tmp"
            npg = write_pages(tmp, gm, go, entry, route_fill)
            rf.write(tmp.read_bytes())
            tmp.unlink()
            levels.append(dict(nodes=int(npg), entries=int(go[-1]), fill=float(go[-1] / (npg * rcap))))
            log("route level", levels[-1])
            child_c = gc
            child_page = route_pages + np.arange(npg, dtype=np.int64)
            route_pages += npg

    pq.compute_codes(child_c).tofile(out / "root_codes.bin")
    child_page.astype("<u4").tofile(out / "root_ptr.bin")
    files = {name: (out / name).stat().st_size for name in DATA_FILES}
    meta = dict(format=FORMAT, n=int(n), d=int(d), dtype=dt.name, pq_m=m, leaf_code="pq8", root_code="pq",
                leaf_cap=int(cap), leaf_entry=entry, route_entry=entry, raw_record=d * elem + 4, raw_per_page=per_raw,
                raw_pages=int(nraw_pages), leaf_pages=int(nleaf), leaf_node_pages=int(k_pages),
                route_pages=int(route_pages), route_levels=levels, root=int(len(child_c)), files=files,
                storage_amplification=sum(files.values()) / (n * d * elem),
                resident_bytes=int(files["root_codes.bin"] + files["root_ptr.bin"] + files["pq.bin"]),
                build_seconds=time.time() - t_start, stats=stats, config=asdict(cfg))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log("done", json.dumps({k: v for k, v in meta.items() if k not in ("config", "files")}))


def reroute(src, out, root_max=None, route_fill=None):
    """Rebuild only the routing levels and root over the leaves and raw vectors of `src`.

    `out` shares raw.bin, leaf.bin and the codebook with `src` through symlinks, so a variant
    with another root size or fan-out costs seconds.
    """
    import faiss

    src, out = Path(src), Path(out)
    if (src / "idmap.bin").exists():
        raise RuntimeError(f"{src} has been updated (insert/delete): its leaf centers are out of date, rebuild instead")
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "meta.json").read_text())
    for name in ["raw.bin", "leaf.bin", "pq.bin", "leaf_centers.npy", "pq_centroids.npy",
                 "pseudo_query.bin", "pseudo_gt.bin", "pseudo_ids.bin", "heat.bin"]:
        if (src / name).exists() and not (out / name).exists():
            (out / name).symlink_to((src / name).resolve())
    lcenters = np.load(src / "leaf_centers.npy")
    d, m = meta["d"], meta["pq_m"]
    pq = faiss.ProductQuantizer(d, m, 8)
    faiss.copy_array_to_vector(np.load(src / "pq_centroids.npy"), pq.centroids)
    pq.set_derived_values()
    cfg = BuildConfig(**{k: v for k, v in meta["config"].items() if k in BuildConfig.__dataclass_fields__})
    if root_max:
        cfg.root_max = root_max
    if route_fill:
        cfg.route_fill = route_fill
    build_routing(faiss, cfg, out, lcenters, pq, meta["n"], d, np.dtype(meta["dtype"]), meta["leaf_cap"], meta["stats"],
                  meta["raw_per_page"], meta["raw_pages"], meta["leaf_pages"], time.time())
