"""Exact nearest neighbors and build-time pseudo-queries."""
import numpy as np

from .binio import read_bin


def _scan(x, q, k, chunk=2_000_000, skip_ids=None):
    """Exact top-k (squared L2) of q over x, streaming x in chunks. Returns (dist, ids)."""
    import faiss

    nq = len(q)
    q = np.asarray(q, dtype=np.float32)
    kk = k + (1 if skip_ids is not None else 0)
    best_d = np.full((nq, kk), np.inf, dtype=np.float32)
    best_i = np.full((nq, kk), -1, dtype=np.int64)
    for s in range(0, len(x), chunk):
        e = min(len(x), s + chunk)
        idx = faiss.IndexFlatL2(x.shape[1])
        idx.add(np.asarray(x[s:e], dtype=np.float32))
        D, I = idx.search(q, kk)
        D = np.concatenate([best_d, D], axis=1)
        I = np.concatenate([best_i, I + s], axis=1)
        o = np.argsort(D, axis=1, kind="stable")[:, :kk]
        best_d, best_i = np.take_along_axis(D, o, 1), np.take_along_axis(I, o, 1)
    return best_d, best_i


def ground_truth(base, queries, k=100):
    """int32 ids of the k exact nearest neighbors of every query."""
    x = read_bin(base) if isinstance(base, str) else base
    q = read_bin(queries, mmap=False) if isinstance(queries, str) else queries
    return _scan(x, q, k)[1].astype(np.int32)


def pseudo_queries(base, nq=500, k=100, seed=123, chunk=2_000_000):
    """Sample vectors of the dataset as queries and find their neighbors excluding themselves.

    Returns (queries, gt, ids): the sampled rows, int32 neighbor ids without the query's own
    id, and the sampled ids (dropped from search results by the benchmark driver).
    `base` may be any object with len, shape and slicing; `chunk` rows are scanned at a time.
    """
    x = read_bin(base) if isinstance(base, str) else base
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(len(x), min(nq, len(x)), replace=False))
    q = np.asarray(x[ids])
    _, best_i = _scan(x, q, k, chunk=chunk, skip_ids=ids)
    gt = np.empty((len(ids), k), dtype=np.int32)
    for r in range(len(ids)):
        gt[r] = [int(v) for v in best_i[r] if v != ids[r]][:k]
    return q, gt, ids.astype("<u4")
