"""Build, profile, tune and search a small synthetic dataset (about two minutes).

    python3 examples/quickstart.py [workdir]
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import annlite  # noqa: E402
from annlite import native, profile, tune  # noqa: E402
from annlite.ground_truth import ground_truth  # noqa: E402

work = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="annlite_demo_"))
work.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
n, d, nq = 200_000, 64, 500
centers = rng.normal(size=(300, d)).astype(np.float32) * 3
base = (centers[rng.integers(0, 300, n)] + rng.normal(size=(n, d))).astype(np.float32)
queries = (centers[rng.integers(0, 300, nq)] + rng.normal(size=(nq, d))).astype(np.float32)
annlite.write_bin(work / "base.fbin", base)
annlite.write_bin(work / "query.fbin", queries)
gt = ground_truth(str(work / "base.fbin"), queries, k=10)

# 1. build (pseudo-queries for tuning are written into the index)
annlite.build(str(work / "base.fbin"), str(work / "base.idx"))

# 2. profile the device that holds the index, then tune for 95% recall
prof = profile.profile(work, size_gb=0.25)
tune.save_tuned(tune.tune([work / "base.idx"], prof, recall=0.95), work / "base.idx" / "tuned.json")

# 3. search with the tuned configuration
tuned = native.load_tuned(work / "base.idx" / "tuned.json")
index = native.Index(work / "base.idx")
searcher = index.searcher(tuned=tuned)
hits = sum(len(set(searcher.search(q, tuned=tuned)) & set(g)) for q, g in zip(queries, gt))
print(f"recall@10 {hits / (nq * 10):.3f}, resident {index.resident_bytes / 1048576:.3f} MiB, files in {work}")
