"""End-to-end test on a small synthetic dataset: build, search through every I/O backend,
reroute, memory budget, device profile and tuning.

    cmake -S . -B build && cmake --build build -j && python -m unittest discover tests
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import annlite  # noqa: E402
from annlite import native, profile as prof, runner, tune  # noqa: E402
from annlite.binio import write_bin  # noqa: E402
from annlite.ground_truth import ground_truth  # noqa: E402
from annlite.heat import make_heat  # noqa: E402

try:
    runner.find_library()
    runner.find_tool("annlite_bench")
    BUILT = True
except FileNotFoundError:
    BUILT = False


def clustered(n, d, nc, seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(nc, d)).astype(np.float32) * 3
    return (centers[rng.integers(0, nc, n)] + rng.normal(size=(n, d)).astype(np.float32)).astype(np.float32), centers


def recall(ids, gt, k=10):
    return np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ids, gt)])


@unittest.skipUnless(BUILT, "build the native tools first")
class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        x, centers = clustered(30_000, 48, 100, 0)
        rng = np.random.default_rng(1)
        q = (centers[rng.integers(0, 100, 300)] + rng.normal(size=(300, 48)).astype(np.float32)).astype(np.float32)
        write_bin(t / "base.fbin", x)
        write_bin(t / "q.fbin", q)
        cls.gt = ground_truth(str(t / "base.fbin"), q, 100)
        write_bin(t / "gt.ibin", cls.gt)
        cls.q = q
        cls.t = t
        annlite.build(str(t / "base.fbin"), str(t / "idx"), cfg=annlite.BuildConfig(threads=4), pseudo=100)
        annlite.reroute(t / "idx", t / "idx2", root_max=60)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def search_all(self, index, tuned, **searcher_kw):
        s = index.searcher(**searcher_kw)
        return [s.search(v, probe=tuned["probe"], leaf_probe=tuned["leaf_probe"], rerank=tuned["rerank"]) for v in self.q]

    def test_build_files_and_meta(self):
        idx = self.t / "idx"
        for name in ["raw.bin", "leaf.bin", "route.bin", "root_codes.bin", "root_ptr.bin", "pq.bin", "meta.json",
                     "pseudo_query.bin", "pseudo_gt.bin", "pseudo_ids.bin"]:
            self.assertTrue((idx / name).exists(), name)
        m = json.loads((idx / "meta.json").read_text())
        self.assertEqual((m["n"], m["d"], m["pq_m"]), (30_000, 48, 24))
        self.assertEqual((idx / "raw.bin").stat().st_size, m["raw_pages"] * 4096)
        self.assertEqual((idx / "leaf.bin").stat().st_size, m["leaf_pages"] * 4096)

    def test_search_recall_all_backends(self):
        ix = native.Index(self.t / "idx")
        self.assertEqual((ix.dim, ix.size, ix.route_levels), (48, 30_000, 0))
        p = dict(probe=[], leaf_probe=48, rerank=60)
        base = None
        for kw in [dict(), dict(io_mode=1), dict(backend="pread"), dict(backend="pread", io_mode=1), dict(adc_workers=2),
                   dict(io_mode=2)]:
            try:
                r = recall(self.search_all(ix, p, **kw), self.gt)
            except RuntimeError as e:  # SQPOLL or io_uring may be unavailable on this machine
                if kw.get("io_mode") == 2:
                    continue
                raise
            self.assertGreater(r, 0.9, kw)
            base = r if base is None else base
            self.assertAlmostEqual(r, base, delta=0.01, msg=kw)

    def test_routing_level_and_slack(self):
        ix = native.Index(self.t / "idx2")
        self.assertEqual(ix.route_levels, 1)
        for slack in (0.0, 1.0):
            s = ix.searcher()
            ids = [s.search(v, probe=[16], leaf_probe=48, rerank=60, slack=slack) for v in self.q]
            self.assertGreater(recall(ids, self.gt), 0.9, slack)

    def test_bench_matches_python(self):
        rows = runner.bench(dict(index=str(self.t / "idx"), query=str(self.t / "q.fbin"), gt=str(self.t / "gt.ibin"), nq=300,
                                 warmup=0, threads=2, params=[dict(probe=[], leaf_probe=48, rerank=60, slack=1)]))
        self.assertGreater(rows[0]["recall"], 0.9)
        self.assertEqual(len(rows[0]["ssd_reads"]), 2)

    def test_memory_budget(self):
        idx = self.t / "idx2"
        make_heat(idx, dict(query=str(idx / "pseudo_query.bin"), gt=str(idx / "pseudo_gt.bin"), self_ids=str(idx / "pseudo_ids.bin")))
        w = dict(query=str(self.t / "q.fbin"), gt=str(self.t / "gt.ibin"))
        pages = []
        for mb in (0, 0.5, 4):
            r = runner.bench(dict(index=str(idx), nq=300, warmup=0, threads=1, cache_mb=mb,
                                  params=[dict(probe=[16], leaf_probe=48, rerank=60)], **w))[0]
            pages.append(sum(r["ssd_reads"]))
            if mb == 0:
                base = r["resident_bytes"]
            else:
                self.assertGreater(r["resident_bytes"], base)
        self.assertGreater(pages[0], pages[1])
        self.assertGreater(pages[1], pages[2])

    def test_profile_and_tune(self):
        p = prof.profile(self.t / "probe", size_gb=0.02, widths=(1, 8, 64), io_modes=(0,))
        self.assertIn("1", p["io"]["round_us"])
        self.assertLess(p["io"]["round_us"]["1"], p["io"]["round_us"]["64"])
        r = tune.tune([self.t / "idx2"], p, recall=0.9, margin=0.0, cores=1, preset="small", verify_k=2, replay_threads=2,
                      test=(str(self.t / "q.fbin"), str(self.t / "gt.ibin")))
        self.assertTrue(r["meets_target"])
        self.assertGreaterEqual(r["test"]["recall"], 0.85)
        tuned = self.t / "tuned.json"
        tuned.write_text(json.dumps({k: v for k, v in r.items() if k != "replay"}))
        t = native.load_tuned(tuned)
        ix = native.Index(self.t / "idx2")
        s = ix.searcher(tuned=t)
        ids = [s.search(v, tuned=t) for v in self.q]
        self.assertGreater(recall(ids, self.gt), 0.85)


if __name__ == "__main__":
    unittest.main()
