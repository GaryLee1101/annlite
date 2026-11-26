"""The bounded-memory builder writes the same index format as the in-memory builder and searches as well.

    python -m unittest tests.test_build_lowmem
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import annlite  # noqa: E402
from annlite import native, runner  # noqa: E402
from annlite.binio import write_bin  # noqa: E402
from annlite.build_lowmem import BaseFile, Buckets  # noqa: E402
from annlite.cli import main as cli_main  # noqa: E402
from annlite.ground_truth import ground_truth  # noqa: E402

try:
    runner.find_library()
    BUILT = True
except FileNotFoundError:
    BUILT = False

PAGE = 4096
D = 32


def clustered(n, nc, seed, dtype):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(0).normal(size=(nc, D)).astype(np.float32) * 3
    x = centers[rng.integers(0, nc, n)] + rng.normal(size=(n, D)).astype(np.float32)
    return x if dtype == np.float32 else np.clip(x * 12 + 128, 0, 255).astype(np.uint8)


def recall(ids, gt, k=10):
    return np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ids, gt)])


def leaf_entries(idx, meta):
    """(leaf page, raw slot, is_copy) of every entry of leaf.bin."""
    pages = np.fromfile(idx / "leaf.bin", dtype=np.uint8).reshape(-1, PAGE)
    cnt = pages[:, 0].astype(np.int64) | pages[:, 1].astype(np.int64) << 8
    ent, own, slots = meta["leaf_entry"], [], []
    for p in np.nonzero(cnt)[0]:
        e = pages[p, 4:4 + cnt[p] * ent].reshape(cnt[p], ent)
        slots.append(e[:, :4].copy().view("<u4").ravel())
        own.append(np.full(cnt[p], p))
    s = np.concatenate(slots)
    return np.concatenate(own), (s & 0x7FFFFFFF).astype(np.int64), (s >> 31).astype(bool)


def raw_ids(idx, meta):
    n, d, rec, per = meta["n"], meta["d"], meta["raw_record"], meta["raw_per_page"]
    raw = np.fromfile(idx / "raw.bin", dtype=np.uint8).reshape(-1, PAGE)
    slot = np.arange(n)
    return raw[slot // per, (slot % per) * rec + d * np.dtype(meta["dtype"]).itemsize + np.arange(4)[:, None]] \
        .astype(np.int64).T @ (256 ** np.arange(4))


class BuildLowmem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls.tmp.name)
        cls.q = clustered(200, 60, 7, np.float32)
        write_bin(t / "q.fbin", cls.q)
        write_bin(t / "base.fbin", clustered(20_000, 60, 1, np.float32))
        write_bin(t / "base.u8bin", clustered(8_000, 40, 2, np.uint8))
        cls.cfg = annlite.BuildConfig(threads=4, pq_m=16)
        annlite.build(str(t / "base.fbin"), str(t / "mem"), cfg=cls.cfg, pseudo=50)
        # cache_frac=0 forces every spill record through a temp file
        annlite.build_lowmem(str(t / "base.fbin"), str(t / "low"), cfg=cls.cfg, budget_mb=32, tmp=str(t / "spill"),
                             pseudo=50, cache_frac=0)
        annlite.build_lowmem(str(t / "base.u8bin"), str(t / "low8"), cfg=cls.cfg, budget_mb=16, pseudo=0)
        cls.gt = ground_truth(str(t / "base.fbin"), cls.q, 100)
        write_bin(t / "gt.ibin", cls.gt)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def meta(self, name):
        return json.loads((self.t / name / "meta.json").read_text())

    def test_same_files_and_meta_keys(self):
        a, b = self.meta("mem"), self.meta("low")
        self.assertEqual(sorted(a), sorted(b))
        self.assertEqual(a["files"].keys(), b["files"].keys())
        for k in ("n", "d", "dtype", "pq_m", "leaf_entry", "raw_record", "raw_per_page", "raw_pages", "leaf_node_pages"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(sorted(p.name for p in (self.t / "mem").iterdir()), sorted(p.name for p in (self.t / "low").iterdir()))
        self.assertEqual(sorted(a["stats"]), sorted(k for k in b["stats"] if k != "lowmem"))
        self.assertAlmostEqual(b["storage_amplification"], a["storage_amplification"], delta=0.05 * a["storage_amplification"])
        self.assertAlmostEqual(b["stats"]["leaf_copies"], a["stats"]["leaf_copies"], delta=0.1)
        # a weak nearest-leaf descent in pass 2 oversizes leaves: more splits, lower fill, lower recall
        self.assertAlmostEqual(b["leaf_pages"], a["leaf_pages"], delta=0.03 * a["leaf_pages"])
        self.assertAlmostEqual(b["stats"]["leaf_fill"], a["stats"]["leaf_fill"], delta=0.03)
        self.assertEqual((self.t / "low" / "raw.bin").stat().st_size, b["raw_pages"] * PAGE)
        self.assertEqual((self.t / "low" / "leaf.bin").stat().st_size, b["leaf_pages"] * PAGE)
        self.assertGreater(b["stats"]["lowmem"]["spilled_bytes"], 0)
        self.assertEqual(list((self.t / "spill").iterdir()), [])          # spill files are removed

    def check_structure(self, name):
        idx, m = self.t / name, self.meta(name)
        ids = raw_ids(idx, m)
        self.assertTrue(np.array_equal(np.sort(ids), np.arange(m["n"])))           # every vector stored once
        own, slot, copy = leaf_entries(idx, m)
        self.assertEqual(int((~copy).sum()), m["n"])                                # one primary entry per vector
        self.assertTrue(np.array_equal(np.sort(slot[~copy]), np.arange(m["n"])))
        self.assertEqual(int(copy.sum()), round(m["stats"]["leaf_copies"] * m["n"]) - m["n"])
        self.assertGreater(int(copy.sum()), 0)
        self.assertEqual(len(np.unique(own * (m["n"] + 1) + slot)), len(slot))      # no vector twice in a leaf
        # a copy never sits in the leaf that holds its vector as primary
        prim_leaf = np.empty(m["n"], dtype=np.int64)
        prim_leaf[slot[~copy]] = own[~copy]
        self.assertTrue(np.all(prim_leaf[slot[copy]] != own[copy]))

    def test_structure_and_copy_flag_float32(self):
        self.check_structure("low")

    def test_structure_and_copy_flag_uint8(self):
        self.check_structure("low8")
        self.assertEqual(self.meta("low8")["dtype"], "uint8")

    @unittest.skipUnless(BUILT, "build the native library first")
    def test_recall_matches_in_memory_builder(self):
        res = {}
        for name in ("mem", "low"):
            ix = native.Index(self.t / name)
            s = ix.searcher()
            res[name] = [recall([s.search(v, probe=[], leaf_probe=lp, rerank=100) for v in self.q], self.gt) for lp in (6, 12, 32)]
        print("recall mem", res["mem"], "low", res["low"])
        self.assertGreater(res["low"][-1], 0.9)
        for a, b in zip(res["mem"], res["low"]):
            self.assertAlmostEqual(a, b, delta=0.03)

    @unittest.skipUnless(BUILT, "build the native library first")
    def test_uint8_index_searches(self):
        x = np.fromfile(self.t / "base.u8bin", dtype=np.uint8, offset=8).reshape(-1, D)
        q = clustered(100, 40, 9, np.uint8)
        write_bin(self.t / "q8.u8bin", q)
        gt = ground_truth(x, q, 10)
        ix = native.Index(self.t / "low8")
        s = ix.searcher()
        self.assertGreater(recall([s.search(v, probe=[], leaf_probe=24, rerank=100) for v in q], gt), 0.9)

    @unittest.skipUnless(BUILT, "build the native library first")
    def test_reroute_on_lowmem_index(self):
        annlite.reroute(self.t / "low", self.t / "low2", root_max=40)
        m = self.meta("low2")
        self.assertEqual(len(m["route_levels"]), 1)
        ix = native.Index(self.t / "low2")
        s = ix.searcher()
        ids = [s.search(v, probe=[16], leaf_probe=32, rerank=100) for v in self.q]
        self.assertGreater(recall(ids, self.gt), 0.9)

    def test_leaf_nodes_of_several_pages(self):
        cfg = annlite.BuildConfig(threads=4, pq_m=16, leaf_node_pages=2)
        annlite.build_lowmem(str(self.t / "base.u8bin"), str(self.t / "low_k2"), cfg=cfg, budget_mb=16, pseudo=0)
        m = self.meta("low_k2")
        self.assertEqual(m["leaf_node_pages"], 2)
        self.assertEqual((self.t / "low_k2" / "leaf.bin").stat().st_size, m["leaf_pages"] * 2 * PAGE)
        self.assertTrue(np.array_equal(np.sort(raw_ids(self.t / "low_k2", m)), np.arange(m["n"])))

    def test_cli_budget_flag(self):
        cli_main(["build", str(self.t / "base.u8bin"), str(self.t / "cli"), "--budget-mb", "16", "--tmp", str(self.t / "spill"),
                  "--pseudo", "0", "--threads", "2"])
        self.assertTrue((self.t / "cli" / "meta.json").exists())
        self.assertIn("lowmem", self.meta("cli")["stats"])

    def test_base_file_gather_and_buckets(self):
        x = np.fromfile(self.t / "base.fbin", dtype=np.float32, offset=8).reshape(-1, D)
        b = BaseFile(str(self.t / "base.fbin"), np.float32)
        ids = np.array([5, 4, 3, 9000, 17, 18, 19, 0])
        self.assertTrue(np.array_equal(b.gather(ids), x[ids]))
        self.assertTrue(np.array_equal(b.read(100, 250), x[100:250]))
        b.close()
        bk = Buckets(self.t, "tst", 3, 0, "<u4")
        bk.add(np.array([0, 0, 2]), np.array([1, 2, 3], dtype="<u4"))
        bk.add(np.array([2]), np.array([9], dtype="<u4"))
        self.assertEqual(bk.take(2).tolist(), [3, 9])
        self.assertEqual(bk.take(1).tolist(), [])
        self.assertEqual(bk.take(0).tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
