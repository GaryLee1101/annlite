"""Insert, delete and compact (annlite_update) on a small synthetic dataset.

    cmake -S . -B build && cmake --build build -j && python -m unittest tests.test_update

The index is built once; every test works on a copy of it, because updates are in place.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # keep BLAS and faiss modest on shared machines
    os.environ.setdefault(_v, "4")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # spinning OpenMP threads crawl on a busy machine

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import annlite  # noqa: E402
from annlite import native, runner, update  # noqa: E402
from annlite.binio import write_bin  # noqa: E402

try:
    runner.find_library()
    runner.find_tool("annlite_bench")
    runner.find_tool("annlite_update")
    BUILT = True
except FileNotFoundError:
    BUILT = False

PAGE = 4096
D = 48
SEARCH = dict(probe=[], leaf_probe=3, rerank=30)  # recall about 0.95: sensitive to a damaged index


def clustered(centers, n, seed, dtype=np.float32):
    rng = np.random.default_rng(seed)
    x = centers[rng.integers(0, len(centers), n)] + rng.normal(size=(n, centers.shape[1])).astype(np.float32)
    return x.astype(dtype)


def recall(ids, gt, k=10):
    return float(np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ids, gt)]))


def search_all(index_dir, queries, backend="auto", **params):
    ix = native.Index(index_dir)
    s = ix.searcher(backend=backend)
    return [s.search(v, **{**SEARCH, **params}) for v in queries]


def exact_gt(vectors, queries, k=100, ids=None):
    """Brute-force neighbors of `queries` among `vectors`, as ids (`ids[i]` names row i)."""
    x = np.asarray(vectors, dtype=np.float32)
    q = np.asarray(queries, dtype=np.float32)
    d2 = (x * x).sum(1)[None, :] - 2 * q @ x.T
    part = np.argpartition(d2, k, axis=1)[:, :k]
    gt = np.take_along_axis(part, np.argsort(np.take_along_axis(d2, part, 1), axis=1), 1)
    return gt if ids is None else np.asarray(ids)[gt]


def read_index_state(idx):
    """Everything the invariants need, from the files of an index directory."""
    idx = Path(idx)
    meta = json.loads((idx / "meta.json").read_text())
    d, m = meta["d"], meta["pq_m"]
    elem = 1 if meta["dtype"] == "uint8" else 4
    entry, per, rec = 4 + m, meta["raw_per_page"], meta["raw_record"]
    n = meta.get("n_slots", meta["n"])
    leaf = np.fromfile(idx / "leaf.bin", dtype=np.uint8).reshape(-1, PAGE)
    raw = np.fromfile(idx / "raw.bin", dtype=np.uint8).reshape(-1, PAGE)
    route = np.fromfile(idx / "route.bin", dtype=np.uint8).reshape(-1, PAGE)
    return dict(meta=meta, d=d, m=m, elem=elem, entry=entry, per=per, rec=rec, n=n, leaf=leaf, raw=raw, route=route,
                cap=meta["leaf_cap"], dir=idx)


def raw_ids(s):
    """Raw record ids (with the DELETED bit) of every slot."""
    slots = np.arange(s["n"])
    page, off = slots // s["per"], (slots % s["per"]) * s["rec"] + s["d"] * s["elem"]
    b = s["raw"][page[:, None], off[:, None] + np.arange(4)]
    return np.ascontiguousarray(b).view("<u4")[:, 0]


def leaf_entries(s):
    """(slot with COPY bit) of every entry of every leaf page, and the page counts."""
    leaf = s["leaf"]
    cnt = leaf[:, 0].astype(np.int64) | (leaf[:, 1].astype(np.int64) << 8)
    out = []
    for j in range(int(cnt.max()) if len(cnt) else 0):
        sel = cnt > j
        b = leaf[sel][:, 4 + j * s["entry"]:8 + j * s["entry"]]
        out.append(np.ascontiguousarray(b).view("<u4")[:, 0])
    return (np.concatenate(out) if out else np.zeros(0, dtype=np.uint32)), cnt


def dead_slots(s):
    """Slots that tomb.bin, dellog.bin or a raw DELETED flag mark as deleted."""
    dead = (raw_ids(s) >> 31).astype(bool)
    for name, kind in (("tomb.bin", "bits"), ("dellog.bin", "slots")):
        f = s["dir"] / name
        if not f.exists() or f.stat().st_size == 0:
            continue
        if kind == "bits":
            bits = np.unpackbits(np.fromfile(f, dtype=np.uint8), bitorder="little").astype(bool)
            bits = bits[:s["n"]]
            dead[:len(bits)] |= bits
        else:
            sl = np.fromfile(f, dtype="<u4")
            dead[sl[sl < s["n"]]] = True
    return dead


def check_invariants(tc, idx, expect_ids=None):
    """Meta, file sizes, capacity, references and ids of an index directory are consistent."""
    s = read_index_state(idx)
    meta, n = s["meta"], s["n"]
    tc.assertEqual(meta["n"], n)
    tc.assertEqual(meta["raw_pages"], (n + s["per"] - 1) // s["per"])
    tc.assertEqual(len(s["raw"]), meta["raw_pages"])           # page counts match file sizes
    tc.assertEqual(len(s["leaf"]), meta["leaf_pages"])
    tc.assertEqual(len(s["route"]), meta.get("route_pages", 0))
    tc.assertEqual((s["dir"] / "root_codes.bin").stat().st_size, meta["root"] * s["m"])
    tc.assertEqual((s["dir"] / "root_ptr.bin").stat().st_size, meta["root"] * 4)
    for name, size in meta["files"].items():
        tc.assertEqual((s["dir"] / name).stat().st_size, size, name)
    slots, cnt = leaf_entries(s)
    tc.assertLessEqual(int(cnt.max()), s["cap"], "page over capacity")
    copy, slot = slots >> 31, slots & 0x7FFFFFFF
    tc.assertLess(int(slot.max()), n)
    dead = dead_slots(s)
    primaries = np.bincount(slot[copy == 0], minlength=n)
    tc.assertTrue((primaries <= 1).all(), "a vector has two primary entries")
    tc.assertTrue((primaries[~dead] == 1).all(), "a live raw slot has no primary leaf entry")
    refs = np.bincount(slot, minlength=n)
    tc.assertTrue((refs[~dead] >= 1).all())
    ids = raw_ids(s) & 0x7FFFFFFF
    live_ids = ids[~dead]
    tc.assertEqual(len(np.unique(live_ids)), len(live_ids), "duplicate live ids")
    if expect_ids is not None:
        want = np.array(sorted(int(i) for i in expect_ids), dtype=np.int64)
        got = np.sort(live_ids.astype(np.int64))
        tc.assertTrue(np.array_equal(got, want), f"live ids differ: {len(got)} live, {len(want)} expected, "
                                                 f"{len(np.setdiff1d(got, want))} unexpected, {len(np.setdiff1d(want, got))} missing")
    # routing: walking down from the root reaches every routing page once, level by level
    # (route splits append pages at the end of route.bin, so levels need not stay contiguous),
    # and every leaf page exactly once
    root_ptr = np.fromfile(s["dir"] / "root_ptr.bin", dtype="<u4")
    levels = [lv["nodes"] for lv in meta["route_levels"]]
    tc.assertEqual(sum(levels), len(s["route"]))
    cnt = s["route"][:, 0].astype(np.int64) | (s["route"][:, 1].astype(np.int64) << 8)
    tc.assertLessEqual(int(cnt.max()) if len(cnt) else 0, (PAGE - 4) // s["entry"])
    tc.assertTrue((cnt > 0).all(), "empty routing page")
    level_pages = [int(v) for v in root_ptr]
    seen = []
    for j in range(len(levels) - 1, -1, -1):
        tc.assertEqual(len(level_pages), levels[j], f"routing level {j}")
        seen += level_pages
        nxt = []
        for p in level_pages:
            for e in range(cnt[p]):
                o = 4 + e * s["entry"]
                nxt.append(int(np.ascontiguousarray(s["route"][p, o:o + 4]).view("<u4")[0]))
        level_pages = nxt
    tc.assertEqual(sorted(seen), list(range(len(s["route"]))))
    tc.assertEqual(sorted(level_pages), list(range(len(s["leaf"]))))
    # id map, when present, agrees with raw.bin
    f = s["dir"] / "idmap.bin"
    if f.exists():
        im = np.fromfile(f, dtype="<u4")
        live = np.nonzero(~dead)[0]
        tc.assertTrue((im[ids[live]] == live).all())
    return s


def bench_recall(index, queries_path, gt_path, backend="auto", nq=300):
    row = runner.bench(dict(index=str(index), query=str(queries_path), gt=str(gt_path), nq=nq, warmup=0, threads=1,
                            backend=backend, params=[dict(**SEARCH, slack=1)]))[0]
    return row["recall"]


@unittest.skipUnless(BUILT, "build the native tools first")
class UpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.t = Path(cls.tmp.name)
        centers = np.random.default_rng(0).normal(size=(100, D)).astype(np.float32) * 3
        cls.x = clustered(centers, 20_000, 1)
        cls.new = clustered(centers, 5_000, 2)
        cls.q = clustered(centers, 300, 3)
        cls.allx = np.concatenate([cls.x, cls.new])
        write_bin(t / "base.fbin", cls.x)
        write_bin(t / "new.fbin", cls.new)
        write_bin(t / "q.fbin", cls.q)
        cfg = annlite.BuildConfig(threads=4)
        annlite.build(str(t / "base.fbin"), str(t / "base"), cfg=cfg, pseudo=0)
        write_bin(t / "all.fbin", cls.allx)
        annlite.build(str(t / "all.fbin"), str(t / "fresh"), cfg=cfg, pseudo=0)
        cls.gt0 = exact_gt(cls.x, cls.q)
        cls.gt1 = exact_gt(cls.allx, cls.q)
        cls.recall0 = recall(search_all(t / "base", cls.q), cls.gt0)
        cls.recall_fresh = recall(search_all(t / "fresh", cls.q), cls.gt1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy_index(self, name="base"):
        dst = self.t / f"work_{self._testMethodName}"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(self.t / name, dst)
        return dst

    # ------------------------------------------------------------------ insert
    def test_insert(self):
        idx = self.copy_index()
        r = update.insert(idx, self.t / "new.fbin")
        self.assertEqual((r["inserted"], r["first_id"], r["n_slots"]), (5000, 20000, 25000))
        self.assertGreater(r["leaf_splits"] + r["absorbed_evict"] + r["absorbed_spare"], 0)
        s = check_invariants(self, idx, expect_ids=range(25000))
        self.assertEqual(s["meta"]["n"], 25000)
        self.assertEqual(native.Index(idx).size, 25000)
        # the new vectors were stored with the ids that continue the base's
        self.assertTrue(np.array_equal(raw_ids(s)[20000:], np.arange(20000, 25000)))
        # queries over base + new find their neighbors as well as a fresh build does
        r1 = recall(search_all(idx, self.q), self.gt1)
        self.assertGreaterEqual(r1, self.recall_fresh - 0.02, (r1, self.recall_fresh))
        self.assertGreaterEqual(r1, self.recall0 - 0.02, (r1, self.recall0))
        # the new vectors themselves are found, including when asked for by their own value
        nq = self.new[:300]
        gt_new = exact_gt(self.allx, nq)
        r_new = recall(search_all(idx, nq), gt_new)
        r_new_fresh = recall(search_all(self.t / "fresh", nq), gt_new)
        self.assertGreaterEqual(r_new, r_new_fresh - 0.02, (r_new, r_new_fresh))
        top1 = [search_all(idx, nq[i:i + 1])[0][0] for i in range(0, 300, 5)]
        self.assertEqual(top1, [20000 + i for i in range(0, 300, 5)])
        # a second batch continues the ids and keeps the invariants; the same ids again are refused
        r = update.insert(idx, self.new[:100], buffer_mb=0.1)
        self.assertEqual(r["first_id"], 25000)
        check_invariants(self, idx, expect_ids=range(25100))
        with self.assertRaises(RuntimeError):
            update.insert(idx, self.new[:10], first_id=0)
        check_invariants(self, idx, expect_ids=range(25100))

    def test_insert_without_copies_and_unbuffered_direct_off(self):
        idx = self.copy_index()
        r = update.insert(idx, self.new[:120], copies=0, buffer_mb=0.01, direct=False)
        self.assertEqual(r["copies_placed"], 0)
        self.assertFalse(r["direct_io"])
        self.assertGreater(r["flushes"], 10)
        check_invariants(self, idx, expect_ids=range(20120))

    def test_insert_into_routed_index(self):
        """Full routing pages: inserts concentrated on two clusters split leaves, routing pages and the root."""
        t = self.t
        centers = np.random.default_rng(0).normal(size=(100, D)).astype(np.float32) * 3
        annlite.build(str(t / "base.fbin"), str(t / "routed"), pseudo=0,
                      cfg=annlite.BuildConfig(threads=4, leaf_avg=100, leaf_maxrep=1, root_max=2, route_fill=1.0))
        self.assertEqual(native.Index(t / "routed").route_levels, 1)
        total, splits, growth, vecs = 20000, 0, 0, [self.x]
        for seed in range(4):  # a few batches, until a routing page has split
            batch = clustered(centers[:2], 3000, 100 + seed)
            r = update.insert(t / "routed", batch)
            vecs.append(batch)
            total += 3000
            splits += r["route_splits"]
            growth += r["root_growth"]
            check_invariants(self, t / "routed", expect_ids=range(total))
            if splits and growth:
                break
        self.assertGreater(splits + growth, 0, "no routing page or root change was exercised")
        meta = json.loads((t / "routed" / "meta.json").read_text())
        self.assertEqual(meta["route_pages"], sum(lv["nodes"] for lv in meta["route_levels"]))
        gt = exact_gt(np.concatenate(vecs), self.q)
        r1 = recall(search_all(t / "routed", self.q, probe=[6]), gt)
        self.assertGreater(r1, 0.85, r1)
        shutil.rmtree(t / "routed")

    def test_uint8_index(self):
        rng = np.random.default_rng(5)
        centers = rng.uniform(40, 215, size=(40, 32))
        mk = lambda n, seed: np.clip(centers[np.random.default_rng(seed).integers(0, 40, n)]
                                     + np.random.default_rng(seed + 1).normal(scale=8, size=(n, 32)), 0, 255).astype(np.uint8)
        x, new = mk(5000, 10), mk(1000, 20)
        write_bin(self.t / "u8.u8bin", x)
        annlite.build(str(self.t / "u8.u8bin"), str(self.t / "u8"), cfg=annlite.BuildConfig(threads=4), pseudo=0)
        update.insert(self.t / "u8", new)
        s = check_invariants(self, self.t / "u8", expect_ids=range(6000))
        self.assertEqual(s["meta"]["dtype"], "uint8")
        ix = native.Index(self.t / "u8")
        sr = ix.searcher()
        hits = [sr.search(new[i], probe=[], leaf_probe=4, rerank=30)[0] == 5000 + i for i in range(0, 1000, 10)]
        self.assertGreaterEqual(np.mean(hits), 0.95)
        shutil.rmtree(self.t / "u8")

    # ------------------------------------------------------------------ delete and compact
    def leak_gt(self, deleted, path):
        """A gt file whose rows hold only deleted ids (the deleted true neighbors of each query):
        annlite_bench reports recall 0 exactly when no deleted id is ever returned."""
        rows = np.full((len(self.q), 10), -1, dtype=np.int32)
        for i, row in enumerate(self.gt0):
            gone = [v for v in row if v in deleted][:10]
            rows[i, :len(gone)] = gone
        write_bin(path, rows)
        return rows

    def check_deleted(self, idx, deleted, label):
        deleted = set(int(v) for v in deleted)
        res = search_all(idx, self.q)
        self.assertFalse(any(int(i) in deleted for r in res for i in r), f"{label}: deleted id returned")
        dv = np.array(sorted(deleted)[::7])  # queries equal to deleted vectors: their own id must not come back
        res = search_all(idx, self.x[dv])
        self.assertFalse(any(int(i) in deleted for r in res for i in r), f"{label}: deleted id returned for its own vector")
        self.assertEqual(bench_recall(idx, self.t / "q.fbin", self.t / "leak.ibin"), 0.0, f"{label}: annlite_bench leak")
        keep = np.array([i for i in range(len(self.x)) if i not in deleted])
        gt_rem = exact_gt(self.x[keep], self.q, ids=keep)
        r = recall(search_all(idx, self.q), gt_rem)
        self.assertGreaterEqual(r, self.recall0 - 0.02, (label, r, self.recall0))
        return r

    def run_delete_mode(self, mode, as_text):
        idx = self.copy_index()
        rng = np.random.default_rng(7)
        deleted = np.sort(rng.choice(len(self.x), 2000, replace=False))
        deleted_set = set(deleted.tolist())
        self.leak_gt(deleted_set, self.t / "leak.ibin")
        self.assertGreater(bench_recall(idx, self.t / "q.fbin", self.t / "leak.ibin"), 0.05, "positive control")
        ids_file = self.t / ("ids.txt" if as_text else "ids.u32")
        if as_text:
            ids_file.write_text("\n".join(str(i) for i in deleted) + "\n")
        else:
            deleted.astype("<u4").tofile(ids_file)
        r = update.delete(idx, ids_file, mode=mode)
        self.assertEqual((r["deleted"], r["missing_ids"]), (2000, 0))
        self.assertEqual(r["deletion_bitmap_bytes"], (20000 + 7) // 8)
        if mode == "log":
            self.assertEqual((idx / "dellog.bin").stat().st_size, 4 * 2000)
            self.assertEqual(r["bytes_written_per_delete"], 4.0)
            self.assertEqual(int((raw_ids(read_index_state(idx)) >> 31).sum()), 0)  # raw records untouched
        else:
            self.assertEqual(int((raw_ids(read_index_state(idx)) >> 31).sum()), 2000)
            self.assertFalse((idx / "dellog.bin").exists())
        # unknown and repeated ids are reported, not applied
        again = update.delete(idx, [int(deleted[0]), 10**8], mode=mode)
        self.assertEqual((again["deleted"], again["missing_ids"], again["already_deleted"]), (0, 1, 1))
        before = self.check_deleted(idx, deleted_set, mode)
        check_invariants(self, idx, expect_ids=set(range(20000)) - deleted_set)
        # compact: log folded into tomb.bin, dead entries leave the leaf pages
        c = update.compact(idx)
        self.assertGreater(c["entries_removed"], 2000)
        self.assertEqual((idx / "dellog.bin").stat().st_size if (idx / "dellog.bin").exists() else 0, 0)
        self.assertTrue((idx / "tomb.bin").exists())
        s = check_invariants(self, idx, expect_ids=set(range(20000)) - deleted_set)
        slots, _ = leaf_entries(s)
        self.assertFalse(dead_slots(s)[slots & 0x7FFFFFFF].any(), "dead entry left in a leaf page")
        after = self.check_deleted(idx, deleted_set, mode + " compacted")
        self.assertGreaterEqual(after, before - 0.01)
        # the compacted index reads through the pread backend as well
        self.assertEqual(bench_recall(idx, self.t / "q.fbin", self.t / "leak.ibin", backend="pread"), 0.0)
        pr = recall(search_all(idx, self.q, backend="pread"), exact_gt(self.x[sorted(set(range(20000)) - deleted_set)], self.q,
                                                                     ids=sorted(set(range(20000)) - deleted_set)))
        self.assertAlmostEqual(pr, after, delta=0.01)
        # compacting again is a no-op
        self.assertEqual(update.compact(idx)["entries_removed"], 0)

    def test_delete_log_and_compact(self):
        self.run_delete_mode("log", as_text=True)

    def test_delete_flag_and_compact(self):
        self.run_delete_mode("flag", as_text=False)

    def test_compact_raw_flags(self):
        idx = self.copy_index()
        ids = np.arange(0, 20000, 10)
        update.delete(idx, ids, mode="log")
        c = update.compact(idx, raw=True)
        self.assertEqual(c["slots_folded"], 2000)
        s = check_invariants(self, idx, expect_ids=set(range(20000)) - set(ids.tolist()))
        self.assertEqual(int((raw_ids(s) >> 31).sum()), 2000)

    def test_insert_after_delete_reuses_slots(self):
        idx = self.copy_index()
        deleted = np.arange(0, 20000, 4)  # a quarter of the vectors
        update.delete(idx, deleted, mode="log")  # pending in dellog.bin: insert must still purge them
        r = update.insert(idx, self.new[:2000])
        self.assertGreater(r["entries_purged"], 0)
        live = set(range(22000)) - set(deleted.tolist())
        s = check_invariants(self, idx, expect_ids=live)
        res = search_all(idx, self.q)
        self.assertFalse(any(int(i) in set(deleted.tolist()) for r_ in res for i in r_))
        self.assertGreater(len(s["leaf"]), 0)
        # a deleted id can be inserted again
        update.insert(idx, self.x[:1], first_id=0)
        check_invariants(self, idx, expect_ids=live | {0})

    # ------------------------------------------------------------------ interrupted runs and guards
    def test_recovery_after_interrupted_update(self):
        idx = self.copy_index()
        update.delete(idx, [5], mode="log")  # creates idmap.bin
        im = np.fromfile(idx / "idmap.bin", dtype="<u4")
        im[22000] = 20500  # an id whose slot was never committed
        im.tofile(idx / "idmap.bin")
        meta = json.loads((idx / "meta.json").read_text())
        (idx / ".update.dirty").write_text("")
        (idx / "meta.json.new").write_text(json.dumps({**meta, "rolled_forward": True}))
        (idx / "update.commit").write_text("meta.json\n")  # committed: must be rolled forward
        (idx / "root_ptr.bin.new").write_bytes(b"junk")      # never committed: must be dropped
        r = update.compact(idx)
        self.assertTrue(r["recovered_from_interrupted_update"])
        self.assertTrue(json.loads((idx / "meta.json").read_text())["rolled_forward"])
        for name in (".update.dirty", "update.commit", "meta.json.new", "root_ptr.bin.new"):
            self.assertFalse((idx / name).exists(), name)
        self.assertEqual(np.fromfile(idx / "idmap.bin", dtype="<u4")[22000], 0xFFFFFFFF)
        self.assertNotIn("recovered_from_interrupted_update", update.compact(idx))

    def test_single_writer_lock(self):
        import fcntl

        idx = self.copy_index()
        with open(idx / ".update.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "another annlite_update"):
                update.delete(idx, [1])
        update.delete(idx, [1])

    def test_cli_and_errors(self):
        idx = self.copy_index()
        from annlite import cli

        write_bin(self.t / "wrong.fbin", self.new[:10, :40])
        with self.assertRaises(RuntimeError):
            update.insert(idx, self.t / "wrong.fbin")
        with self.assertRaises(RuntimeError):
            update.delete(idx, self.t / "missing.txt")
        cli.main(["insert", str(idx), str(self.t / "new.fbin"), "--buffer-mb", "1"])
        (self.t / "d.txt").write_text("1\n2\n3\n")
        cli.main(["delete", str(idx), str(self.t / "d.txt"), "--mode", "flag"])
        cli.main(["compact", str(idx)])
        check_invariants(self, idx, expect_ids=set(range(25000)) - {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
