"""Command line: python -m annlite <command> ..."""
import argparse
import json
import sys
from pathlib import Path


def ints(s):
    return [int(v) for v in s.split(",") if v]


def cmd_build(a):
    from .build import BuildConfig, build

    cfg = BuildConfig(pq_m=a.pq_m, leaf_avg=a.leaf_avg, leaf_maxrep=a.leaf_maxrep, leaf_eps=a.leaf_eps,
                      leaf_node_pages=a.leaf_node_pages, coarse=a.coarse, root_max=a.root_max, threads=a.threads)
    if a.budget_mb is not None:
        from .build_lowmem import build_lowmem

        build_lowmem(a.data, a.out, dtype=a.dtype, cfg=cfg, budget_mb=a.budget_mb, tmp=a.tmp, pseudo=a.pseudo)
        return
    build(a.data, a.out, dtype=a.dtype, cfg=cfg, pseudo=a.pseudo, cache=a.cache)


def cmd_reroute(a):
    from .build import reroute

    reroute(a.src, a.out, root_max=a.root_max)


def cmd_convert(a):
    from .binio import convert_int8_to_uint8

    convert_int8_to_uint8(a.src, a.dst)


def cmd_gt(a):
    from .binio import write_bin
    from .ground_truth import ground_truth

    write_bin(a.out, ground_truth(a.data, a.queries, a.k))


def cmd_info(a):
    ix = Path(a.index)
    m = json.loads((ix / "meta.json").read_text())
    mib = 1 << 20
    print(f"vectors       {m['n']:,} x {m['d']} {m['dtype']}")
    print(f"PQ code       {m['pq_m']} bytes; leaf node {m['leaf_node_pages']} page(s), {m['leaf_pages']:,} leaves")
    print(f"routing       {len(m['route_levels'])} SSD level(s), root {m['root']:,} entries")
    print(f"resident      {m['resident_bytes'] / mib:.3f} MiB (root + codebook)")
    print(f"storage       {sum(m['files'].values()) / mib:,.0f} MiB = {m['storage_amplification']:.2f}x the raw vectors")
    for name in ("tuned.json", "heat.bin", "pseudo_query.bin"):
        print(f"{name:<13} {'yes' if (ix / name).exists() else 'no'}")


def cmd_profile(a):
    from .profile import profile, save

    p = profile(a.path, size_gb=a.size_gb, keep_probe=a.keep_probe, affinity=a.cpu)
    save(p, a.out)
    io = p["io"]
    print(f"io modes {io['modes']}; round time of B concurrent 4 KiB reads (us):")
    print("  " + "  ".join(f"B={w}: {v:.0f}" for w, v in io["round_us"].items()))
    print(f"wrote {a.out}")


def cmd_heat(a):
    from .heat import make_heat
    from .tune import pseudo_workload

    w = dict(query=a.queries, gt=a.gt) if a.queries else pseudo_workload(a.index)
    print(make_heat(a.index, w))


def _tuned_params(a, meta):
    """(params dict, runtime dict) from --tuned or the explicit flags."""
    levels = len(meta["route_levels"])
    if a.tuned:
        t = json.loads(Path(a.tuned).read_text())
        return t["params"], t.get("runtime", {})
    if a.leaf_probe is None or a.rerank is None:
        sys.exit("give --tuned tuned.json, or --probe/--leaf-probe/--rerank")
    probe = ints(a.probe) if a.probe else []
    if len(probe) != levels:
        sys.exit(f"this index has {levels} routing level(s): --probe needs {levels} width(s)")
    return dict(probe=probe, leaf_probe=a.leaf_probe, rerank=a.rerank, slack=a.slack), {}


def cmd_search(a):
    from .runner import bench

    meta = json.loads((Path(a.index) / "meta.json").read_text())
    params, runtime = _tuned_params(a, meta)
    cfg = dict(index=a.index, query=a.queries, gt=a.gt, nq=a.nq, warmup=a.warmup, threads=a.threads, k=a.k,
               arena_pages=runtime.get("arena_pages", a.arena_pages), io_mode=runtime.get("io_mode", a.io_mode),
               adc_workers=runtime.get("adc_workers", a.adc_workers), cache_mb=a.cache_mb,
               backend=runtime.get("backend", a.backend), pread_threads=a.pread_threads,
               params=[params])
    if a.cpus:
        cfg["affinity"] = a.cpus
    r = bench(cfg)[0]
    print(f"recall@{a.k} {r['recall']:.4f}   mean {r['mean_us']:.0f} us   p99 {r['p99_us']:.0f} us   "
          f"{r['qps']:.0f} QPS ({a.threads} thread(s))")
    print(f"pages/query {sum(r['ssd_reads']):.1f} ({', '.join(f'{v:.1f}' for v in r['ssd_reads'])})   "
          f"resident {r['resident_bytes'] / (1 << 20):.3f} MiB")


def cmd_query(a):
    import numpy as np

    from .binio import read_bin, write_bin
    from .native import Index, load_tuned

    ix = Index(a.index, cache_mb=a.cache_mb)
    q = read_bin(a.queries, ix.dtype, mmap=False)
    t = load_tuned(a.tuned)
    s = ix.searcher(tuned=t)
    out = np.full((len(q), a.k), -1, dtype=np.int32)
    for i in range(len(q)):
        r = s.search(q[i], tuned=t, k=a.k)
        out[i, :len(r)] = r
    write_bin(a.out, out)


def cmd_tune(a):
    from .profile import load as load_profile
    from .tune import tune

    grid = {}
    for k, v in (("probe", a.probe), ("probe2", a.probe2), ("leaf", a.leaf), ("rerank", a.rerank), ("slack", a.slack)):
        if v:
            grid[k] = ints(v)
    r = tune(a.indexes, a.profile, recall=a.recall, margin=a.margin, cores=a.cores, cpus=a.cpus, cache_mb=a.cache_mb,
             arena_pages=a.arena_pages, verify_k=a.verify_k, preset=a.preset, grid_override=grid or None,
             workload=dict(query=a.queries, gt=a.gt) if a.queries else None,
             test=(a.test_queries, a.test_gt) if a.test_queries else None, replay_in=a.replay,
             replay_threads=a.replay_threads)
    replay = r.pop("replay")
    if a.replay_out:
        Path(a.replay_out).write_text(json.dumps(replay))
    out = a.out or str(Path(r["index"]) / "tuned.json")
    Path(out).write_text(json.dumps(r, indent=1))
    p, rt = r["params"], r["runtime"]
    print(f"index {r['index']}\nprobe {p['probe']}  leaf_probe {p['leaf_probe']}  rerank {p['rerank']}  slack {p['slack']}  "
          f"io_mode {rt['io_mode']}  adc_workers {rt['adc_workers']}")
    print(f"predicted {r['predicted_us']:.0f} us, measured {r['verified_us']:.0f} us at pseudo-recall {r['verified_recall']:.4f}"
          + ("" if r["meets_target"] else "   (below target: no verified configuration reached it)"))
    if "test" in r:
        print(f"test queries: recall {r['test']['recall']:.4f}, mean {r['test']['mean_us']:.0f} us")
    print(f"wrote {out}")


def _show_update(r, a, what):
    if a.json:
        print(json.dumps(r))
    else:
        print(what(r))


def cmd_insert(a):
    from .update import insert

    r = insert(a.index, a.vectors, first_id=a.first_id, buffer_mb=a.buffer_mb, copies=a.copies, io_threads=a.io_threads)
    _show_update(r, a, lambda r: (
        f"inserted {r['inserted']:,} vectors (ids {r['first_id']}..{r['last_id']}) in {r['seconds']:.2f} s "
        f"({r['vec_per_s']:.0f}/s); {r['leaf_splits']} leaf splits; {r['bytes_written_per_insert'] / 1024:.2f} KiB written "
        f"per insert; index now holds {r['n_slots']:,} slots"))


def cmd_delete(a):
    from .update import delete

    r = delete(a.index, a.ids, mode=a.mode, buffer_mb=a.buffer_mb, io_threads=a.io_threads)
    _show_update(r, a, lambda r: (
        f"deleted {r['deleted']:,} vectors ({r['missing_ids']} unknown ids, {r['already_deleted']} already deleted) "
        f"in {r['seconds']:.2f} s, mode {r['mode']}, {r['bytes_written_per_delete']:.1f} B written per delete; "
        f"deletion bitmap {r['deletion_bitmap_bytes'] / 1024:.1f} KiB resident"))


def cmd_compact(a):
    from .update import compact

    r = compact(a.index, raw=a.raw, leaf=not a.no_leaf, io_threads=a.io_threads)
    _show_update(r, a, lambda r: (
        f"folded {r['log_entries_folded']:,} log entries; removed {r['entries_removed']:,} dead leaf entries "
        f"({r['pages_rewritten']} pages rewritten) in {r['seconds']:.2f} s"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="annlite", description="ANNLite: a low-memory SSD vector index")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="build an index from a bin file")
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--dtype", choices=["float32", "uint8"])
    p.add_argument("--pq-m", type=int, default=0, help="PQ bytes per vector (default: divisor of d near 32)")
    p.add_argument("--leaf-avg", type=int, default=64)
    p.add_argument("--leaf-maxrep", type=int, default=4)
    p.add_argument("--leaf-eps", type=float, default=2.0)
    p.add_argument("--leaf-node-pages", type=int, default=1)
    p.add_argument("--coarse", type=int, default=0)
    p.add_argument("--root-max", type=int, default=4096)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--pseudo", type=int, default=500, help="pseudo-queries to write for tuning (0 = none)")
    p.add_argument("--cache", help="directory for reusable clustering results")
    p.add_argument("--budget-mb", type=float, help="bounded-memory (out-of-core) build with about this much working memory")
    p.add_argument("--tmp", help="directory for the spill files of a bounded-memory build (default: next to OUT)")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("reroute", help="rebuild the routing levels of an index (another root size) sharing its leaves")
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--root-max", type=int)
    p.set_defaults(fn=cmd_reroute)

    p = sub.add_parser("convert", help="int8 bin file to uint8 (adds 128)")
    p.add_argument("src")
    p.add_argument("dst")
    p.set_defaults(fn=cmd_convert)

    p = sub.add_parser("gt", help="exact ground truth of a query file")
    p.add_argument("data")
    p.add_argument("queries")
    p.add_argument("out")
    p.add_argument("-k", type=int, default=100)
    p.set_defaults(fn=cmd_gt)

    p = sub.add_parser("info", help="summarize an index")
    p.add_argument("index")
    p.set_defaults(fn=cmd_info)

    p = sub.add_parser("profile", help="measure the storage device")
    p.add_argument("path", help="directory on the device that will hold the index")
    p.add_argument("-o", "--out", default="profile.json")
    p.add_argument("--size-gb", type=float, default=1.0)
    p.add_argument("--cpu", type=int, help="pin read-round measurements to this CPU (SQPOLL checks use a second allowed CPU)")
    p.add_argument("--keep-probe", action="store_true")
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("heat", help="trace page read counts for the memory budget")
    p.add_argument("index")
    p.add_argument("--queries")
    p.add_argument("--gt")
    p.set_defaults(fn=cmd_heat)

    p = sub.add_parser("search", help="measure recall, latency and throughput")
    p.add_argument("index")
    p.add_argument("queries")
    p.add_argument("--gt", required=True)
    p.add_argument("--tuned")
    p.add_argument("--probe", help="comma list, one width per routing level")
    p.add_argument("--leaf-probe", type=int)
    p.add_argument("--rerank", type=int)
    p.add_argument("--slack", type=float, default=1.0)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--nq", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cache-mb", type=float, default=0)
    p.add_argument("--io-mode", type=int, default=0)
    p.add_argument("--adc-workers", type=int, default=0)
    p.add_argument("--arena-pages", type=int, default=256)
    p.add_argument("--backend", default="auto", choices=["auto", "io_uring", "pread"])
    p.add_argument("--pread-threads", type=int, default=16)
    p.add_argument("--cpus", help="restrict to these CPUs, e.g. 2 or 0-3 (Linux)")
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("query", help="write the top-k ids of every query to a bin file")
    p.add_argument("index")
    p.add_argument("queries")
    p.add_argument("out")
    p.add_argument("--tuned", required=True)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--cache-mb", type=float, default=0)
    p.set_defaults(fn=cmd_query)

    p = sub.add_parser("tune", help="choose search parameters for this device and a recall target")
    p.add_argument("indexes", nargs="+", help="index directories (several = structure variants)")
    p.add_argument("--profile", required=True)
    p.add_argument("--recall", type=float, default=0.95)
    p.add_argument("--margin", type=float, default=0.01, help="added to the target on pseudo-queries")
    p.add_argument("--cores", type=int, default=1, help="cores one query thread may use")
    p.add_argument("--cpus", help="CPUs to pin to, e.g. 1-3")
    p.add_argument("--cache-mb", type=float, default=0)
    p.add_argument("--arena-pages", type=int, default=1024)
    p.add_argument("--verify-k", type=int, default=6)
    p.add_argument("--preset", default="default", choices=["default", "small"])
    p.add_argument("--probe")
    p.add_argument("--probe2")
    p.add_argument("--leaf")
    p.add_argument("--rerank")
    p.add_argument("--slack")
    p.add_argument("--queries", help="tune on these queries instead of the pseudo-queries")
    p.add_argument("--gt")
    p.add_argument("--test-queries")
    p.add_argument("--test-gt")
    p.add_argument("--replay", help="reuse a replay table written by --replay-out")
    p.add_argument("--replay-out")
    p.add_argument("--replay-threads", type=int)
    p.add_argument("-o", "--out")
    p.set_defaults(fn=cmd_tune)

    def update_common(p, buffer=True):
        if buffer:
            p.add_argument("--buffer-mb", type=float, default=4.0, help="memory for batching updates (default 4)")
        p.add_argument("--io-threads", type=int, help="page reads/writes in flight (default 8, at most 8)")
        p.add_argument("--json", action="store_true", help="print the tool's statistics as one JSON line")

    p = sub.add_parser("insert", help="add vectors to an index in place (ids continue after the largest id)")
    p.add_argument("index")
    p.add_argument("vectors", help="bin file of the index's dtype and dimension")
    p.add_argument("--first-id", type=int, help="id of the first new vector (default: largest existing id + 1)")
    p.add_argument("--copies", type=int, help="boundary copies per inserted vector (default 2, 0 = none)")
    update_common(p)
    p.set_defaults(fn=cmd_insert)

    p = sub.add_parser("delete", help="delete vectors by id")
    p.add_argument("index")
    p.add_argument("ids", help="text file with one id per line, or a .u32 binary file")
    p.add_argument("--mode", choices=["log", "flag"], default="log",
                   help="log: append the slot to dellog.bin (4 B per delete); flag: also mark the raw record")
    update_common(p)
    p.set_defaults(fn=cmd_delete)

    p = sub.add_parser("compact", help="fold the delete log into tomb.bin and drop dead entries from the leaves")
    p.add_argument("index")
    p.add_argument("--raw", action="store_true", help="also set the DELETED flag in the raw records of logged deletes")
    p.add_argument("--no-leaf", action="store_true", help="only fold the log, do not rewrite leaf pages")
    update_common(p, buffer=False)
    p.set_defaults(fn=cmd_compact)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
