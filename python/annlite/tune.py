"""Cost-based configuration: choose the search parameters and runtime mode of an index for
this device and a recall target (docs/tuning.md).

  1. calibrate  engine CPU costs on this device from one short run per index
  2. replay     recall and pages per level of every grid configuration on pseudo-queries
                (device independent; can run elsewhere with --replay-out / --replay)
  3. predict    latency of every (configuration, runtime mode) with the model
  4. verify     measure the K best predictions on this device, keep the fastest that meets the target
  5. evaluate   optionally run the choice on real test queries
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

from . import model
from .profile import load as load_profile
from .runner import bench

PRESETS = {
    "default": dict(probe=[16, 24, 32, 48, 64], probe2=[32, 64, 128], leaf=[48, 64, 96, 128, 160, 192, 256, 384],
                    rerank=[30, 60, 90, 120], slack=[0, 1]),
    "small": dict(probe=[24, 48], probe2=[64], leaf=[64, 128, 192, 256], rerank=[40, 90], slack=[0, 1]),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def parse_cpus(spec):
    """'2' / '1-3' / '0,2-3' -> [ints]."""
    out = []
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def grid(g, levels):
    if levels == 0:
        probes = [[]]
    elif levels == 1:
        probes = [[p] for p in g["probe"]]
    else:
        probes = [[p] + [q] * (levels - 1) for p in g["probe"] for q in g["probe2"]]
    return [dict(probe=pr, leaf_probe=lf, rerank=rr, slack=sl)
            for pr, lf, rr, sl in itertools.product(probes, g["leaf"], g["rerank"], g["slack"])]


def widen(g, f=2):
    out = dict(g)
    for k in ("probe", "probe2", "leaf", "rerank"):
        out[k] = sorted(set(g[k]) | {v * f for v in g[k]})
    return out


def pseudo_workload(index):
    p = Path(index)
    w = dict(query=str(p / "pseudo_query.bin"), gt=str(p / "pseudo_gt.bin"))
    if (p / "pseudo_ids.bin").exists():
        w["self_ids"] = str(p / "pseudo_ids.bin")
    if not Path(w["query"]).exists():
        raise FileNotFoundError(f"{index} has no pseudo-queries; build with pseudo > 0 or pass --queries and --gt")
    return w


def n_queries(path):
    import numpy as np
    return int(np.fromfile(path, dtype=np.int32, count=1)[0])


def split(total, want):
    """(measured, warm-up) query counts for a file of `total` queries."""
    warm = min(50, total // 4)
    return min(want, total - warm), warm


class Runner:
    """Runs the benchmark driver on one index with fixed runtime settings."""

    def __init__(self, index, workload, cache_mb, arena_pages, cpus, backend="auto"):
        self.index, self.w, self.cache_mb, self.arena_pages, self.cpus = str(index), workload, cache_mb, arena_pages, cpus
        self.backend = backend

    def run(self, params, mode=(0, 0), nq=None, warmup=0, threads=1):
        total = n_queries(self.w["query"])
        cfg = dict(index=self.index, nq=min(nq or total, total), warmup=warmup, threads=threads,
                   arena_pages=self.arena_pages, io_mode=mode[0], adc_workers=mode[1], cache_mb=self.cache_mb,
                   backend=self.backend,
                   params=params, **self.w)
        need = 1 + (mode[0] == 2) + mode[1]
        if self.cpus:
            cfg["affinity"] = ",".join(map(str, self.cpus[:need]))
        return bench(cfg)


def calibrate(runner, meta):
    levels = len(meta["route_levels"])
    p = dict(probe=[32] * levels, leaf_probe=96, rerank=60, slack=0)
    total = n_queries(runner.w["query"])
    nq, warm = split(total, 100)
    return model.cpu_costs(runner.run([p], nq=nq, warmup=warm)[0], meta)


def replay(runner, meta, g, threads):
    return [{k: r[k] for k in ("probe", "leaf_probe", "rerank", "slack", "recall", "ssd_reads", "loops")}
            for r in runner.run(grid(g, len(meta["route_levels"])), threads=threads)]


def modes_for(cores, io_modes, max_workers):
    out = []
    for io in io_modes:
        for w in range(0, max_workers + 1):
            if 1 + (io == 2) + w <= cores:
                out.append((io, w))
    return out


def tune(indexes, profile, recall=0.95, margin=0.01, cores=1, cpus=None, cache_mb=0.0, arena_pages=1024,
         verify_k=6, preset="default", grid_override=None, workload=None, test=None, replay_in=None,
         replay_threads=None, max_workers=3):
    """Choose a configuration. Returns a dict that `annlite.load_tuned` reads."""
    prof = load_profile(profile) if isinstance(profile, (str, Path)) else profile
    dev = model.Device(prof["io"]["round_us"])
    backend = prof["io"].get("backend", "auto")
    io_modes = [m for m in (0, 2) if m in prof["io"]["modes"]]
    modes = modes_for(cores, io_modes, max_workers)
    cpu_list = parse_cpus(cpus) if cpus else None
    if cpu_list and len(cpu_list) < cores:
        raise ValueError("--cpus lists fewer CPUs than --cores")
    replay_threads = replay_threads or max(1, (os.cpu_count() or 2) // 2)
    thr = recall + margin
    loaded = json.loads(Path(replay_in).read_text()) if replay_in else {}
    saved, cands, info = {}, [], {}
    for ix in map(str, indexes):
        name = Path(ix).name
        meta = json.loads((Path(ix) / "meta.json").read_text())
        w = workload or pseudo_workload(ix)
        if cache_mb > 0 and not (Path(ix) / "heat.bin").exists():
            from .heat import make_heat
            log(name, "tracing page heat")
            make_heat(ix, w)
        r = Runner(ix, w, cache_mb, arena_pages, cpu_list, backend)
        cpu = calibrate(r, meta)
        log(name, "calibrated", {k: (round(v, 3) if v is not None else None) for k, v in cpu.items()})
        g = dict(PRESETS[preset], **(grid_override or {}))
        rows = loaded.get(name)
        for attempt in range(3):
            if rows is None:
                t0 = time.time()
                rows = replay(r, meta, g, replay_threads)
                log(name, f"replayed {len(rows)} configurations in {time.time() - t0:.0f}s")
            if any(x["recall"] >= thr for x in rows) or attempt == 2:
                break
            log(name, f"no configuration reaches {thr:.3f}; widening the grid")
            g, rows = widen(g), None
        saved[name] = rows
        info[name] = dict(runner=r, meta=meta, cpu=cpu)
        for row in rows:
            if row["recall"] >= thr:
                for mode in modes:
                    cands.append(dict(index=name, row=row, mode=mode, pred_us=model.predict(dev, cpu, meta, row, mode)))
    if not cands:
        raise RuntimeError(f"no configuration reaches recall {thr:.3f} on the pseudo-queries; pass a wider grid")
    cands.sort(key=lambda c: c["pred_us"])
    best_model = cands[0]
    log("model pick", best_model["index"], best_model["row"]["probe"], best_model["row"]["leaf_probe"],
        best_model["row"]["rerank"], best_model["row"]["slack"], best_model["mode"], round(best_model["pred_us"]), "us")

    verified = []
    for c in cands[:verify_k]:
        r = info[c["index"]]["runner"]
        total = n_queries(r.w["query"])
        nq, warm = split(total, 300)
        p = {k: c["row"][k] for k in ("probe", "leaf_probe", "rerank", "slack")}
        m = r.run([p], mode=c["mode"], nq=nq, warmup=warm)[0]
        verified.append(dict(c, verify_us=m["mean_us"], verify_recall=m["recall"]))
        log("verify", c["index"], p, c["mode"], f"pred {c['pred_us']:.0f} us measured {m['mean_us']:.0f} us recall {m['recall']:.4f}")
    ok = [v for v in verified if v["verify_recall"] >= thr]
    chosen = min(ok or verified, key=lambda v: v["verify_us"])
    row = chosen["row"]
    out = dict(
        index=str(Path(next(str(i) for i in indexes if Path(i).name == chosen["index"]))),
        target_recall=recall, margin=margin, cores=cores, cache_mb=cache_mb,
        params={k: row[k] for k in ("probe", "leaf_probe", "rerank", "slack")},
        runtime=dict(io_mode=chosen["mode"][0], adc_workers=chosen["mode"][1], arena_pages=arena_pages, backend=backend),
        pseudo_recall=row["recall"], predicted_us=chosen["pred_us"], verified_us=chosen["verify_us"],
        verified_recall=chosen["verify_recall"], meets_target=bool(ok),
        model_pick=dict(index=best_model["index"], params={k: best_model["row"][k] for k in ("probe", "leaf_probe", "rerank", "slack")},
                        mode=best_model["mode"], predicted_us=best_model["pred_us"]),
        cpu_costs={k: v for k, v in info[chosen["index"]]["cpu"].items()}, profile=str(profile) if isinstance(profile, (str, Path)) else None,
        replay=saved, created=time.strftime("%F %T"))
    if test:
        r = Runner(out["index"], dict(query=test[0], gt=test[1]), cache_mb, arena_pages, cpu_list, backend)
        total = n_queries(test[0])
        nq, warm = split(total, 1000)
        t = r.run([out["params"]], mode=(out["runtime"]["io_mode"], out["runtime"]["adc_workers"]), nq=nq, warmup=warm)[0]
        out["test"] = dict(recall=t["recall"], mean_us=t["mean_us"], p99_us=t["p99_us"], nq=nq)
        log("test queries", out["test"])
    return out


def save_tuned(result, path):
    """Write the chosen configuration to `path` (the replay table is kept out of the file)."""
    Path(path).write_text(json.dumps({k: v for k, v in result.items() if k != "replay"}, indent=1))
