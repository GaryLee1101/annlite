# Device profile and tuning

This part is optional. You can always pass `probe`, `leaf_probe`, `rerank` and the runtime options by hand ([search.md](search.md)). Tuning chooses them for the device you run on: the fastest configuration that reaches a recall target. Two commands do it:

```bash
annlite profile /mnt/ssd -o profile.json                                  # once per device
annlite tune base.idx --profile profile.json --recall 0.95                # once per index and device
```

The model has no trained weights. Its inputs are measured: the device's read behavior (`profile`), the engine's CPU costs on this device (a short run inside `tune`), and, for every candidate configuration, recall and pages read per level on pseudo-queries (a replay). Nothing is fitted to latency measurements of the configurations themselves.

## 1. Profile the device

```bash
annlite profile /mnt/ssd -o profile.json [--size-gb 1] [--cpu 2]
```

`profile` writes a probe file (1 GiB by default) into the given directory, which must be on the device that holds the index, reads random 4 KiB pages from it, and deletes it. For every width B in 1, 2, 4, …, 256 it measures the mean time until a round of B concurrent reads has completed, then checks which `io_mode`s this machine supports. It takes a few seconds on NVMe and a few minutes on an SD card. Run it on an idle device, once per device and storage, and reuse the file for every index.

```json
{
 "version": 1,
 "host": {"system": "Linux", "machine": "x86_64", "release": "7.0.0-38-generic", "cpus": 16},
 "storage": {"path": "/mnt/ssd", "probe_gb": 1.0},
 "io": {
  "backend": "io_uring", "direct": true,
  "modes": [0, 1, 2],
  "round_us": {"1": 47.3, "2": 50.6, "4": 62.7, "8": 83.8, "16": 120.5, "32": 171.2, "64": 246.8, "128": 378.4, "256": 622.3},
  "p99_round_us": {"1": 50.0, "...": "..."}
 }
}
```

`round_us[B]` is the time of a round of B concurrent reads. Its shape is what matters: on a parallel NVMe SSD it grows slowly with B, so a wide batch costs little more than one read; on storage that serves reads one at a time (eMMC) it grows linearly, and the tuner then prefers fewer, narrower rounds. `modes` lists the `io_mode`s that worked.

## 2. Tune

```bash
annlite tune base.idx --profile profile.json --recall 0.95 --cores 1
```

`base.idx` needs the pseudo-queries written at build time. The command

1. **calibrates** the engine on this machine: one short level-synchronous run gives the CPU time per page at each level, per raw vector, for the lookup table and the root scan;
2. **replays** a grid of configurations (probe widths × leaf widths × rerank sizes × slack: 320 points for an index with one routing level, 64 with none, 960 with two; `--preset small` is a tenth of that) on the pseudo-queries, recording recall and pages read per level. This depends on the data and the index but not on the device, so it can run elsewhere (below). The grid widens by itself if nothing reaches the target;
3. **predicts** the latency of every configuration whose pseudo-recall reaches `--recall + --margin` under every runtime mode that fits in `--cores` (io mode 0 or 2, 0 to `cores-1` distance workers), with the model of [model.py](../python/annlite/model.py):

   level-synchronous (`slack = 0`): `T = T_setup + Σ_l [ max(R(b_l), R(1) + b_l·c_l) + c_l + 2·t_loop ]`

   progress-scaled admission (`slack = 1`): `T = T_setup + T_first + max(T_IO, T_CPU) + T_tail + n_loops·t_loop`

   where `b_l` are the pages read at level `l`, `c_l` the CPU time per page, `R(B)` the round time from the profile, `T_IO` the sustained service time of the overlapped levels and `T_tail` the final re-rank;
4. **verifies** the `--verify-k` best predictions (6) by running them on this device, and keeps the fastest one that meets the target.

```
00:00:10 base.idx calibrated {'route': 1.717, 'leaf': 0.969, 'raw': 0.239, 'lut': 30.4, 'root_per_code': 0.092, 'loop': 0.197}
00:00:14 base.idx replayed 320 configurations in 41s
00:00:14 model pick base.idx [24] 64 40 1 (2, 0) 559 us
00:00:14 verify base.idx {'probe': [24], 'leaf_probe': 64, 'rerank': 40, 'slack': 1} (2, 0) pred 559 us measured 601 us recall 0.9833
...
index base.idx
probe [24]  leaf_probe 64  rerank 40  slack 1  io_mode 2  adc_workers 0
predicted 559 us, measured 601 us at pseudo-recall 0.9833
wrote base.idx/tuned.json
```

Options that matter:

| Option | Meaning |
|---|---|
| `--recall` | Target Recall@10 (0.95) |
| `--margin` | Added to the target on pseudo-queries (0.01). Pseudo-queries are base vectors with themselves removed and are easier than real queries, so real recall usually comes out a few tenths of a point lower. Give a real query sample with `--queries Q --gt G` to tune on it directly (set `--margin 0`), or check the choice with `--test-queries Q --test-gt G` |
| `--cores`, `--cpus` | Cores one query thread may use, and which CPUs to pin to (`--cpus 1-3`). With one core only io mode 0 and no workers are tried |
| `--cache-mb` | Memory budget for pinned pages ([search.md](search.md#memory-budget)); tuned with the same budget you deploy with |
| `--arena-pages` | Read arena you deploy with (1024). Measure with the real value: a small arena defers reads |
| several indexes | `annlite tune a.idx b.idx c.idx`: variants of one dataset (other `--pq-m`, a `reroute`d root, other `--leaf-node-pages`). The result names the best structure |
| `--probe`, `--probe2`, `--leaf`, `--rerank`, `--slack` | Comma lists that replace the grid (`--probe2` = widths of routing levels below the first) |
| `--replay-out F`, `--replay F` | Save the replay table on a workstation, load it on the device to skip step 2 |

On a small device, build the index on a workstation, copy the index directory to the device, and run `annlite profile` and `annlite tune` there; the device needs only `numpy` and the compiled tools. To save device time run the replay on the workstation (`annlite tune ... --replay-out r.json`), copy `r.json` and run `annlite tune ... --replay r.json` on the device.

## 3. The result: `tuned.json`

```json
{
 "index": "base.idx",
 "target_recall": 0.95, "margin": 0.01, "cores": 1, "cache_mb": 0,
 "params":  {"probe": [24], "leaf_probe": 64, "rerank": 40, "slack": 1},
 "runtime": {"io_mode": 2, "adc_workers": 0, "arena_pages": 1024, "backend": "io_uring"},
 "pseudo_recall": 0.9833, "predicted_us": 559, "verified_us": 601, "verified_recall": 0.9833,
 "meets_target": true,
 "model_pick": {"...": "the best prediction before verification"},
 "cpu_costs": {"...": "calibration of this device"},
 "test": {"recall": 0.9916, "mean_us": 422, "p99_us": 538, "nq": 250}
}
```

`params` and `runtime` are everything a deployment needs; the other fields document how it was chosen (`test` appears with `--test-queries`). `meets_target: false` means that none of the verified configurations reached the target on the pseudo-queries: widen the grid or lower the target.

## 4. Use it

- Command line: `annlite search base.idx q.fbin --gt gt.ibin --tuned base.idx/tuned.json`; `annlite query base.idx q.fbin ids.ibin --tuned ...`.
- Python: `tuned = native.load_tuned(path)`, then `index.searcher(tuned=tuned)` applies the runtime options and `searcher.search(q, tuned=tuned)` the parameters.
- C++/C: copy `params` into `SearchParams` and `runtime` into `SearcherOptions`.
- Tune again when the device or storage changes, when the index is rebuilt or `reroute`d, or when the dataset has grown by tens of percent through inserts. The profile only changes with the device.

`tune` optimizes the latency of one query at a time. For throughput, run `annlite search --threads N` with the tuned parameters.
