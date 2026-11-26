# Search

## Parameters

A query scans the resident root, then reads batches of pages from the SSD: the routing levels, the leaf pages, and the raw-vector pages of the candidates it re-ranks. The search parameters set the width of each batch.

| Parameter | Meaning | Effect |
|---|---|---|
| `probe` | List with one width per routing level (`annlite info` shows how many the index has; an index without routing levels takes `[]`). `probe[0]` pages are read at the top routing level, `probe[1]` at the next, and so on | Wider = higher recall, more reads |
| `leaf_probe` | Leaf pages read (the last routing level keeps this many children). With no routing level they are chosen directly from the root | The main recall/latency knob |
| `rerank` | Candidate vectors re-ranked with exact distances; each costs at most one raw page read | Fixes PQ ranking errors; cheap compared to `leaf_probe` |
| `k` | Neighbors returned (10) | |
| `slack` | Admission slack, default 1. A page of the next level is read as soon as it ranks inside the best `⌈slack·f·width⌉` candidates, where `f` is the fraction of the current level already processed. 0 waits for the whole level | 1 overlaps levels and cuts latency when the device has idle parallelism; use 0 on storage that serves reads one at a time |
| `merge_gap`, `merge_max`, `merge_gap_raw` | Read leaf (raw) pages at most `merge_gap` (`merge_gap_raw`) pages apart with one request of at most `merge_max` pages. -1 = off | For serial storage (eMMC, SD) only; not combinable with a memory budget |

A first guess for 128-d data at 95% recall@10 on a 10M-vector index with one routing level is `probe [48]`, `leaf_probe 192`, `rerank 90`. The right values depend on dataset and device: use `annlite tune` ([tuning.md](tuning.md)) to choose them.

Runtime options, set when a searcher is created:

| Option | Default | Meaning |
|---|---|---|
| `io_mode` | 0 | 0: sleep until reads complete. 1: busy-poll completions (a core spins; lowest latency). 2: kernel submission thread plus polling (two cores; io_uring only) |
| `arena_pages` | 256 | 4 KiB read buffers per searcher (1 MiB). A full arena defers reads, so a small arena bounds memory and costs latency when a query reads more pages. Large indexes read thousands of pages: use 4096–8192 (16–32 MiB) |
| `adc_workers` | 0 | Extra threads that compute PQ distances of arrived pages. Helps slow CPUs on fast SSDs; each worker spins, so count it as a core |
| `backend` | auto | `io_uring` or `pread` (a thread pool of `pread_threads`, default 16, used on macOS and when liburing is missing) |
| `cache_mb` | 0 | Memory budget for pinned pages, below |
| `direct_io` | true | Bypass the OS page cache |

## Command line

```bash
annlite search base.idx query.fbin --gt gt.ibin --probe 48 --leaf-probe 192 --rerank 90
# recall@10 0.9548   mean 1168 us   p99 1604 us   849 QPS (1 thread(s))
# pages/query 242.1 (48.0, 194.1, 66.1)   resident 0.214 MiB
```

It runs the first `--nq` (1000) queries after `--warmup` (200) warm-up queries taken from the end of the file, one query at a time per thread. `--threads 16 --nq 10000 --warmup 0` measures throughput. `--cpus 2` (Linux) pins the process. `--tuned tuned.json` replaces the parameter flags. The `pages/query` line lists the reads per level: routing levels, leaf pages, raw pages.

`annlite query base.idx queries.fbin ids.ibin --tuned tuned.json` writes the ids of the nearest neighbors of every query to a `bin` file.

For a custom measurement call `annlite_bench run.json` directly. The config names the index, queries and ground truth and lists any number of `params` entries; it prints one JSON line per entry with recall, latency, throughput and per-level page counts. Run it with `annlite_bench` alone to see the keys, or read the header of `tools/bench.cpp`.

## Python

```python
import annlite
from annlite import native

index = native.Index("base.idx", cache_mb=0)        # shared, read-only
searcher = index.searcher(arena_pages=1024)           # one per thread, created in that thread
ids = searcher.search(query, probe=[48], leaf_probe=192, rerank=90, k=10)   # numpy array of original ids

tuned = native.load_tuned("base.idx/tuned.json")
searcher = index.searcher(tuned=tuned)               # runtime options from the tuning
ids = searcher.search(query, tuned=tuned)
```

`query` is a vector of the index's element type (`index.dtype`, `index.dim`). Calls release the GIL, so several threads can search at once, each with its own `Searcher`.

## C++ and C

`include/annlite/annlite.h` declares `Index::open`, `Searcher::search` and the option structs; `include/annlite/annlite_c.h` is the C interface that the Python package uses. `examples/search.cpp` is a complete program:

```bash
g++ -std=c++17 -O2 -Iinclude examples/search.cpp -Lbuild -lannlite -o search_example
LD_LIBRARY_PATH=build ./search_example base.idx query.fbin 192 90 48
```

A `Searcher` is used by one thread at a time and must be used from the thread that created it. The `Index` is shared. `Searcher::search` returns up to `k` original ids, nearest first, and fills a `QueryStats` (time per phase, pages per level) when given one.

## Memory budget

The resident footprint consists of the root and PQ codebook. Extra memory buys fewer SSD reads: the engine can pin the routing levels and the most-read leaf and raw pages.

```bash
annlite heat base.idx                      # trace page reads on the pseudo-queries -> base.idx/heat.bin
annlite search base.idx query.fbin --gt gt.ibin --tuned base.idx/tuned.json --cache-mb 256
```

With `cache_mb`, open pins the top routing levels that fit, then fills the rest of the budget with the pages that have the highest read counts in `heat.bin`. Pinned pages are counted in `resident_bytes` and need no I/O. `heat.bin` depends only on the index; make it once with the pseudo-queries or with a log of real queries (`annlite heat base.idx --queries q.fbin --gt gt.ibin`). `tune --cache-mb` accounts for the pinned pages when it counts reads.
