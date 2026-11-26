# Build an index

## Input

A `bin` file: two `int32` (count, dimension) followed by the rows. The element type follows the extension: `.fbin` float32, `.u8bin` or `.bbin` uint8. Other extensions need `--dtype float32|uint8`. Only L2 distance is supported.

int8 data (SPACEV) is converted with `annlite convert in.i8bin out.u8bin`, which adds 128 and leaves squared L2 distances unchanged.

## Build

```bash
annlite build base.fbin base.idx
annlite info base.idx
```

`build` writes the index directory (layout in [format.md](format.md)):

1. Two-stage k-means cuts the data into leaves of about `--leaf-avg` vectors. A leaf that exceeds one page is split along its direction of largest variance.
2. A PQ codebook is trained on a sample, and every vector gets a `--pq-m`-byte code.
3. Raw vectors are written once, in leaf order. Leaf pages hold (slot, code) entries. Each vector is also copied into the spare slots of the nearest other leaves, most ambiguous vectors first, so replicas cost no extra pages (`--leaf-maxrep`, `--leaf-eps`).
4. Routing pages are built bottom-up over the leaf centroids until the top level has at most `--root-max` entries. That top level is the only part kept in memory.
5. `--pseudo N` vectors are sampled as queries, with their exact neighbors, for `tune` and `heat`.

| Option | Default | Meaning |
|---|---|---|
| `--pq-m` | divisor of d that is a multiple of 4, closest to 32 | PQ code bytes per vector. Shorter codes shrink leaf pages' storage and need wider probes; 32 is the default for 96-128 dimensions |
| `--root-max` | 4096 | Resident root entries. Larger roots remove a routing level (one fewer dependent read round) and use more memory: `root-max × (pq-m + 4)` bytes |
| `--leaf-avg` | 64 | Target vectors per leaf before replicas fill the page |
| `--leaf-maxrep`, `--leaf-eps` | 4, 2.0 | A vector is copied into at most `leaf-maxrep − 1` other leaves whose distance is within `leaf-eps` times that of its own leaf |
| `--leaf-node-pages` | 1 | Pages per leaf node. More pages per node means fewer, larger reads; useful only on storage that serves reads serially (eMMC, SD) |
| `--coarse` | from N | First-stage k-means cells (about √N/3, rounded to a power of two) |
| `--threads` | min(8, cores) | Faiss threads. More threads than free cores slow k-means down sharply |
| `--pseudo` | 500 | Pseudo-queries to write; 0 skips them (and `tune`) |
| `--cache DIR` | – | Reuse the clustering for builds that differ only in `--pq-m` or `--leaf-node-pages` |

Resident memory of a searcher is fixed by the index, not by N: `root-max × (pq-m + 4)` bytes for the root plus `256 × 4 × d` bytes for the codebook. Each searcher also owns a read arena (`arena_pages × 4 KiB`, 1 MiB by default).
Storage is the raw vectors times about 1.25–1.7, depending on code length and dimension (`annlite info` prints the exact ratio).

The in-memory builder needs RAM for per-vector tables (about 0.4 KB per vector) on top of the page cache for the data file: 10M × 128-d uint8 peaks near 4 GiB. For larger datasets or smaller machines use the bounded-memory builder below.

## Ground truth and pseudo-queries

`recall` needs exact neighbors of the query set:

```bash
annlite gt base.fbin query.fbin gt.ibin -k 100      # exact top-100, int32, streams the data
```

Pseudo-queries are sampled from the data itself, so `tune` runs without any real query. They are easier than real queries; see [tuning.md](tuning.md) for the recall margin.

## Variants of one index

`reroute` rebuilds only the routing levels and the root and shares `raw.bin`, `leaf.bin` and the codebook with the source through symlinks, so a variant costs seconds and no extra storage:

```bash
annlite reroute base.idx base_flat.idx --root-max 100000    # no routing level if there are fewer leaves than this
annlite reroute base.idx base_small.idx --root-max 512      # smaller root, one more routing level
```

`tune` takes several variants and picks the structure that is fastest on the device (`annlite tune base.idx base_flat.idx ...`). Variants that change the leaves (`--pq-m`, `--leaf-node-pages`, `--leaf-avg`) are separate builds; `--cache` makes the second one cheaper.

## Bounded-memory build

```bash
annlite build base.fbin base.idx --budget-mb 256 [--tmp /mnt/scratch]
```

`--budget-mb` switches to an out-of-core builder that writes the same index format with working memory set by the budget instead of by N. The base file is never loaded or memory-mapped; it is read in chunks and by id.

1. A sample trains the PQ codebook and the coarse k-means.
2. Pass 1 streams the data and spills only the `u32` ids of each coarse cell.
3. Each cell is loaded alone (vectors are re-read by id) and cut into leaves by k-means, so fine partitions still see all their data.
4. Pass 2 streams the data again, finds each vector's nearest leaves through an index over the leaf centers, and spills ids per cell.
5. Per cell, oversize leaves are split, boundary copies fill the spare slots, and raw records and leaf pages are written at their final offsets. Routing and root are built as in the in-memory builder.

The budget sets the chunk and sample sizes, the number of coarse cells, how many cells are processed at once, and the in-memory spill buffer. Peak RSS is not a hard cap: Python, numpy and faiss need about 75 MB before any data is touched.

| | in-memory | `--budget-mb 128` |
|---|---|---|
| SIFT1M (1M × 128 float32), 4 threads: peak RSS | – | 184 MB |
| SIFT1M: build time | – | 59 s |
| SIFT1M: leaves / storage amplification | 15,943 / 1.272 | 15,933 / 1.272 |
| SIFT1M: Recall@10 at probe/leaf/rerank 16/64/40 | 0.914 | 0.916 |
| 32/96/60 | 0.955 | 0.956 |
| 48/192/90 | 0.983 | 0.986 |
| 2M × 64 float32: peak RSS | 2034 MB | 192 MB (budget 64), 275 MB (256), 399 MB (1024) |

Temporary files go to `--tmp` (default: next to the output) in a directory that is removed when the build ends, also on failure. They hold ids only, about 130 bytes per vector at `pq-m 32` (292 MB for 2M vectors at budget 64). A bigger budget buffers more of it in memory.

Limits:
- The result is equivalent in quality, not identical to the in-memory build.
- float32 and uint8 only, fewer than 2³¹ vectors.
- Pass 2 and the per-cell gathers read the base file at random, so a base file on slow storage makes them I/O bound. `--pseudo` runs an exact scan of the whole file (about 50 s for 2M × 64); use `--pseudo 0` to skip it when you do not need `tune`.
- One very large coarse cell (highly skewed data) can exceed the budget.
- Verified on Linux. A 100M-scale run has not been done.
