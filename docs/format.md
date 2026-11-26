# Index format

An index is a directory. Every SSD node is one 4 KiB page: a header (`u16` entry count, `u16` reserved) followed by fixed-size entries. All integers are little-endian.

| File | Content |
|---|---|
| `raw.bin` | Raw vectors, stored once, ordered by primary leaf. `raw_per_page` records per page, record = vector (`d` elements) + `u32` original id. Slot `s` is record `s % raw_per_page` of page `s / raw_per_page`. Id top bit = deleted. |
| `leaf.bin` | Leaf nodes of `leaf_node_pages` consecutive pages. Entry = `u32` raw slot + `pq_m`-byte PQ code. Primary entries first, then boundary copies. Slot top bit = copy (an update may evict it). |
| `route.bin` | Routing levels, bottom-up. Entry = `u32` child page + PQ code of the child's centroid. Level 0 points into `leaf.bin` (page = node × `leaf_node_pages`), higher levels point into `route.bin`. |
| `root_codes.bin`, `root_ptr.bin` | The resident top level: PQ codes (`root` × `pq_m` bytes) and the `u32` page each entry points to (a page of the top routing level, or a leaf page when there is no routing level). |
| `pq.bin` | PQ codebook, `float32`, `pq_m` × 256 × `d/pq_m`. |
| `meta.json` | `n`, `d`, `dtype`, `pq_m`, `leaf_entry`, `route_entry`, `raw_record`, `raw_per_page`, `raw_pages`, `leaf_pages` (nodes), `leaf_node_pages`, `route_levels` (pages per level, bottom-up), `root`, `files`, `storage_amplification`, `resident_bytes`, build `config` and `stats`. |
| `leaf_centers.npy`, `pq_centroids.npy` | Builder state used by `annlite reroute`. Not read by the engine. |

Optional files:

| File | Written by | Content |
|---|---|---|
| `pseudo_query.bin`, `pseudo_gt.bin`, `pseudo_ids.bin` | `annlite build` | Vectors sampled from the data as queries, their exact neighbors without themselves, and their ids (dropped from results). Used by `tune` and `heat`. |
| `heat.bin` | `annlite heat` | `u32` read counts per leaf node, then per raw page. Ranks pages for the memory budget. |
| `tuned.json` | `annlite tune` | Chosen search parameters and runtime options. |
| `tomb.bin`, `dellog.bin` | `annlite delete` | Deleted raw slots: a bitmap (1 bit per slot) and an append-only list of `u32` slots. Loaded into one bitmap at open (`n_slots / 8` bytes). |
| `idmap.bin` | `annlite_update` | `u32` raw slot per vector id, for deletion by id. |

A query reads the root from memory, then one batch of pages per routing level, one batch of leaf pages and one batch of raw pages: `route_levels + 2` dependent rounds.
