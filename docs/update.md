# Insert, delete, compact

`annlite_update` changes an index in place. It is a single-writer tool: run one at a time (an `flock` on `INDEX/.update.lock` refuses a second one). Searchers see the changes after they reopen the index.

```bash
annlite insert base.idx new.fbin              # new.fbin: same dimension and element type as the index
annlite delete base.idx ids.txt               # one id per line, or a .u32 binary file
annlite compact base.idx                      # optional cleanup
```

Add `--json` to print the tool's statistics line.

## Insert

`annlite insert INDEX VECTORS.bin [--first-id ID] [--buffer-mb 4] [--copies 2]`

Ids continue after the largest id the index has seen (also deleted ones); `--first-id` overrides. An id that is already live is refused. For each vector the tool descends the routing levels, appends the raw vector to the end of `raw.bin`, and puts its PQ entry into the nearest leaf:

1. in a spare slot if there is one;
2. otherwise over the boundary copy with the largest distance ratio (copies are redundant by construction);
3. otherwise the page is split by a median cut, and its parent gets one more entry (a full parent splits too, and the resident root grows by one entry).

Up to `--copies` boundary copies of the new vector go into spare slots of neighboring leaves. Updates are buffered (`--buffer-mb`) and flushed in page order, so several updates of one page cost one write.

Measured on a 200k × 64 float32 index with 50k inserts: 3.5k vectors/s, 5.2 KB written and 9.2 KB read per insert, on a loaded machine. Recall at a fixed search setting: 0.991 on the base index, 0.977 after the inserts (against ground truth over base + new vectors); a fresh build over all 250k measured 0.959 at the same setting.

## Delete

`annlite delete INDEX IDS [--mode log|flag]`

| Mode | Writes | Cost | Resident memory |
|---|---|---|---|
| `log` (default) | appends the raw slot to `dellog.bin` | 4 B per delete, no page writes (25k deletes in 9 ms) | `n_slots / 8` bytes bitmap, loaded at open |
| `flag` | sets the DELETED bit in the raw record and the slot's bit in `tomb.bin` | about 2 KB per delete (25k deletes in 0.4 s) | same bitmap |

Both take effect for newly opened searchers immediately and a deleted id is never returned. Unknown and already deleted ids are counted and skipped.

`annlite compact INDEX [--raw]` folds `dellog.bin` into `tomb.bin` and removes the entries of deleted vectors from the leaf pages, which frees slots for later inserts. It is not needed for correctness. `--raw` also sets the DELETED flags in the raw records. Deleted raw slots are not reused; space comes back only by rebuilding.

## After an update

- Reopen searchers: root, deletion bitmap and pinned pages are loaded at open.
- Rerun `annlite heat` if you use a memory budget (`heat.bin` is ignored once the page counts change). The pseudo-queries written at build time describe the old data.
- `annlite reroute` refuses an updated index; rebuild instead.
- Search while a writer runs is safe in tests (35k queries during a 50k insert, no errors, duplicates or out-of-range ids), but a searcher opened in the middle of a flush may see a transient mismatch; reopen it.

## Limits

- **Drift.** Centroids stay fixed, so recall at fixed parameters degrades as the distribution shifts. With 40k of 60k vectors drawn from new clusters, recall at leaf_probe 6 was 0.97 after the update against 0.99 for a fresh build. Rebuild after the data has grown or changed substantially.
- **No crash recovery.** A kill leaves the index openable (a small commit protocol covers root and meta, tested with 36 random kills), but it can lose the vectors of the batch in flight: they stay in `raw.bin` and the id map but are missing from the leaves. Re-insert them under new ids. `flag` mode killed halfway: rerun the same delete.
- Writes of one 4 KiB page are assumed atomic and there are no checksums.
- Ids and slots must stay below 2³¹.
- Indexes built with `--leaf-node-pages` greater than 1 are not supported.
- Verified on Linux; the macOS path (`F_NOCACHE`, `F_FULLFSYNC`, no `O_DIRECT`) has been reviewed but not run.
