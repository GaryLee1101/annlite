"""Page heat: how often queries read each leaf node and raw page (docs/search.md, "Memory budget")."""
import json
from pathlib import Path

from .runner import bench


def make_heat(index, workload, params=None, arena_pages=4096):
    """Run the workload once and write <index>/heat.bin (u32 counts per leaf node, then per raw page).

    `workload` is a dict with query and gt (and self_ids for pseudo-queries), e.g. the
    pseudo-queries written at build time.
    """
    index = Path(index)
    meta = json.loads((index / "meta.json").read_text())
    levels = len(meta["route_levels"])
    params = params or dict(probe=[48] * levels, leaf_probe=192, rerank=90, slack=1)
    bench(dict(index=str(index), nq=1 << 30, warmup=0, threads=1, arena_pages=arena_pages, params=[params],
               heat_out=str(index / "heat.bin"), **workload))
    return index / "heat.bin"
