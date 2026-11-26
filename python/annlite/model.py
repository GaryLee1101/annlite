"""Latency model of a query (docs/tuning.md).

Inputs are a device profile (completion time of a round of B concurrent reads), the engine's
CPU costs measured on this device with one short run, and the page counts of a candidate
configuration, which do not depend on the device.

  level-synchronous (slack = 0):
      T = T_setup + sum_l [ max(R(b_l), R(1) + b_l c_l) + c_l + 2 t_loop ]
  progress-scaled admission (slack > 0):
      T = T_setup + T_first + max(T_IO, T_CPU) + T_tail + n_loops t_loop

b_l: pages read at level l; c_l: CPU time per page of level l; R(B): completion time of B
concurrent reads. T_IO is the sustained service time of the overlapped middle levels, T_CPU
their processing time, T_tail the final re-rank, which cannot overlap.
"""
import math


def interp_log(table, x):
    """Log-log interpolation of a {width: value} table; linear extrapolation beyond the ends."""
    ks = sorted(table)
    x = min(max(x, ks[0]), ks[-1] * 4)
    for lo, hi in zip(ks, ks[1:]):
        if x <= hi:
            f = (math.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo))
            return math.exp(math.log(table[lo]) * (1 - f) + math.log(table[hi]) * f)
    return table[ks[-1]] * x / ks[-1]


class Device:
    """Read-round times of a storage device, from `annlite profile`."""

    def __init__(self, round_us):
        self.R = {int(k): float(v) for k, v in round_us.items()}
        top = 128 if 128 in self.R else max(self.R)
        self.S = self.R[top] / top  # sustained service time per read with a full queue

    def round(self, b):
        return 0.0 if b <= 0 else interp_log(self.R, b)


def cpu_costs(row, meta):
    """Per-page CPU costs of the engine from one level-synchronous run (a bench result row)."""
    reads, proc = row["reads"], row["level_proc_us"]
    nl = len(reads)
    per = [proc[l] / max(reads[l], 1e-9) for l in range(nl)]
    return dict(route=per[0] if nl > 2 else None, leaf=per[nl - 2], raw=per[nl - 1], lut=row["lut_us"],
                root_per_code=(row["root_us"] - row["lut_us"]) / max(meta["root"], 1),
                loop=max(0.0, (row["mean_us"] - row["wait_us"] - row["proc_us"] - row["root_us"]) / max(row["loops"], 1)))


def predict(dev, cpu, meta, row, mode):
    """Latency in microseconds of a configuration (replay row) under a runtime mode (io_mode, adc_workers)."""
    io, workers = mode
    reads = row["ssd_reads"]
    nl = len(reads)
    # Distance workers parallelize the PQ scan of a batch; merging stays serial.
    par = 1.0 / (1 + workers) * 0.65 + 0.35 if workers else 1.0
    c = [(cpu["route"] if l < nl - 2 else cpu["leaf"]) * par for l in range(nl - 1)] + [cpu["raw"]]
    loop = cpu["loop"] * (0.35 if io == 2 else 1.0)  # a polling submission thread removes most system calls
    setup = cpu["lut"] + cpu["root_per_code"] * meta["root"]
    R = dev.round
    if row.get("slack", 1) == 0:
        t = setup
        for l in range(nl):
            t += max(R(reads[l]), R(1) + reads[l] * c[l]) + c[l] + 2 * loop
        return t
    first = R(reads[0]) + reads[0] * c[0]
    mid = sum(reads[1:-1])
    body = max(mid * dev.S, sum(reads[l] * c[l] for l in range(1, nl - 1)))
    tail = R(reads[-1] * 0.25) + reads[-1] * c[-1] * 0.25  # most raw reads overlap the leaf tail
    return setup + first + body + tail + row.get("loops", 20) * loop
