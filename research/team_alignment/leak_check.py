"""Scramble every outcome from a cut-off match onwards: features up to and including that match must not move.

    python -u -X utf8 -m research.team_alignment.leak_check
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import role_arm

OUTCOMES = ["y_n", "y_x", "npg", "assists", "shots", "touches_box", "final_third_passes", "xgot", "big_created", "crosses", "corners", "kp"]


def check(job):
    """Largest change in any feature before the cut-off, and after it (which must be above 0)."""
    lg, kind = job
    cb.EXTRA["kp"] = "kp"
    build = cb.features if kind == "features" else role_arm.role_features
    read = pd.read_parquet
    f = read(al.OUT / "frame_ctx.parquet")
    d = f[f.league.eq(lg)].sort_values("order", kind="stable")
    mid = d.match_id.iloc[int(len(d) * .7)]
    first = d.order[d.match_id.eq(mid)].min()
    late = f.league.eq(lg) & f.order.ge(first)
    g = f.copy()
    rng = np.random.default_rng(3)
    for c in OUTCOMES:
        g[c] = g[c].astype(float)
        g.loc[late, c] = rng.permutation(g.loc[late, c].to_numpy()) * 3 + .5
    a = build(lg)
    pd.read_parquet = lambda p, *x, **k: g.copy() if str(p).endswith("frame_ctx.parquet") else read(p, *x, **k)
    try:
        b = build(lg)
    finally:
        pd.read_parquet = read
    o = f.order.loc[a.index]
    upto = (o < first) | f.match_id.loc[a.index].eq(mid)
    # the match's own lines-up rows are forecasts too, so they belong before the cut-off
    dif = (a.astype(float) - b.astype(float)).abs().fillna(0)
    return lg, kind, int(upto.sum()), float(dif[upto].to_numpy().max()), dif[upto].max().loc[lambda s: s > 1e-9].index.tolist()[:8], round(float(dif[~upto].to_numpy().max()), 3)


def main():
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(check, [(lg, k) for lg in ("ligue_1", "premier_league") for k in ("features", "role")]):
            print("%s %s: rows before %d, largest change %.2e %s, after the cut-off %.3f" % r)


if __name__ == "__main__":
    main()
