"""Step 4b's check: arrivals' forecasts with the old-league rate worth 2 matches instead of 10 (series protocol, amendment 4).

Only 2026/27 arrivals carry old-league rates, so training rows and models are unchanged; their 2026/27 rows are rebuilt.

Run (about 3 minutes):
    python -u -X utf8 -m research.defcon.evaluate_arrival_cap
"""
import json

import numpy as np

from research.defcon import evaluate_series as ev
from research.defcon import series_frames as sf

CAP = 2.0


def main():
    old = sf.load()
    path, scope_builder = sf.CACHE.with_name("frames_cap2.pkl"), sf.production_scope
    keep = sf.CACHE
    sf.production_scope = lambda: scope_builder({"PRIOR_MAX_K": CAP})
    sf.CACHE = path
    new = sf.load()
    sf.CACHE, sf.production_scope = keep, scope_builder
    carriers = {p for p, v in old["priors"].items() if v[-1][0] == 2026}
    result = {}
    for pos in "DM":
        heads = [ev.Head(pos, f) for f in (old, new)]
        for name, w in (("blend", None), ("model alone", 1.0)):
            (rows, a), (rows_new, b) = (h.means([2026], w=w, beta=None) for h in heads)
            if not rows[sf.KEYS].equals(rows_new[sf.KEYS]):
                raise ValueError("the two frames have different rows")
            m = rows["Player"].isin(carriers).to_numpy()
            print(f"{pos} {name}: {m.sum()} rows, {rows['Player'][m].nunique()} players, hit {rows['Hit'][m].mean():.3f}, "
                  f"cap 10 {ev.chance(a, rows)[m].mean():.3f}, cap 2 {ev.chance(b, rows)[m].mean():.3f}; others move {np.abs(a - b)[~m].max():.4f}")
            result[f"{pos} {name}"] = ev.show("cap 2 v cap 10", rows[m], ev.losses(rows, b)[m], ev.losses(rows, a)[m])
    ev.record("4b_cap", "arrivals", result)
    print(json.dumps({k: v["all"] for k, v in result.items()}))


if __name__ == "__main__":
    main()
