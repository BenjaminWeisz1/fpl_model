"""Score the candidate on real non-penalty goals and assists (1b_combined/protocol.md, outcome check).

    python -u -X utf8 -m research.team_alignment.outcomes
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb


def main():
    f = pd.read_parquet(al.OUT / "frame_ctx.parquet")
    ent = pd.read_parquet(cb.OUT / "entrant_forecasts.parquet")
    p = cb.OUT / "final_forecasts.parquet"
    fin = pd.read_parquet(p) if p.exists() else None
    res = {}
    pl = (f.league + f.Player).to_numpy()
    ls = f.league + f.Season.astype(str)
    sets = {"LaLiga+Serie A 2021-25": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"}), "PL 2023-26": al.mask(f, {"premier_league": (2023, 2026)}),
            "PL 2025-26": al.mask(f, {"premier_league": (2025, 2026)})}
    for nm, yc, c in (("goals", "npg", "n"), ("assists", "assists", "x")):
        y = f[yc].fillna(0).to_numpy()
        arms = {"role+entrant": ent["entrant_" + c].to_numpy()} | ({"final": fin["final_" + c].to_numpy()} if fin is not None else {})
        for lab, m in sets.items():
            def matched(q, m=m, y=y):
                d = pd.DataFrame({"q": np.maximum(q[m], 1e-5), "y": y[m], "k": ls[m]})
                return (d.q * d.groupby("k").y.transform("sum") / d.groupby("k").q.transform("sum")).to_numpy()
            q0 = matched(f["p_" + c].to_numpy())
            l0 = q0 - y[m] * np.log(q0)
            for a, q in arms.items():
                q1 = matched(q)
                l1 = q1 - y[m] * np.log(q1)
                d = pd.DataFrame({"d": l1 - l0, "l": l0, "p": pl[m]}).groupby("p").sum().to_numpy()
                s = np.random.default_rng(9).multinomial(len(d), np.ones(len(d)) / len(d), size=2000) @ d
                T = f.groupby(["league", "Season"])["T"].rank(pct=True).to_numpy()[m]
                gap = [round(float(y[m][T > .8].sum() / z[T > .8].sum() - y[m][T <= .2].sum() / z[T <= .2].sum()), 3) for z in (q0, q1)]
                r = {"events": int(y[m].sum()), "loglik_change_pct": [round(float(v), 3) for v in (100 * d[:, 0].sum() / d[:, 1].sum(), *np.percentile(100 * s[:, 0] / s[:, 1], [2.5, 97.5]))], "gap today, new": gap}
                res[f"{nm} {lab} {a}"] = r
                print(nm, lab, a, r)
    n = f.n_prior.to_numpy()
    print("\nPL players under 20 appearances, xAG by season: actual / forecast (today, new), error change")
    for s in range(2018, 2027):
        k = (f.league.eq("premier_league") & (f.Season == s)).to_numpy() & (n < 20)
        y, a, b = f.y_x[k], f.p_x[k], ent.entrant_x[k]
        print(s, int(k.sum()), round(y.sum() / a.sum(), 2), round(y.sum() / b.sum(), 2), round(100 * (((y - b) ** 2).sum() / ((y - a) ** 2).sum() - 1), 2))
    (cb.OUT / "outcomes.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
