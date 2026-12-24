"""Score the version that would go live: one rating per player, npxG without and xAG with the extra stats.

    python -u -X utf8 -m research.team_alignment.deploy_check
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import final
from research.team_alignment import position_changes as pc
from research.team_alignment.longer_range import lagged
from research.team_alignment.teammates import FINAL

DEPLOY = {"n": [], "x": FINAL["x"]}


def gap(f, m, y, qs, n=2000):
    """Top-fifth minus bottom-fifth of actual / forecast by team forecast, with team-season intervals; one row per forecast."""
    T = f.groupby(["league", "Season"])["T"].rank(pct=True).to_numpy()[m]
    cl = pd.factorize((f.league + f.Season.astype(str) + f.Team)[m])[0]
    hi, lo = T > .8, T <= .2
    cols = [y[m] * hi, y[m] * lo] + [q[m] * z for q in qs for z in (hi, lo)]
    d = np.column_stack([np.bincount(cl, weights=c) for c in cols])
    w = np.random.default_rng(4).multinomial(len(d), np.ones(len(d)) / len(d), size=n) @ d
    d = d.sum(0)
    g = lambda a, i: a[..., 0] / a[..., 2 + 2 * i] - a[..., 1] / a[..., 3 + 2 * i]        # noqa: E731
    out = [[round(float(g(d, i)), 3), *np.percentile(g(w, i), [2.5, 97.5]).round(3).tolist()] for i in range(len(qs))]
    z = np.abs(g(w, 1)) < np.abs(g(w, 0))
    return {"today": out[0], "new": out[1], "share of resamples where the new gap is smaller": round(float(z.mean()), 2)}


def main():
    f, t, x = ex.load()
    x = pd.read_parquet(cb.OUT / "features_final.parquet")
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, prem = (f.league + f.Player).to_numpy(), f.league.eq("premier_league").to_numpy()
    fit = al.mask(f, al.CHOOSE) & ~prem
    data = {h: lagged(f, t, x, r, h) for h in (0, 6, 10)}
    res = {}
    for nm, c, beta, out, sets in (("npxG", "n", .7, "npg", {"PL 2023-26": (2023, 2026), "PL 2025-26": (2025, 2026)}), ("xAG", "x", .8, "assists", {"PL 2025-26": (2025, 2026)})):
        y, ev = f["y_" + c].to_numpy(), f[out].fillna(0).to_numpy()
        b = ex.ridge(final.matrix(f, t, x, r, c, DEPLOY[c])[fit], y[fit])
        q = {}
        for h, (g, x2, r2, _) in data.items():
            x3 = x2.copy()
            x3["use_t_" + c] = x2["use_t_" + c].to_numpy() * f.Opp_Factor.to_numpy() ** (beta - 1)
            q[h] = np.maximum(final.matrix(g, t, x3, r2, c, DEPLOY[c]) @ b, 0), g["p_" + c].to_numpy()
        for lab, yrs in sets.items():
            m = al.mask(f, {"premier_league": yrs})
            o = {f"error, ratings {h} matches old": [round(float(v), 3) for v in al.boot(((y - q[h][1]) ** 2)[k], ((y - q[h][0]) ** 2)[k], pl[k])] for h in q for k in [m & data[h][3]]}
            new, old = q[0]
            o["gap " + nm] = gap(f, m, y, [old, new])
            o["gap " + out] = gap(f, m, ev, [old, new])
            a, z = [np.maximum(v[m] * ev[m].sum() / v[m].sum(), 1e-6) for v in (old, new)]
            d = pd.DataFrame({"a": a - ev[m] * np.log(a), "b": z - ev[m] * np.log(z), "p": pl[m]}).groupby("p").sum().to_numpy()
            s = np.random.default_rng(9).multinomial(len(d), np.ones(len(d)) / len(d), size=2000) @ d
            o["loglik " + out] = [round(float(v), 3) for v in (100 * (d[:, 1].sum() / d[:, 0].sum() - 1), *np.percentile(100 * (s[:, 1] / s[:, 0] - 1), [2.5, 97.5]))]
            o["level (actual / forecast) today, new"] = [round(float(y[m].sum() / v[m].sum()), 3) for v in (old, new)]
            res[f"{nm} {lab}"] = o
            print("\n", nm, lab, int(m.sum()))
            for k, v in o.items():
                print("   ", k, v)
    (cb.OUT / "deploy_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
