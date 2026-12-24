"""Do strong teams' players score more than their npxG says? (7_finishing/protocol.md)

    python -u -X utf8 -m research.team_alignment.team_finishing
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from fpl_model.player_ratings.build_player_ratings import SHRINKAGE_PRIOR
from research.team_alignment import alignment as al
from research.team_alignment import extras as ex
from research.team_alignment import final
from research.team_alignment import position_changes as pc
from research.team_alignment.deploy_check import gap

OUT = al.ROOT / "7_finishing"


def main():
    f, t, x = ex.load()
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, prem = (f.league + f.Player).to_numpy(), f.league.eq("premier_league").to_numpy()
    fit = al.mask(f, al.CHOOSE) & ~prem
    ls = (f.league + f.Season.astype(str)).to_numpy()
    tm = f.drop_duplicates("tm")
    z = np.log(f["T"].to_numpy() / f.league.str.cat(f.Season.astype(str)).map(tm.groupby(tm.league + tm.Season.astype(str))["T"].mean()).to_numpy())
    o = f.sort_values(["league", "order"], kind="stable")
    by = o.groupby(["league", "Player"], sort=False)
    g0, x0 = [(by[c].cumsum() - o[c]).reindex(f.index).to_numpy() for c in ("npg", "y_n")]
    conv = (g0 + SHRINKAGE_PRIOR) / (x0 + SHRINKAGE_PRIOR)
    choose = al.mask(f, al.CHOOSE)
    sets = {"LaLiga+Serie A": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"}), "PL 2023-26": al.mask(f, {"premier_league": (2023, 2026)})}
    res = {}

    def match(q, y, m):
        """Level-match to the league-season's actual total, so only the shape is scored."""
        d = pd.DataFrame({"q": np.maximum(q[m], 1e-6), "y": y[m], "k": ls[m]})
        return (d.q * d.groupby("k").y.transform("sum") / d.groupby("k").q.transform("sum")).to_numpy()

    for nm, c, ev in (("goals", "n", "npg"), ("assists", "x", "assists")):
        y = f[ev].fillna(0).to_numpy()
        X = final.matrix(f, t, x, r, c, [])
        q = np.maximum(X @ ex.ridge(X[fit], f["y_" + c].to_numpy()[fit]), 0)
        fin = conv if c == "n" else 1.
        q, today = q * fin, f["p_" + c].to_numpy() * fin
        nll = lambda g, m: float((lambda a: (a - y[m] * np.log(a)).sum())(match(q * np.exp(g * z), y, m)))      # noqa: B023, E731
        g = minimize_scalar(nll, bounds=(-.5, 1), args=(choose,), method="bounded").x
        each = {k: round(float(minimize_scalar(nll, bounds=(-.5, 1), args=(m,), method="bounded").x), 3) for k, m in
                {**{lg: choose & f.league.eq(lg).to_numpy() for lg in al.CHOOSE}, **sets}.items()}
        print(nm, "g", round(g, 3), "fitted separately (description only):", each)
        res[nm] = {"g": g, "each": each}
        new = q * np.exp(g * z)
        for s, m in sets.items():
            L = {k: (lambda a: a - y[m] * np.log(a))(match(v, y, m)) for k, v in (("today", today), ("new", q), ("new+T", new))}       # noqa: B023
            G = gap(f, m, y, [q, new])
            res[nm][s] = {"new v today": [round(float(v), 3) for v in al.boot(L["today"], L["new"], pl[m])], "T^g v new": [round(float(v), 3) for v in al.boot(L["new"], L["new+T"], pl[m])],
                          "gap today": gap(f, m, y, [today, new])["today"], "gap new": G["today"], "gap with T^g": G["new"]}
            print("  ", s, res[nm][s])
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
