"""Does the candidate stay ahead when its ratings are several matches old? (6_other/protocol.md, H1)

    python -u -X utf8 -m research.team_alignment.longer_range
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import extras as ex
from research.team_alignment import final
from research.team_alignment import position_changes as pc
from research.team_alignment.teammates import FINAL

OUT = al.ROOT / "6_other"


def lagged(f, t, x, r, h):
    """Inputs with player and team ratings h matches old, and which rows have them."""
    if h == 0:
        return f, x, r, np.ones(len(f), bool)
    o = f.sort_values(["league", "order"], kind="stable")
    by = o.groupby(["league", "Player"], sort=False)
    # attack and defence ratings h team-matches ago
    m = o.groupby("tm").agg(league=("league", "first"), Team=("Team", "first"), Opp=("Opponent", "first"), order=("order", "min"), a=("attack", "first"), d=("opp_def", "first")).sort_values(["league", "order"])
    a = (m.groupby(["league", "Team"]).a.shift(h) / m.a).fillna(1)
    d = (m.groupby(["league", "Opp"]).d.shift(h) / m.d).fillna(1)
    team, opp = f.tm.map(a).to_numpy(), f.tm.map(d).to_numpy()
    g = f.copy()
    for c, k, beta in (("n", "NPG_Rating_Pre", .7), ("x", "Assist_Rating_Pre", .8)):
        old = by[k].shift(h).reindex(f.index)
        g["p_" + c] = f["p_" + c] * old / f[k].clip(lower=1e-9) * opp ** beta
        g[k] = old
    g["n_prior"] = by.n_prior.shift(h).reindex(f.index)
    cols = [c for c in x.columns if not c.startswith("use_")]
    key = [f.league, f.Player]
    pos = pd.Series(np.arange(len(o)), index=o.index)
    src = pos.groupby([o.league, o.Player], sort=False).shift(h).reindex(f.index)
    ok = src.notna().to_numpy() & g.p_n.notna().to_numpy() & np.isfinite(g.p_n.to_numpy()) & np.isfinite(g.p_x.to_numpy())
    del key
    at = f.index.get_indexer(o.index)[src.fillna(0).astype(int).to_numpy()]
    x2, r2 = x.copy(), r.copy()
    x2[cols], r2[r.columns] = x[cols].to_numpy()[at], r.to_numpy()[at]
    for c, beta in (("n", .7), ("x", .8)):
        x2["use_t_" + c] = x["use_t_" + c].to_numpy() * team * opp
        x2["use_r_" + c] = x["use_r_" + c].to_numpy() * opp ** beta
    g[["p_n", "p_x", "n_prior"]] = g[["p_n", "p_x", "n_prior"]].fillna(0)
    return g, x2, r2, ok


def main():
    f, t, x = ex.load()
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, prem = (f.league + f.Player).to_numpy(), f.league.eq("premier_league").to_numpy()
    fit = al.mask(f, al.CHOOSE) & ~prem
    sets = {"LaLiga+Serie A": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"}), "PL 2023-26": al.mask(f, {"premier_league": (2023, 2026)})}
    data = {h: lagged(f, t, x, r, h) for h in (0, 3, 6, 10)}
    same = data[10][3]            # the same matches at every range
    res = {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y = f["y_" + c].to_numpy()
        for lab, names in (("no extras", []), ("extras", FINAL[c])):
            b = ex.ridge(final.matrix(f, t, x, r, c, names)[fit], y[fit])
            for s, m in sets.items():
                if names and s.startswith("PL"):
                    continue
                k = m & same
                for h, (g, x2, r2, _) in data.items():
                    q, p = np.maximum(final.matrix(g, t, x2, r2, c, names) @ b, 0), g["p_" + c].to_numpy()
                    v = [round(float(z), 3) for z in al.boot(((y - p) ** 2)[k], ((y - q) ** 2)[k], pl[k])]
                    aged = round(100 * (((y - q) ** 2)[k].sum() / ((y - f["p_" + c].to_numpy()) ** 2)[k].sum() - 1), 2)
                    res[f"{nm} {lab} {s} h={h}"] = {"rows": int(k.sum()), "change": v, "v today's fresh rating": aged}
                    print(nm, lab, s, "h", h, int(k.sum()), v, "v today's fresh rating", aged, flush=True)
    (OUT / "longer_range.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
