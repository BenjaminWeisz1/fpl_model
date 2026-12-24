"""Position-specific weights and team territory on top of the final candidate (1b_combined/protocol.md, addendum 4).

    python -u -X utf8 -m research.team_alignment.refinements
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import position_changes as pc
from research.team_alignment.final import matrix
from research.team_alignment.report_rest import decayed
from research.team_alignment.team_territory import league_past_mean
from research.team_alignment.teammates import FINAL


def territory(f):
    """Per row: log box-touch ratio of his team (made) and of the opponent (conceded), from earlier matches."""
    m = f.groupby("tm").agg(league=("league", "first"), Team=("Team", "first"), Opponent=("Opponent", "first"), order=("order", "min"), y=("y_n", "sum"), box=("touches_box", "sum")).reset_index()
    m = m.sort_values(["league", "order"]).reset_index(drop=True)
    m["b_r"], m["y_r"] = m.box / league_past_mean(m, "box"), m.y / league_past_mean(m, "y")
    for side, key in (("own", ["league", "Team"]), ("opp", ["league", "Opponent"])):
        a = decayed(m, key, ["b_r", "y_r"], .95)
        m[side] = np.log((a[:, 0] + 5) / (a[:, 1] + 5))
    m = m.set_index("tm")
    return f.tm.map(m.own).to_numpy(), f.tm.map(m.opp).to_numpy()


def ridge_to(X, y, b0, lam):
    """Least squares shrunk towards b0; lam in units of each column's own information."""
    G = X.T @ X
    P = lam * np.diag(np.diag(G) + 1e-9)
    return np.linalg.solve(G + P, X.T @ y + P @ b0)


def main():
    f, t, x = ex.load()
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, S, grp = (f.league + f.Player).to_numpy(), f.Season.to_numpy(), f.group.to_numpy()
    own, opp = territory(f)
    ch = al.mask(f, al.CHOOSE) & ~f.league.eq("premier_league").to_numpy()
    te = al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"})
    prior_line = np.array(cb.GROUPS)[x[["mix_" + g for g in cb.GROUPS]].to_numpy().argmax(1)]        # last known line, not today's
    del grp
    res = {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y = f["y_" + c].to_numpy()
        X = matrix(f, t, x, r, c, FINAL[c])

        def predict(arm, tr, to, X=X, y=y):
            b = ex.ridge(X[tr], y[tr])
            q = X[to] @ b
            if arm == "a":
                for g in cb.GROUPS:
                    k, z = tr & (prior_line == g), prior_line[to] == g
                    q[z] = X[to][z] @ ridge_to(X[k], y[k], b, .3)
            if arm == "b":
                q0 = X[tr] @ b
                Z = np.column_stack([q0, q0 * own[tr], q0 * opp[tr]])
                w = np.linalg.lstsq(Z, y[tr], rcond=None)[0]
                q = q * (w[0] + w[1] * own[to] + w[2] * opp[to])
            return np.maximum(q, 0)

        out = {a: np.full(len(f), np.nan) for a in ("base", "a", "b")}
        for yr in range(2022, 2026):
            for a in out:
                out[a][ch & (yr == S)] = predict(a, ch & (yr > S), ch & (yr == S))
        k = ~np.isnan(out["base"])
        for a in ("a", "b"):
            v = [float(z) for z in al.boot(((y - out["base"]) ** 2)[k], ((y - out[a]) ** 2)[k], pl[k])]
            res[f"{nm} {a} choosing"] = v
            print(nm, a, "choosing", v)
            if v[2] < 0:
                v = [float(z) for z in al.boot(((y[te] - predict("base", ch, te)) ** 2), ((y[te] - predict(a, ch, te)) ** 2), pl[te])]
                res[f"{nm} {a} LaLiga+Serie A"] = v
                print(nm, a, "LaLiga+Serie A", v)
    (cb.OUT / "refinements.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
