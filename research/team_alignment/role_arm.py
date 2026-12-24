"""Rate a player against the positions he played and forecast from his current one (2_position_changes/protocol.md).

    python -u -X utf8 -m research.team_alignment.role_arm
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import position_changes as pc

LEAGUES = ["premier_league", "bundesliga", "ligue_1", "laliga", "serie_a"]
FAST = .70


def role_features(league):
    """Pre-match role columns: decayed average rate of the lines played, and the current line's rate."""
    f, t = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet")
    f = f[f.league == league].sort_values("order", kind="stable")
    tm, w = f.tm.to_numpy(), f.weight.to_numpy()
    team = np.array([(t["k_" + c].loc[tm] * t["T"].loc[tm]).to_numpy() for c in "nx"]).T
    y = f[["y_n", "y_x"]].to_numpy()
    gi = f.group.map({g: i for i, g in enumerate(cb.GROUPS)}).to_numpy()
    num, den = np.full((5, 2), 3.), np.full((5, 2), 30.)
    mix, slow, S, D = {}, {}, {}, {}
    out = np.zeros((len(f), 2, 6), "float32")
    pend, last = [], None
    for i, (p, m) in enumerate(zip(f.Player, f.match_id)):
        if m != last:
            for g, a, b in pend:
                num[g], den[g] = num[g] * .9999 + a, den[g] * .9999 + b
            pend, last = [], m
        rate = num / den                                           # 5 lines x 2 targets
        if p not in mix:
            mix[p], slow[p] = np.zeros(5), np.zeros(5)
            mix[p][gi[i]] = slow[p][gi[i]] = 1e-3
            S[p], D[p] = np.zeros((2, 4)), np.zeros((2, 4))
        q, qs = mix[p] / mix[p].sum(), slow[p] / slow[p].sum()
        prior = qs @ rate
        out[i, :, 0] = q @ rate
        out[i, :, 1:5] = (S[p] + cb.K * prior[:, None]) / (D[p] + cb.K)
        out[i, :, 5] = rate[gi[i]]
        e = team[i] * w[i]
        S[p] = S[p] * cb.DECAYS + (rate[gi[i]] * e)[:, None]
        D[p] = D[p] * cb.DECAYS + e[:, None]
        mix[p] = mix[p] * FAST
        slow[p] = slow[p] * cb.GROUP_DECAY
        mix[p][gi[i]] += w[i]
        slow[p][gi[i]] += w[i]
        pend.append((gi[i], y[i], e))
    return pd.DataFrame({f"g_{c}_{j}": out[:, k, j] for k, c in enumerate("nx") for j in range(6)}, index=f.index)


def moved_rows(f):
    """Index of starts 6-25 after a change, with whether the move was forward."""
    s = f[f.Starter & f.position.notna()].sort_values(["league", "Player", "order"])
    r = {}
    for _, g in s.groupby(["league", "Player"], sort=False):
        ch = pc.find(g)
        for j, (i, old, new) in enumerate(ch):
            stop = ch[j + 1][0] if j + 1 < len(ch) else len(g)
            for ix in g.index[i + pc.RUN:min(i + pc.RUN + pc.WIN, stop)]:
                r[ix] = pc.RANK[new] > pc.RANK[old]
    return pd.Series(r)


def main():
    f, t, x = ex.load()
    with ProcessPoolExecutor(4) as pool:
        r = pd.concat(pool.map(role_features, LEAGUES)).sort_index()
    r.to_parquet(pc.OUT / "role_features.parquet")
    pl = (f.league + f.Player).to_numpy()
    ch = al.mask(f, al.CHOOSE)
    sets = {"LaLiga+Serie A": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"}),
            "PL 2023-26": al.mask(f, {"premier_league": (2023, 2026)})}
    mv = moved_rows(f)
    moved, fwd = np.zeros(len(f), bool), np.zeros(len(f), bool)
    moved[mv.index], fwd[mv.index[mv]] = True, True
    res, keep = {}, {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y, p, use = f["y_" + c].to_numpy(), f["p_" + c].to_numpy(), x["use_t_" + c].to_numpy()
        X = ex.columns(f, t, x, c, [])
        core = np.maximum(X @ ex.ridge(X[ch], y[ch]), 0)
        arms = {}
        for lab, js in (("R", range(5)), ("R*", range(6))):
            Z = np.column_stack([X, *[r[f"g_{c}_{j}"].to_numpy() * use for j in js]])
            b = ex.ridge(Z[ch], y[ch])
            arms[lab] = np.maximum(Z @ b, 0)
            print(nm, lab, "role weights", b[X.shape[1]:].round(2))
        keep["role_" + c] = arms["R"]
        for sl, m in sets.items():
            for zl, z in (("all rows", m), ("moved", m & moved), ("moved forward", m & fwd), ("moved back", m & moved & ~fwd)):
                e = lambda q: ((y - q) ** 2)[z]      # noqa: E731, B023
                o = {"rows": int(z.sum()), "ratios": {k: round(float(y[z].sum() / q[z].sum()), 3) for k, q in (("today", p), ("core", core), ("R", arms["R"]), ("R*", arms["R*"]))},
                     "R v core": [float(v) for v in al.boot(e(core), e(arms["R"]), pl[z])], "R v today": [float(v) for v in al.boot(e(p), e(arms["R"]), pl[z])],
                     "R* v R": [float(v) for v in al.boot(e(arms["R"]), e(arms["R*"]), pl[z])]}
                res[f"{nm} {sl} {zl}"] = o
                print(nm, sl, zl, o)
    (pc.OUT / "role_arm.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pd.DataFrame(keep, index=f.index).to_parquet(pc.OUT / "role_forecasts.parquet")


if __name__ == "__main__":
    main()
