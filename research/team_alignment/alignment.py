"""Score ways of tying players' npxG and xAG forecasts to the team forecast.

Protocol: data/validation/overnight_20261223/1_alignment/protocol.md. Reads frame.parquet (build_frame.py).

    python -u -X utf8 -m research.team_alignment.alignment choose    # grids on the choosing data
    python -u -X utf8 -m research.team_alignment.alignment confirm   # frozen finalists, one look
"""
import json
import sys

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings.rating_core import venue_coefficient
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE

ROOT = paths.VALIDATION / "overnight_20261223"
OUT = ROOT / "1_alignment"
CHOOSE = {"premier_league": (2018, 2022), "bundesliga": (2021, 2025), "ligue_1": (2021, 2025)}
CONFIRM = {"premier_league": (2023, 2026), "laliga": (2021, 2025), "serie_a": (2021, 2025)}
TARGETS = {"npxG": ("y_n", "p_n", "NPG_Rating_Pre", 0.7), "xAG": ("y_x", "p_x", "Assist_Rating_Pre", 0.8)}
WINDOW, DRIFT, START_P = 5, 0.0011239, 1 / 16


def mask(f, sets):
    """Rows of the given league -> (first, last) seasons."""
    m = np.zeros(len(f), bool)
    for lg, (a, b) in sets.items():
        m |= (f.league.eq(lg) & f.Season.between(a, b)).to_numpy()
    return m


def add_context(f):
    """Add each team-match's pre-match expected sums, trailing levels and each row's rating variance."""
    f = f.sort_values(["league", "order"], kind="stable").reset_index(drop=True)
    p = np.zeros(len(f))
    state = {}
    for i, (lg, pl, w) in enumerate(zip(f.league, f.Player, f.weight)):
        v = state.get((lg, pl), START_P - DRIFT) + DRIFT
        p[i] = v
        state[(lg, pl)] = v * (1 - v / (v + 1 / w))
    f["P"] = p
    f["tm"] = f.groupby(["league", "match_id", "Team"], sort=False).ngroup()
    g = f.groupby("tm", sort=True)
    t = g.agg(league=("league", "first"), Season=("Season", "first"), Team=("Team", "first"), Venue=("Venue", "first"),
              T=("T", "first"), attack=("attack", "first"), opp=("Opp_Factor", "first"), Y_n=("y_n", "sum"),
              Y_x=("y_x", "sum"), S_n=("p_n", "sum"), S_x=("p_x", "sum"), order=("order", "min")).reset_index()
    t = t.sort_values(["league", "order"], kind="stable")
    by = t.groupby("league")
    roll = lambda s: s.rolling(380, min_periods=60).sum().shift(2)        # noqa: E731 -- skips the match's two rows
    for c in ("n", "x"):
        t["k_" + c] = by["Y_" + c].transform(roll) / by["T"].transform(roll)
        t["lev_" + c] = by["Y_" + c].transform(roll) / by["S_" + c].transform(roll)
        for v in ("k_", "lev_"):
            t[v + c] = t.groupby("league")[v + c].transform(lambda s: s.bfill())
    t["att"] = t.attack / by["attack"].transform(lambda s: s.rolling(380, min_periods=20).mean()).to_numpy()
    # expected sums from the last matches' players
    exp = {}
    pl, m, tms = f.Player.to_numpy(), f.weight.to_numpy(), f.tm.to_numpy()
    rn, rx, P = f.NPG_Rating_Pre.clip(lower=0).to_numpy(), f.Assist_Rating_Pre.clip(lower=0).to_numpy(), f.P.to_numpy()
    idx = {k: v for k, v in f.groupby("tm").indices.items()}
    for _, q in t.groupby(["league", "Season", "Team"], sort=False):
        ids = q.tm.to_numpy()
        for j in range(WINDOW, len(ids)):
            rate, mins = {}, {}
            for tid in ids[j - WINDOW:j]:
                for i in idx[tid]:
                    rate[pl[i]] = (rn[i], rx[i], P[i])
                    mins[pl[i]] = mins.get(pl[i], 0.0) + m[i] / WINDOW
            a = np.array([(*rate[x], mins[x]) for x in rate])
            exp[ids[j]] = (a[:, 0] @ a[:, 3], a[:, 1] @ a[:, 3], (a[:, 0] * a[:, 2]) @ a[:, 3], (a[:, 1] * a[:, 2]) @ a[:, 3])
    e = pd.DataFrame.from_dict(exp, orient="index", columns=["E_n", "E_x", "V_n", "V_x"])
    t = t.merge(e, left_on="tm", right_index=True, how="left")
    vc = t.Venue.map(lambda v: venue_coefficient(v, HOME_ADVANTAGE))
    for c, b in (("n", 0.7), ("x", 0.8)):
        for v in ("E_", "V_"):
            t[v + c] *= vc * t.opp ** b
    assert (tms[f.groupby("tm").head(1).index] >= 0).all()
    return f, t.set_index("tm").sort_index()


def team_state(t, c, rate, keep):
    """Pre-match multiplier per team learned from its past actual over forecast sum; decays to 1 by `keep` a match."""
    out = np.ones(len(t))
    st = {}
    y, s = (t["Y_" + c]).to_numpy(), (t["S_" + c] * t["lev_" + c]).to_numpy()
    pos = {tm: i for i, tm in enumerate(t.index)}
    for tm, lg, team in t.sort_values(["league", "order"])[["league", "Team"]].itertuples():
        i = pos[tm]
        z = st.get((lg, team), 0.0) * keep
        out[i] = np.exp(z)
        st[(lg, team)] = z + rate * np.clip(y[i] / (s[i] * out[i]) - 1, -1, 2)
    return out


def share_forecast(f, t, c, k, decay=0.98):
    """Player's share of his team's match total while on the pitch, shrunk to his group's, times the team forecast."""
    y = f["y_" + c].to_numpy()
    tm = f.tm.to_numpy()
    tot = t["Y_" + c].to_numpy()[tm]
    exposure = f.weight.to_numpy() * tot
    pred = np.zeros(len(f))
    num, den, gs = {}, {}, {}
    sub = (f["p_" + c] / (f.weight * f[TARGETS["npxG" if c == "n" else "xAG"][2]].clip(lower=1e-9))).to_numpy()
    vc = f.Venue.map(lambda v: venue_coefficient(v, HOME_ADVANTAGE)).to_numpy()
    sub = sub / vc / f.Opp_Factor.to_numpy() ** (0.7 if c == "n" else 0.8)          # the substitute uplift only
    team = (t["k_" + c] * t["T"]).to_numpy()[tm]
    for i, (lg, p, g) in enumerate(zip(f.league, f.Player, f.group)):
        a, b = gs.get((lg, g), (0.1 * 50, 50.0))
        prior = a / b
        n, d = num.get((lg, p), 0.0), den.get((lg, p), 0.0)
        share = (n + k * prior) / (d + k)
        pred[i] = share * team[i] * f.weight.iat[i] * sub[i]
        num[(lg, p)], den[(lg, p)] = n * decay + y[i] / max(sub[i], 0.5), d * decay + exposure[i]
        gs[(lg, g)] = (a * 0.9998 + y[i], b * 0.9998 + exposure[i])
    return pred


def forecasts(f, t, c, arm, par):
    """Return the arm's forecast for every row."""
    tm = f.tm.to_numpy()
    p = f["p_" + c].to_numpy()
    lev = t["lev_" + c].to_numpy()[tm]
    if arm == "P":
        return p
    if arm == "L":
        return p * lev
    if arm == "A":
        return p * lev * (t.att ** par[0] * t.opp ** par[1]).to_numpy()[tm]
    if arm == "B":
        gap = t["k_" + c] * t["T"] / t["lev_" + c] - t["E_" + c]
        k = (gap / (t["V_" + c] + par[0])).fillna(0).to_numpy()[tm]
        return p * lev * np.clip(1 + f.P.to_numpy() * k, 0.3, 3)
    if arm == "C":
        return p * lev * team_state(t, c, *par)[tm]
    if arm == "D":
        key = (c, par[1])
        if key not in _SHARE:
            _SHARE[key] = share_forecast(f, t, c, par[1])
        return (1 - par[0]) * p * lev + par[0] * _SHARE[key]
    raise ValueError(arm)


_SHARE = {}


def boot(e0, e1, players, n=2000):
    """Percentage change in squared error with a player-cluster interval."""
    d = pd.DataFrame({"a": e0, "b": e1, "p": players}).groupby("p").sum().to_numpy()
    w = np.random.default_rng(42).multinomial(len(d), np.ones(len(d)) / len(d), size=n)
    s = w @ d
    return [round(100 * (d[:, 1].sum() / d[:, 0].sum() - 1), 3), *np.percentile(100 * (s[:, 1] / s[:, 0] - 1), [2.5, 97.5]).round(3)]


def alignment(f, t, c, q, m):
    """Top-minus-bottom fifth gap in actual over forecast sum (fifths of T within league-season), and the slope."""
    x = pd.DataFrame({"tm": f.tm[m], "q": q[m]}).groupby("tm").q.sum()
    d = t.loc[x.index].assign(S=x)
    d["f"] = d.groupby(["league", "Season"])["T"].transform(lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    r = d.groupby("f")[["Y_" + c, "S"]].sum()
    r = r["Y_" + c] / r.S
    ls = np.log(d.S)
    b, a = 1.0, 0.0
    for _ in range(30):                        # Poisson-type regression of Y on log S
        mu = np.exp(a + b * ls)
        X = np.c_[np.ones(len(d)), ls]
        step = np.linalg.solve(X.T @ (X * mu.to_numpy()[:, None]), X.T @ (d["Y_" + c] - mu).to_numpy())
        a, b = a + step[0], b + step[1]
    return {"gap": round(float(r.iloc[-1] - r.iloc[0]), 3), "fifths": r.round(3).tolist(), "slope": round(float(b), 3)}


GRIDS = {"A": [(a, b) for a in (0, .1, .2, .3, .4, .5) for b in (0, .1, .2, .3)],
         "B": [(x,) for x in (0.0, .01, .02, .05, .1, .2, .5)],
         "C": [(r, k) for r in (.01, .02, .04) for k in (.9, .97, .99)],
         "D": [(w, k) for w in (.1, .2, .3, .5, 1.0) for k in (10., 20., 40.)]}


def choose():
    """Pick each arm's parameters on the choosing data and print the table."""
    f, t = add_context(pd.read_parquet(ROOT / "frame.parquet"))
    f.to_parquet(OUT / "frame_ctx.parquet")
    t.to_parquet(OUT / "teams.parquet")
    m = mask(f, CHOOSE)
    best = {}
    for name, (yc, _, _, _) in TARGETS.items():
        c = yc[-1]
        y = f[yc].to_numpy()
        base = forecasts(f, t, c, "P", None)
        e0 = (y - base) ** 2
        print(f"\n== {name}: rows {m.sum()}  P {alignment(f, t, c, base, m)}")
        for arm in ("L", "A", "B", "C", "D"):
            res = []
            for par in GRIDS.get(arm, [None]):
                q = forecasts(f, t, c, arm, par)
                res.append((100 * (((y - q) ** 2)[m].sum() / e0[m].sum() - 1), par))
            res.sort(key=lambda r: r[0])
            q = forecasts(f, t, c, arm, res[0][1])
            best[f"{name}_{arm}"] = res[0][1]
            print(arm, res[0][1], "error", boot(e0[m], ((y - q) ** 2)[m], (f.league + f.Player)[m].to_numpy()),
                  alignment(f, t, c, q, m), "| grid", [(p, round(v, 3)) for v, p in res[1:4]], "worst", round(res[-1][0], 3))
            for lg in CHOOSE:
                k = m & f.league.eq(lg).to_numpy()
                print("     ", lg, round(100 * (((y - q) ** 2)[k].sum() / e0[k].sum() - 1), 3), alignment(f, t, c, q, k)["gap"],
                      "from", alignment(f, t, c, base, k)["gap"])
    (OUT / "chosen.json").write_text(json.dumps(best, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"choose": choose}[sys.argv[1]]()
