"""One combined npxG / xAG forecast: team-linked, several memory lengths, shrunk to the position played before.

Protocol: data/validation/overnight_20261223/1b_combined/protocol.md.

    python -u -X utf8 -m research.team_alignment.combined features
    python -u -X utf8 -m research.team_alignment.combined choose
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from fpl_model.player_ratings.rating_core import venue_coefficient
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE
from research.team_alignment import alignment as al

OUT = al.ROOT / "1b_combined"
DECAYS = np.array([.90, .96, .985, .997])
K = np.array([5., 10., 15., 20.])
GROUPS = ["CB", "FB", "CM", "AW", "FW"]
GROUP_DECAY = .93
EXTRA = {"touch": "touches_box", "shots": "shots", "xgot": "xgot", "goals": "npg", "assists": "assists",
         "f3": "final_third_passes", "cross": "crosses", "corner": "corners", "bigc": "big_created"}


def past_level(match, v, w, rows=8000):
    """League mean of v per 90 over about the previous `rows` player-matches, never the match itself (its first: 1st 380
    team-matches' own mean, since nothing earlier exists)."""
    ok = ~np.isnan(v)
    cv, cw = np.r_[0, np.cumsum(np.where(ok, v, 0))], np.r_[0, np.cumsum(np.where(ok, w, 0))]
    first = np.r_[True, match[1:] != match[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(v)), 0))
    lo = np.maximum(start - rows, 0)
    num, den = cv[start] - cv[lo], cw[start] - cw[lo]
    head = np.flatnonzero(ok)[:rows]
    base = np.nansum(v[head]) / w[head].sum()
    return np.where(den > 300, num / np.maximum(den, 1e-9), base)


def features(league):
    """Pre-match features of one league's rows; every sum is updated only after its match."""
    f, t = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet")
    f = f[f.league == league].sort_values("order", kind="stable")
    tm = f.tm.to_numpy()
    w = f.weight.to_numpy()
    vc = f.Venue.map(lambda v: venue_coefficient(v, HOME_ADVANTAGE)).to_numpy()
    out = pd.DataFrame(index=f.index)
    fixes, teams, subs, streams = {}, {}, {}, []
    for c, beta, rating in (("n", .7, "NPG_Rating_Pre"), ("x", .8, "Assist_Rating_Pre")):
        fix = vc * f.Opp_Factor.to_numpy() ** beta
        r = f[rating].clip(lower=1e-9)
        s = (f["p_" + c] / (w * r)).to_numpy() / fix
        subs[c] = np.where(np.isfinite(s) & (s > .5), s, 1.)
        fixes[c], teams[c] = fix, (t["k_" + c].loc[tm] * t["T"].loc[tm]).to_numpy()
        out["use_t_" + c], out["use_r_" + c] = teams[c] * w * subs[c], fix * w * subs[c]
        streams += [(f"t_{c}", f["y_" + c].to_numpy() / subs[c], teams[c] * w), (f"r_{c}", f["y_" + c].to_numpy() / subs[c], fix * w)]
    for name, col in EXTRA.items():
        v = f[col].astype(float).to_numpy()
        if np.isnan(v).all():
            continue
        level = past_level(f.match_id.to_numpy(), v, w)       # counts drift by season: relative to the recent league mean
        e = np.where(np.isnan(v), 0., teams["n"] * w)
        streams.append(("e_" + name, np.nan_to_num(v) / np.where(level > 0, level, 1.), e))
    vals, exps = np.array([s[1] for s in streams]).T, np.array([s[2] for s in streams]).T
    ns, nd = len(streams), len(DECAYS)
    gi = f.group.map({g: i for i, g in enumerate(GROUPS)}).to_numpy()
    gnum, gden = np.full((5, ns), .1 * 30), np.full((5, ns), 30.)
    num, den, mix = {}, {}, {}
    X = np.zeros((len(f), ns, nd + 1), "float32")
    M = np.zeros((len(f), 5), "float32")
    pend, last = [], None
    mid = f.match_id.to_numpy()
    for i, p in enumerate(f.Player):
        if mid[i] != last:
            for g, a, b in pend:
                gnum[g], gden[g] = gnum[g] * .9999 + a, gden[g] * .9999 + b
            pend, last = [], mid[i]
        if p not in mix:
            mix[p] = np.zeros(5)
            mix[p][gi[i]] = 1e-3
            num[p], den[p] = np.zeros((ns, nd)), np.zeros((ns, nd))
        q = mix[p] / mix[p].sum()
        M[i] = q
        prior = q @ (gnum / gden)
        X[i, :, 0] = prior
        X[i, :, 1:] = (num[p] + K * prior[:, None]) / (den[p] + K)
        num[p] = num[p] * DECAYS + vals[i][:, None]
        den[p] = den[p] * DECAYS + exps[i][:, None]
        mix[p] = mix[p] * GROUP_DECAY
        mix[p][gi[i]] += w[i]
        pend.append((gi[i], vals[i], exps[i]))
    cols = {f"{s[0]}_{j}": X[:, i, j] for i, s in enumerate(streams) for j in range(nd + 1)}
    cols |= {"mix_" + g: M[:, i] for i, g in enumerate(GROUPS)}
    return pd.concat([out.astype("float32"), pd.DataFrame(cols, index=f.index)], axis=1)


def build():
    """Write features for every league."""
    with ProcessPoolExecutor(4) as pool:
        x = pd.concat(pool.map(features, ["premier_league", "bundesliga", "ligue_1", "laliga", "serie_a"])).sort_index()
    x.to_parquet(OUT / "features.parquet")
    print(x.shape, x.isna().mean()[lambda s: s > 0].round(2).to_dict())


def design(f, t, x, c, arm):
    """Return the regressors (match values) of an arm."""
    lev = t["lev_" + c].to_numpy()[f.tm.to_numpy()]
    prod = f["p_" + c].to_numpy() * lev
    tt = [x[f"t_{c}_{j}"].to_numpy() * x["use_t_" + c].to_numpy() for j in range(5)]
    rr = [x[f"r_{c}_{j}"].to_numpy() * x["use_r_" + c].to_numpy() for j in range(5)]
    cols = {"C1": rr, "C2": tt}.get(arm, tt + rr + [prod])
    names = {"X1": ["touch"], "X2": ["shots"], "X3": ["xgot"], "X4": ["goals"] if c == "n" else ["assists"],
             "X5": ["f3", "cross", "corner", "bigc"], "X6": ["touch", "shots", "xgot", "goals", "assists", "f3", "cross", "corner", "bigc"]}
    cols = list(cols)
    for e in names.get(arm, []):
        # an extra's average is a multiple of the league's; the player's own scale is learned by the weight
        cols += [x[f"e_{e}_{j}"].fillna(0).to_numpy() * x["use_t_" + c].to_numpy() for j in (0, 2, 3)]
    return np.column_stack(cols).astype(float)


def signed_fit(X, y, n_free):
    """Least squares with non-negative weights on all but the last n_free columns' own-prior terms."""
    if not n_free:
        return nnls(X.T @ X, X.T @ y)[0] if False else nnls(X, y, maxiter=2000)[0]
    G = X.T @ X
    return np.linalg.solve(G + 1e-3 * np.diag(np.diag(G)), X.T @ y)


def fit(X, y, arm):
    """Weights: non-negative for the core arms; lightly ridged and signed when extras (which need contrasts) enter."""
    if arm.startswith("X"):
        return signed_fit(X, y, 1)
    q, r = np.linalg.qr(X)
    return nnls(r, q.T @ y)[0]


def walk(f, X, y, m, arm):
    """Expanding-season forecasts on the choosing leagues."""
    q = np.full(len(f), np.nan)
    s = f.Season.to_numpy()
    for yr in sorted(set(s[m])):
        tr = m & (s < yr)
        te = m & (s == yr)
        if tr.sum() > 5000:
            q[te] = X[te] @ fit(X[tr], y[tr], arm)
    return q


def choose():
    """Score every arm on the choosing data."""
    f, t, x = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet"), pd.read_parquet(OUT / "features.parquet")
    assert (f.index == x.index).all()
    pl = (f.league + f.Player).to_numpy()
    allm = al.mask(f, al.CHOOSE)
    nopl = allm & ~f.league.eq("premier_league").to_numpy()
    for name, c in (("npxG", "n"), ("xAG", "x")):
        y = f["y_" + c].to_numpy()
        base = al.forecasts(f, t, c, "L", None)
        res = {}
        for arm, m in [(a, allm) for a in ("C1", "C2", "C3", "X1", "X2", "X4")] + [(a, nopl) for a in ("C3", "X1", "X2", "X3", "X4", "X5", "X6")]:
            key = (arm, "all" if m is allm else "BL+L1")
            X = design(f, t, x, c, arm)
            q = res[key] = walk(f, X, y, m, arm)
            k = ~np.isnan(q)
            e = (y - q) ** 2
            ref = (y - base) ** 2 if arm[0] == "C" else (y - res[("C3", key[1])]) ** 2
            print(name, *key, "v", "C0" if arm[0] == "C" else "C3", int(k.sum()), [float(v) for v in al.boot(ref[k], e[k], pl[k])],
                  {lg[:4]: round(100 * (e[k & f.league.eq(lg)].sum() / ref[k & f.league.eq(lg)].sum() - 1), 2) for lg in al.CHOOSE if (k & f.league.eq(lg)).any()},
                  al.alignment(f, t, c, np.maximum(q, 1e-9), k) if arm[0] == "C" else "")
        k = ~np.isnan(res[("C3", "all")])
        print("  C0", al.alignment(f, t, c, base, k), "weights C3", fit(design(f, t, x, c, "C3")[allm], y[allm], "C3").round(2))
        a, b = (y - res[("C1", "all")]) ** 2, (y - res[("C3", "all")]) ** 2
        print("  C3 v C1 (the team link)", [float(v) for v in al.boot(a[k], b[k], pl[k])])


if __name__ == "__main__":
    {"features": build, "choose": choose}[sys.argv[1]]()
