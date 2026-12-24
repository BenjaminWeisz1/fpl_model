"""Is the share model's gain the team link, or only a second estimator? (protocol addendum 1)

    python -u -X utf8 -m research.team_alignment.share_controls
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpl_model.player_ratings.rating_core import venue_coefficient
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE
from research.team_alignment import alignment as al

K_GRID, DECAYS = (5., 10., 20., 40., 80.), (.96, .98, .99)


def estimator(f, t, c, k, decay, mode):
    """Ratio-of-sums forecast. mode: 'share' (exposure = team total, x team forecast); 'rate' (exposure = expected
    match multiplier, no team input); 'rate_team' (as rate, exposure also scaled by the team forecast)."""
    beta = 0.7 if c == "n" else 0.8
    y, w, tm = f["y_" + c].to_numpy(), f.weight.to_numpy(), f.tm.to_numpy()
    rating = f[al.TARGETS["npxG" if c == "n" else "xAG"][2]].clip(lower=1e-9)
    vc = f.Venue.map(lambda v: venue_coefficient(v, HOME_ADVANTAGE)).to_numpy()
    fix = vc * f.Opp_Factor.to_numpy() ** beta
    sub = (f["p_" + c] / (f.weight * rating)).to_numpy() / fix
    sub = np.where(np.isfinite(sub) & (sub > 0.5), sub, 1.0)
    team = (t["k_" + c] * t["T"]).to_numpy()[tm]
    learn = {"share": t["Y_" + c].to_numpy()[tm], "rate": fix, "rate_team": team}[mode]
    use = {"share": team, "rate": fix, "rate_team": team}[mode]
    ex, val = (w * learn).tolist(), (y / sub).tolist()
    out, num, den, gs = np.zeros(len(f)), {}, {}, {}
    start = 0.1 if mode == "rate" else 0.07
    pend, last = [], None
    for i, (lg, p, g, m) in enumerate(zip(f.league, f.Player, f.group, tm.tolist())):
        if m != last:                                   # group means learn only after the whole team-match
            for key, v, e in pend:
                a, b = gs.get(key, (start * 50, 50.0))
                gs[key] = (a * .9998 + v, b * .9998 + e)
            pend, last = [], m
        a, b = gs.get((lg, g), (start * 50, 50.0))
        n, d = num.get((lg, p), 0.0), den.get((lg, p), 0.0)
        out[i] = (n + k * a / b) / (d + k)
        num[(lg, p)], den[(lg, p)] = n * decay + val[i], d * decay + ex[i]
        pend.append(((lg, g), val[i], ex[i]))
    return out * use * w * sub


def job(a):
    c, k, d, mode = a
    f, t = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet")
    return a, estimator(f, t, c, k, d, mode).astype("float32")


def main():
    f, t = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet")
    m = al.mask(f, al.CHOOSE)
    pl = (f.league + f.Player).to_numpy()
    # leak check: alter outcomes from a cut on; forecasts up to and including that match must not move
    lg = f.league.eq("ligue_1").to_numpy()
    s = f[lg].reset_index(drop=True)
    cut = s.match_id.iat[40000]
    first = s.index[s.match_id == cut][0]
    s2, t2 = s.copy(), t.copy()
    s2.loc[first:, "y_n"] = 5.0
    later = s2.tm[first:].unique()
    t2.loc[later, "Y_n"] = 50.0
    a, b = estimator(s, t, "n", 20, .98, "share"), estimator(s2, t2, "n", 20, .98, "share")
    n_same = (s.match_id == cut).sum()
    print("leak check, forecasts to the end of the first team of the altered match unchanged:",
          np.allclose(a[:first + n_same // 2 - 3], b[:first + n_same // 2 - 3]))
    jobs = [(c, k, d, mode) for c in "nx" for k in K_GRID for d in DECAYS for mode in ("share", "rate", "rate_team")]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(job, jobs))
    for name, c in (("npxG", "n"), ("xAG", "x")):
        y, base = f["y_" + c].to_numpy(), al.forecasts(f, t, c, "L", None)
        e0 = ((y - base) ** 2)
        best = {}
        for mode in ("rate", "rate_team", "share"):
            r = []
            for k in K_GRID:
                for d in DECAYS:
                    for w in (.3, .5, .7, 1.0):
                        q = (1 - w) * base + w * res[(c, k, d, mode)]
                        r.append((100 * (((y - q) ** 2)[m].sum() / e0[m].sum() - 1), k, d, w))
            r.sort()
            _, k, d, w = r[0]
            q = (1 - w) * base + w * res[(c, k, d, mode)]
            best[mode] = q
            solo = min(x for x in r if x[3] == 1.0)
            print(name, mode, "best k,decay,w", r[0][1:], "v L", al.boot(e0[m], ((y - q) ** 2)[m], pl[m]), al.alignment(f, t, c, q, m),
                  "| alone", tuple(np.round(solo, 3)))
        for a, b in (("rate", "share"), ("rate", "rate_team")):
            print("   ", name, b, "v", a, al.boot(((y - best[a]) ** 2)[m], ((y - best[b]) ** 2)[m], pl[m]))
            for l2 in al.CHOOSE:
                z = m & f.league.eq(l2).to_numpy()
                print("        ", l2, al.boot(((y - best[a]) ** 2)[z], ((y - best[b]) ** 2)[z], pl[z]))


if __name__ == "__main__":
    main()
