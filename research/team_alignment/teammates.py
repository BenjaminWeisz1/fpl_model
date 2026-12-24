"""Does rescaling to the team forecast given who plays add to the combined forecast? (protocol addendum 2)

    python -u -X utf8 -m research.team_alignment.teammates
"""
import numpy as np

from research.team_alignment import alignment as al
from research.team_alignment import extras as ex

FINAL = {"n": ["touch", "shots"], "x": ["cross", "corner", "kp", "f3"]}


def expected_sum(f, t, unit, c):
    """Per team-match: last-5-match players' latest unit forecast (per 90, per team term) x mean minutes, x team term."""
    out = np.full(int(f.tm.max()) + 1, np.nan)
    idx = f.groupby("tm").indices
    pl, w = f.Player.to_numpy(), f.weight.to_numpy()
    for _, q in t.sort_values(["league", "order"]).groupby(["league", "Season", "Team"], sort=False):
        ids = q.index.to_numpy()
        for j in range(5, len(ids)):
            rate, mins = {}, {}
            for tid in ids[j - 5:j]:
                for i in idx[tid]:
                    rate[pl[i]] = unit[i]
                    mins[pl[i]] = mins.get(pl[i], 0) + w[i] / 5
            out[ids[j]] = sum(rate[p] * mins[p] for p in rate)
    return out[f.tm.to_numpy()] * (t["k_" + c] * t["T"]).to_numpy()[f.tm.to_numpy()]


def main():
    f, t, x = ex.load()
    m = al.mask(f, al.CHOOSE) & ~f.league.eq("premier_league").to_numpy()
    pl, s = (f.league + f.Player).to_numpy(), f.Season.to_numpy()
    for name, c in (("npxG", "n"), ("xAG", "x")):
        y = f["y_" + c].to_numpy()
        q = np.maximum(ex.walk(f, ex.columns(f, t, x, c, FINAL[c]), y, m), 1e-6)
        k = ~np.isnan(q)
        kT = (t["k_" + c] * t["T"]).to_numpy()[f.tm.to_numpy()]
        Q1 = f.assign(q=q).groupby("tm").q.transform("sum").to_numpy()
        Q2 = expected_sum(f, t, np.nan_to_num(q / (f.weight.to_numpy() * kT)), c)
        print(name, "base", al.alignment(f, t, c, q, k))
        for lab, Q in (("N1 realized line-up", Q1), ("N2 expected line-up", Q2)):
            ratio = np.where(np.isfinite(Q) & (Q > .1), kT / Q, 1.)
            lev = np.nanmedian(ratio[k])
            best = np.full(len(f), np.nan)
            gs = []
            for yr in sorted(set(s[k])):
                past = k & (s < yr)
                g = min(np.arange(0, 1.01, .1), key=lambda g: ((y - q * (ratio / lev) ** g)[past] ** 2).sum()) if past.any() else 0.
                gs.append(round(float(g), 1))
                z = k & (s == yr)
                best[z] = (q * (ratio / lev) ** g)[z]
            print("  ", lab, "g by season", gs, [float(v) for v in al.boot(((y - q) ** 2)[k], ((y - best) ** 2)[k], pl[k])], al.alignment(f, t, c, best, k))


if __name__ == "__main__":
    main()
