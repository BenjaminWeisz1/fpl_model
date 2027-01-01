"""Compare raising the finishing shrinkage constant with moving only centre-backs' average.

Exploratory, run after the results of validate_position_finishing.py were read. Raising the constant alone gained
nothing clear; shrinking centre-backs towards their own average did, and other positions' averages added nothing clear
to that. Prints its results; no production writes.

    python -X utf8 -m research.player_ratings.compare_finishing_options
"""
import numpy as np
import pandas as pd

from research.player_ratings import validate_position_finishing as v


def main():
    f = v.load()
    v.add_finishing(f)
    centre = (f.pos100 * (f.x0 + 100) - f.g0) / 100
    f["cb100"] = (f.g0 + 100 * centre.where(f.group.eq("CB"), 1.0)) / (f.x0 + 100)
    f["one60"], f["one200"] = ((f.g0 + c) / (f.x0 + c) for c in (60, 200))
    pl = f.league.eq("premier_league")
    sets = {"four leagues": ~pl & f.Season.ge(2022), "Premier League": pl & f.Season.ge(2020)}
    for name, mask in sets.items():
        for form in ("y_n", "live"):
            print(f"\n{name}, {'finishing alone' if form == 'y_n' else 'live forecast'}, v the live formula")
            for arm in ("one60", "one100", "one200", "cb100", "pos100"):
                r = v.compare(f, mask, form, arm)
                print(f"  {arm:7s} LL {r['ll']*1e5:+6.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]  "
                      f"MSE {r['mse']:+.3f}% [{r['mse_ci'][0]:+.3f}, {r['mse_ci'][1]:+.3f}]")
            for arm, base in (("cb100", "one100"), ("pos100", "cb100")):
                r = v.compare(f, mask, form, arm, base)
                print(f"  {arm} v {base}: LL {r['ll']*1e5:+.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]")
            print(v.calibration(f, mask, form, ["one30", "one100", "cb100", "pos100"]).round(3).to_string())
    print("\ngoals per npxG relative to the league-season's level, by position")
    level = f.groupby(["league", "Season"])[["npg", "y_n"]].transform("sum")
    f["scaled"] = f.y_n * level.npg / level.y_n
    rng = np.random.default_rng(1)
    for g in v.GROUPS:
        d = f[f.group.eq(g)]
        out = {}
        for lg, part in [("ALL", d), *d.groupby("league")]:
            by = part.groupby(["league", "Player"])[["npg", "scaled"]].sum().to_numpy()
            s = rng.multinomial(len(by), np.full(len(by), 1 / len(by)), size=2000) @ by
            out[lg] = f"{by[:, 0].sum() / by[:, 1].sum():.3f} [{np.percentile(s[:, 0] / s[:, 1], 2.5):.2f}, {np.percentile(s[:, 0] / s[:, 1], 97.5):.2f}]"
        t = d.groupby(["league", "Season"])[["npg", "scaled"]].sum()
        ratio = t.npg / t.scaled
        print(g, out, f"below 1 in {int((ratio < 1).sum())} of {len(ratio)} league-seasons")
    aw = f[f.group.eq("AW") & pl]
    t = aw.groupby(np.where(aw.Season >= 2025, "2025-26", "2017-24"))[["npg", "y_n", "scaled"]].sum()
    print("PL attacking midfielders and wingers:\n", pd.DataFrame({"raw": t.npg / t.y_n, "relative": t.npg / t.scaled}).round(3))


if __name__ == "__main__":
    main()
