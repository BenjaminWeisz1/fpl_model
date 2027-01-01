"""Check whether centre-backs need a finishing shrinkage constant of their own.

Exploratory, run after the results of validate_position_finishing.py were read; scores centre-backs' matches only,
shrunk towards their own average. A smaller constant forecast worse and a larger one no clearly better, so every
position keeps 55. Prints its results; no production writes.

    python -X utf8 -m research.player_ratings.finishing_constant_centre_backs
"""
import numpy as np

from research.player_ratings import validate_position_finishing as v

CONSTANTS = [5, 10, 15, 20, 30, 40, 55, 80, 120, 200, 400, 1000]


def main():
    f = v.load()
    v.add_finishing(f)
    centre = (f.pos100 * (f.x0 + 100) - f.g0) / 100
    for c in CONSTANTS:
        f[f"c{c}"] = (f.g0 + c * centre) / (f.x0 + c)
    pl = f.league.eq("premier_league")
    scored = (~pl & f.Season.ge(2022)) | (pl & f.Season.ge(2020))
    for name, group in (("centre-backs", f.group.eq("CB")), ("everyone else", ~f.group.eq("CB"))):
        mask = scored & group
        codes = (f.league + f.Player)[mask].astype("category").cat.codes.to_numpy()
        k = codes.max() + 1
        draws = np.random.default_rng(1).multinomial(k, np.full(k, 1 / k), size=2000)
        career = f[mask].groupby(["league", "Player"]).x0.last()
        print(f"{name}: {mask.sum()} rows, {int(f.npg[mask].sum())} goals; career npxG median {career.median():.1f}, "
              f"90th percentile {career.quantile(.9):.1f}")
        for form in ("y_n", "live"):
            ll = np.column_stack([np.bincount(codes, v.losses(f, mask, form, f"c{c}")[0], k) for c in CONSTANTS])
            best = np.array(CONSTANTS)[(draws @ ll).argmax(axis=1)]
            print(f"  {'finishing alone' if form == 'y_n' else 'live forecast'}: best {CONSTANTS[ll.sum(0).argmax()]}, "
                  f"80% of resamples {np.percentile(best, 10):.0f}-{np.percentile(best, 90):.0f}")
            for c in (15, 30, 120, 400):
                r = v.compare(f, mask, form, f"c{c}", "c55")
                print(f"    {c:3d} v 55: LL {r['ll']*1e5:+.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]")


if __name__ == "__main__":
    main()
