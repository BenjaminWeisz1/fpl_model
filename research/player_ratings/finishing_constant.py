"""Find which finishing shrinkage constant forecasts goals best on five leagues.

Exploratory, run after the results of validate_position_finishing.py were read, with centre-backs shrunk towards their
own average. With the live forecasts 55 pseudo-goals did best, and anything from 50 to 100 did about as well. Prints
its results; no production writes.

    python -X utf8 -m research.player_ratings.finishing_constant
"""
import numpy as np

from research.player_ratings import validate_position_finishing as v

CONSTANTS = [15, 20, 30, 40, 50, 55, 60, 70, 80, 100, 130, 170, 250, 400]


def main():
    f = v.load()
    v.add_finishing(f)
    centre = ((f.pos100 * (f.x0 + 100) - f.g0) / 100).where(f.group.eq("CB"), 1.0)
    pl = f.league.eq("premier_league")
    sets = {"four leagues": ~pl & f.Season.ge(2022), "Premier League": pl & f.Season.ge(2020)}
    for c in CONSTANTS:
        f[f"c{c}"] = (f.g0 + c * centre) / (f.x0 + c)
    f["pooled"] = True
    sets["all five"] = sets["four leagues"] | sets["Premier League"]
    for name, mask in sets.items():
        codes = (f.league + f.Player)[mask].astype("category").cat.codes.to_numpy()
        k = codes.max() + 1
        weights = np.random.default_rng(1).multinomial(k, np.full(k, 1 / k), size=2000)
        for form in ("y_n", "live"):
            per_player = np.column_stack([np.bincount(codes, v.losses(f, mask, form, f"c{c}")[0], k) for c in CONSTANTS])
            best = np.array(CONSTANTS)[(weights @ per_player).argmax(axis=1)]
            print(f"\n{name}, {'finishing alone' if form == 'y_n' else 'live forecast'}: best constant "
                  f"{CONSTANTS[per_player.sum(0).argmax()]}, 80% of resamples {np.percentile(best, 10):.0f}-{np.percentile(best, 90):.0f}")
            print("   LL v live formula, e-5 / MSE %:", "  ".join(
                f"{c}: {r['ll']*1e5:+.1f} / {r['mse']:+.3f}" for c in CONSTANTS for r in [v.compare(f, mask, form, f"c{c}")]))
            for c in (30, 55, 100):
                r = v.compare(f, mask, form, f"c{c}")
                print(f"   c {c:3d} v live formula: LL {r['ll']*1e5:+.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]"
                      f"  MSE {r['mse']:+.3f}% [{r['mse_ci'][0]:+.3f}, {r['mse_ci'][1]:+.3f}]")
            for a, b in ((55, 30), (55, 100)):
                r = v.compare(f, mask, form, f"c{a}", f"c{b}")
                print(f"   c {a} v c {b}: LL {r['ll']*1e5:+.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]")


if __name__ == "__main__":
    main()
