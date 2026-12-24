"""Give a new player's starting information more say while his history is short (1b_combined/protocol.md, addendum 3).

    python -u -X utf8 -m research.team_alignment.entrants
"""
import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import extras as ex
from research.team_alignment import position_changes as pc


def main():
    f, t, x = ex.load()
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, ch = (f.league + f.Player).to_numpy(), al.mask(f, al.CHOOSE)
    prem = f.league.eq("premier_league").to_numpy()
    sets = {"PL 2023-26": al.mask(f, {"premier_league": (2023, 2026)}), "LaLiga+Serie A": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"})}
    n = f.n_prior.to_numpy()
    keep = {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y, use = f["y_" + c].to_numpy(), x["use_t_" + c].to_numpy()
        X = np.column_stack([ex.columns(f, t, x, c, []), *[r[f"g_{c}_{j}"].to_numpy() * use for j in range(5)]])
        prod, s = al.forecasts(f, t, c, "L", None), 10 / (10 + n)
        prior = x[f"t_{c}_0"].to_numpy() * use
        E = np.column_stack([X, prod * s, prior * s, prod * s * prem, prior * s * prem])
        q0, q1 = (np.maximum(Z @ ex.ridge(Z[ch], y[ch]), 0) for Z in (X, E))
        keep["entrant_" + c] = q1
        for lab, m in sets.items():
            for g, z in (("all", m), ("under 20", m & (n < 20)), ("20-75", m & (n >= 20) & (n < 76)), ("76+", m & (n > 75))):
                e = lambda q: ((y - q) ** 2)[z]      # noqa: E731, B023
                print(nm, lab, g, "E v R", [float(v) for v in al.boot(e(q0), e(q1), pl[z])], "E v today", [float(v) for v in al.boot(e(f["p_" + c].to_numpy()), e(q1), pl[z])])
    pd.DataFrame(keep, index=f.index).to_parquet(pc.OUT.parent / "1b_combined" / "entrant_forecasts.parquet")


if __name__ == "__main__":
    main()
