"""The candidate as one rating per player, scaled to a fixture as production does (6_other/protocol.md, S).

    python -u -X utf8 -m research.team_alignment.single_rating
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import extras as ex
from research.team_alignment import final
from research.team_alignment import position_changes as pc
from research.team_alignment.teammates import FINAL


def main():
    f, t, x = ex.load()
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, prem = (f.league + f.Player).to_numpy(), f.league.eq("premier_league").to_numpy()
    fit = al.mask(f, al.CHOOSE) & ~prem
    sets = {"LaLiga+Serie A": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"}), "PL 2023-26": al.mask(f, {"premier_league": (2023, 2026)})}
    res = {}
    for nm, c, beta in (("npxG", "n", .7), ("xAG", "x", .8)):
        y, opp = f["y_" + c].to_numpy(), f.Opp_Factor.to_numpy()
        x2 = x.copy()
        x2["use_t_" + c] = x["use_t_" + c].to_numpy() * opp ** (beta - 1)
        for lab, names in (("no extras", []), ("extras", FINAL[c])):
            X = final.matrix(f, t, x, r, c, names)
            b = ex.ridge(X[fit], y[fit])
            full, one = np.maximum(X @ b, 0), np.maximum(final.matrix(f, t, x2, r, c, names) @ b, 0)
            for s, m in sets.items():
                if names and s.startswith("PL"):
                    continue
                e = {k: (y - q) ** 2 for k, q in (("today", f["p_" + c].to_numpy()), ("full", full), ("one", one))}
                o = {"one v full": [round(float(v), 3) for v in al.boot(e["full"][m], e["one"][m], pl[m])], "one v today": [round(float(v), 3) for v in al.boot(e["today"][m], e["one"][m], pl[m])],
                     "align full": al.alignment(f, t, c, full, m), "align one": al.alignment(f, t, c, one, m)}
                res[f"{nm} {lab} {s}"] = o
                print(nm, lab, s, o, flush=True)
    (al.ROOT / "6_other" / "single_rating.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
