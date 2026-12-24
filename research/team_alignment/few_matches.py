"""Ease from the loop's rating to the team-linked one over a player's first matches? Premier League 2018 on.

Exploratory (run after debutants were seen to be over-forecast): the ramp length is not tuned, only checked for harm.

    python -u -X utf8 -m research.team_alignment.few_matches
"""
import numpy as np

from research.team_alignment import alignment as al
from research.team_alignment import export_weights as ew


def main():
    f, X, w = ew.fitted()
    prem, n, pl = f.league.eq("premier_league").to_numpy(), f.n_prior.to_numpy(), f.Player.to_numpy()
    for c, first in (("n", 2018), ("x", 2018)):
        y, old, new = f["y_" + c].to_numpy(), f["p_" + c].to_numpy(), np.maximum(X[c] @ w[c], 0)
        arms = {"none": new, "0 matches": np.where(n == 0, old, new)} | {f"ramp {k}": old + np.minimum(n / k, 1) * (new - old) for k in (5, 10, 20)}
        for lab, m in (("first 10 matches", n < 10), ("first 20", n < 20), ("all", n >= 0)):
            k = prem & f.Season.ge(first).to_numpy() & m
            print(c, lab, int(k.sum()), "| v loop:", {a: [round(float(v), 2) for v in al.boot((y - old)[k] ** 2, (y - q)[k] ** 2, pl[k])] for a, q in arms.items()},
                  "| actual/forecast", {a: round(y[k].sum() / q[k].sum(), 3) for a, q in {"loop": old, **arms}.items()})


if __name__ == "__main__":
    main()
