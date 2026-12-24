"""Write production's frozen weights and check its code against the research forecasts, row by row.

    python -u -X utf8 -m research.team_alignment.export_weights write
    python -u -X utf8 -m research.team_alignment.export_weights check
"""
import json
import sys

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings import build_player_ratings as bpr
from fpl_model.player_ratings import team_linked_ratings as tl
from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import final
from research.team_alignment import position_changes as pc
from research.team_alignment.deploy_check import DEPLOY


def fitted():
    f, t, x = ex.load()
    x = pd.read_parquet(cb.OUT / "features_final.parquet")
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    fit = al.mask(f, al.CHOOSE) & ~f.league.eq("premier_league").to_numpy()
    X = {c: final.matrix(f, t, x, r, c, DEPLOY[c]) for c in "nx"}
    return f, X, {c: ex.ridge(X[c][fit], f["y_" + c].to_numpy()[fit]) for c in "nx"}


def write():
    _, _, b = fitted()
    d = {"fit": "ridge (1e-3) on match npxG / xAG, Bundesliga and Ligue 1, 2021/22-2025/26, FotMob; frozen 2026-12-24",
         "weights": {c: dict(zip(tl.column_names(c), map(float, b[c]), strict=True)) for c in "nx"}}
    tl.WEIGHTS_FILE.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    print("wrote", tl.WEIGHTS_FILE)


def check():
    f, X, b = fitted()
    read = lambda n: pd.read_csv(paths.current_file(n), encoding="utf-8-sig", low_memory=False)      # noqa: E731
    log = pd.read_csv(al.ROOT / "pl_prematch.csv", encoding="utf-8-sig", low_memory=False)
    d = tl.build_match_rows(log, read("player_match_stats.csv"), read("player_match_positions.csv"), read("team_ratings_history.csv"), read("fotmob_player_stats.csv"), bpr._MATCH_GROUP)
    levels, _ = tl.league_levels(d)
    _, seen, use = tl.learn(d, levels, {"n": bpr.OPP_BETA_NPG, "x": bpr.OPP_BETA_AST}, keep=True)
    w, n = tl.load_weights(), d.groupby("Player").cumcount().to_numpy()
    prem = f.league.eq("premier_league").to_numpy()
    assert (f.Player[prem].to_numpy() == d.Player.to_numpy()).all()
    for i, c in enumerate("nx"):
        lev = levels["lev_" + c].loc[d.team_match].to_numpy()
        wt, sub = d.weight.to_numpy(), use["sub"][:, i]
        loop = d["p_" + c].to_numpy() * lev / (wt * sub)
        mine = np.array([tl.combine(w[c], c, *seen[j], use["team"][j, i], use["fix"][j, i], loop[j], n[j]) for j in range(len(d))]) * wt * sub
        theirs = np.maximum(X[c][prem] @ b[c], 0)
        gap = np.abs(mine - theirs)
        print(c, "rows", len(d), "largest difference from research", gap.max(), "mean", gap.mean())
        live = tl.ease_in(d["p_" + c].to_numpy(), mine, n)
        y, today, S, pl = d["y_" + c].to_numpy(), d["p_" + c].to_numpy(), d.Season.to_numpy(), d.Player.to_numpy()
        for a in (2018, 2023, 2025, 2026):
            m = a <= S
            print("   live version v loop, PL", a, "on:", [round(float(v), 3) for v in al.boot(((y - today) ** 2)[m], ((y - live) ** 2)[m], pl[m])])


if __name__ == "__main__":
    {"write": write, "check": check}[sys.argv[1]]()
