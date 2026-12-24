"""Score the live ratings against the previous model (the loop alone) on this season's gameweeks.

Both are replayed before each match from earlier matches only; the live model's weights are frozen, so gameweeks from
GW17 of 2026 on are a fair test. Run after part 1, once a gameweek is final.

    python -u -X utf8 -m research.team_alignment.compare_versions [--since 17]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings import build_player_ratings as bpr
from fpl_model.player_ratings import team_linked_ratings as tl
from research.team_alignment.alignment import boot


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--since", type=int, default=17, help="first gameweek of the total (default 17, the first live one)")
    since = a.parse_args().since
    log = Path(tempfile.mkdtemp(prefix="fpl_versions_")) / "log.csv"
    subprocess.run([sys.executable, "-u", "-X", "utf8", "-m", "fpl_model.player_ratings.build_player_ratings"], cwd=paths.ROOT,
                   env=dict(os.environ, GOAL_MODEL_PREMATCH_LOG=str(log)), check=True, stdout=subprocess.DEVNULL)
    read = lambda n: pd.read_csv(paths.current_file(n), encoding="utf-8-sig", low_memory=False)      # noqa: E731
    stats = read("player_match_stats.csv")
    d = tl.build_match_rows(pd.read_csv(log, encoding="utf-8-sig", low_memory=False), stats, read("player_match_positions.csv"),
                            read("team_ratings_history.csv"), read("fotmob_player_stats.csv"), bpr._MATCH_GROUP)
    live = tl.pre_match_forecasts(d, {"n": bpr.OPP_BETA_NPG, "x": bpr.OPP_BETA_AST})
    d["live_n"], d["live_x"] = live.n, live.x
    d = d[d.Season.eq(d.Season.max())]
    r = read("fixtures.csv")
    r = pd.concat([r, read("match_results.csv")])
    r = r[r.Season.eq(d.Season.iloc[0]) & r.Round.notna()].drop_duplicates(["Home", "Away"], keep="last")
    rounds = {(h, w): int(g) for h, w, g in zip(r.Home, r.Away, r.Round, strict=True)}
    home, away = np.where(d.Venue.eq("Home"), d.Team, d.Opponent), np.where(d.Venue.eq("Home"), d.Opponent, d.Team)
    d["gw"] = [rounds.get(k) for k in zip(home, away, strict=True)]
    print("without a gameweek:", int(d.gw.isna().sum()), "rows")
    for name, c in (("npxG", "n"), ("xAG", "x")):
        old, new = (d["y_" + c] - d["p_" + c]) ** 2, (d["y_" + c] - d["live_" + c]) ** 2
        t = pd.DataFrame({"players": d.groupby("gw").size(), "actual": d.groupby("gw")["y_" + c].sum(), "previous": d.groupby("gw")["p_" + c].sum(),
                          "live": d.groupby("gw")["live_" + c].sum(), "error change %": 100 * (new.groupby(d.gw).sum() / old.groupby(d.gw).sum() - 1)})
        print(f"\n{name}: total forecast and squared error, live against previous (below 0 = live is better)\n{t.round(2).to_string()}")
        for lab, m in (("season", d.gw.notna()), (f"GW{since} on", d.gw.ge(since))):
            if m.any():
                print(f"  {lab}: {[round(float(v), 2) for v in boot(old[m].to_numpy(), new[m].to_numpy(), d.Player[m].to_numpy())]} (95% interval)")


if __name__ == "__main__":
    main()
