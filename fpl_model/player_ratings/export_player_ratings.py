"""The weekly ratings table, player_ratings.csv: one row per current player.

Joins player_goal_assist_ratings.csv (NPG, Assists per 90) with the defcon model's defcon_average_probabilities.csv
and writes data/current/state/player_ratings.csv (Player, Pos, Team, Price, NPG, Assists, Defcon). Part-1 stage,
after the defcon predictions. Defcon is the chance of reaching the defcon threshold in 90 minutes against an average
opponent, home and away averaged, with defenders' points factor applied (§159); keepers have none. Player is the
Web_Name, Team the short code and Price the current FPL price. Players who have left the league are left out.
Join on (Web_Name, Team), never Web_Name alone: Web_Names are not unique.

    python -m fpl_model.player_ratings.export_player_ratings
"""
import sys
import time

import pandas as pd

from fpl_model import paths
from fpl_model.defcon_scaling import points_prob_at_90  # noqa: E402
from fpl_model.player_availability import with_availability  # noqa: E402

RATINGS_FILE = paths.current_file("player_goal_assist_ratings.csv", root=paths.CURRENT)
DEFCON_FILE = paths.current_file("defcon_average_probabilities.csv", root=paths.CURRENT)
PLAYERS_CURRENT_FILE = paths.current_file("players_current.csv", root=paths.CURRENT)
MINUTES_FILE = paths.current_file("minutes.csv", root=paths.CURRENT)
OUT_FILE = paths.current_file("player_ratings.csv", root=paths.CURRENT)


def _require(path, producer):
    """Return path, or stop with the stage that produces it."""
    if not path.exists():
        sys.exit(f"ERROR: {path.name} not found in {path.parent} -- "
                 f"run {producer} first.")
    return path


def _mtime(path):
    """Return a file's modification time as text."""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))


def main():
    """Build and write player_ratings.csv."""
    ratings = pd.read_csv(
        _require(RATINGS_FILE, "fpl_model/player_ratings/build_player_ratings.py"),
        encoding="utf-8-sig")
    defcon = pd.read_csv(_require(DEFCON_FILE, "fpl_model/defcon/predict.py"))
    players = pd.read_csv(PLAYERS_CURRENT_FILE, encoding="utf-8-sig")

    print(f"Inputs: player_goal_assist_ratings.csv (updated {_mtime(RATINGS_FILE)}), "
          f"defcon_average_probabilities.csv (updated {_mtime(DEFCON_FILE)})")

    # players_current.csv bridges the ratings' Web_Name to defcon's full name and gives the team code, keyed on
    # (Web_Name, Team) because two players can share a Web_Name. A pair missing from players_current.csv (ratings
    # older than a squad update) falls back to the Web_Name alone when it is unique. Price comes from here too: the
    # ratings file's copy is as old as its last run.
    bridge = players[["Web_Name", "Team", "Player", "Team_Short", "Price"]]
    pair_key = {(r.Web_Name, r.Team): (r.Player, r.Team_Short, r.Price)
                for r in bridge.itertuples()}
    name_counts = players["Web_Name"].value_counts()
    name_key = {r.Web_Name: (r.Player, r.Team_Short, r.Price)
                for r in bridge.itertuples() if name_counts[r.Web_Name] == 1}
    defcon_map = dict(zip(defcon["Player"], defcon["Defcon"]))

    def _resolve(web_name, team):
        hit = pair_key.get((web_name, team)) or name_key.get(web_name)
        return hit if hit else (None, None, None)

    out = ratings.rename(columns={"NPG/90": "NPG", "Assists/90": "Assists"}).copy()
    resolved = [_resolve(w, t) for w, t in zip(out["Player"], out["Team"])]
    out["_full_name"] = [r[0] for r in resolved]
    out["Defcon"] = points_prob_at_90(out["_full_name"].map(defcon_map), out["Pos"]).round(4)
    out["Team"] = [r[1] for r in resolved]
    # Unresolved players keep their stale ratings-file price rather than blank.
    out["Price"] = [r[2] if r[2] is not None else p
                    for r, p in zip(resolved, out["Price"])]

    # An outfield player without a defcon value means the defcon output doesn't cover players_current.csv; keepers
    # are out of the defcon model's scope.
    bad = out[out["Defcon"].isna() & (out["Pos"] != "G")]
    if len(bad) > 0:
        print(f"WARNING: {len(bad)} non-GK players have no defcon value "
              f"(missing from defcon_average_probabilities.csv):")
        print(bad[["Player", "Pos", "Team"]].head(10).to_string(index=False))
    if out["Team"].isna().any():
        print(f"WARNING: {int(out['Team'].isna().sum())} players could not be "
              f"mapped to a team code")

    # This is a list of options, so players who have left the league come off it; they stay in players_current.csv
    # and in everything that reads their history (§168).
    frame = with_availability(players, pd.read_csv(MINUTES_FILE, encoding="utf-8-sig"))
    departed = set(zip(frame.loc[frame["Departed"], "Web_Name"], frame.loc[frame["Departed"], "Team_Short"]))
    gone = [pair in departed for pair in zip(out["Player"], out["Team"])]
    print(f"Dropped {sum(gone)} departed players (status u, no expected minutes)")
    out = out[[not g for g in gone]]

    n_gk = int((out["Pos"] == "G").sum())
    out = out[["Player", "Pos", "Team", "Price", "NPG", "Assists", "Defcon"]]
    out = out.sort_values("NPG", ascending=False).reset_index(drop=True)
    out.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\nWrote {len(out)} players to {OUT_FILE} "
          f"({n_gk} goalkeepers with blank Defcon -- out of scope for the defcon model)")
    print("Mean Defcon by position:")
    print(out.groupby("Pos")["Defcon"].agg(["count", "mean"]).round(4).to_string())
    print("\nTop 10 by NPG:")
    print(out.head(10).to_string(index=False))
    print("\nTop 5 defenders by Defcon:")
    print(out[out["Pos"] == "D"].nlargest(5, "Defcon").to_string(index=False))


if __name__ == "__main__":
    main()
