"""Fill blank Team_Attack_Rating cells in transfers.csv: a manual helper, not a pipeline stage.

Run it after adding arrivals to data/current/manual/transfers.csv. A player's team comes from players_current.csv.
Rows for the current season take that season's preseason rating (team_ratings_preseason_<season>.csv). Rows for any
other season are listed for filling by hand: the current ratings no longer describe an earlier season's team. Cells
already filled are never changed, so it is safe to rerun. Only the filled cells change: the file is edited as text,
never round-tripped through typed columns.

    python -m fpl_model.player_ratings.fill_transfer_team_ratings
"""

import pandas as pd

from fpl_model import paths
from fpl_model.atomic_write import to_csv_atomic
from fpl_model.league_rates import current_season


def main():
    """Fill the blank cells and rewrite transfers.csv, listing the rows it could not fill."""
    season_now = current_season()
    transfers_file = paths.current_file("transfers.csv", root=paths.CURRENT)
    preseason_file = paths.current_file(f"team_ratings_preseason_{season_now}.csv", root=paths.CURRENT)
    transfers = pd.read_csv(transfers_file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    players_current = pd.read_csv(paths.current_file("players_current.csv", root=paths.CURRENT), encoding="utf-8-sig")
    preseason = pd.read_csv(preseason_file, encoding="utf-8-sig")

    team_of = dict(zip(players_current["Player"], players_current["Team"]))
    preseason_attack = dict(zip(preseason["Team"], preseason["Attack_Rating"]))

    to_fill = transfers["Team_Attack_Rating"].str.strip() == ""
    print(f"{int(to_fill.sum())} rows need Team_Attack_Rating filled in")

    filled, missing = 0, []
    for idx in transfers[to_fill].index:
        player, season = transfers.at[idx, "Player"], transfers.at[idx, "Season"]
        team = team_of.get(player)
        if team is None:
            missing.append((player, None, season, "player not found in players_current.csv"))
        elif season != str(season_now):
            missing.append((player, team, season, f"not the current season ({season_now}): fill by hand"))
        elif team not in preseason_attack:
            missing.append((player, team, season, f"team not in {preseason_file.name}"))
        else:
            transfers.at[idx, "Team_Attack_Rating"] = repr(float(preseason_attack[team]))
            filled += 1

    print(f"Filled {filled} rows from {preseason_file.name}")
    if missing:
        print(f"\n{len(missing)} rows could NOT be filled -- check player/team-name spelling:")
        for player, team, season, reason in missing:
            print(f"  {player} ({team}, season {season}): {reason}")

    if filled:
        to_csv_atomic(transfers, transfers_file, index=False, encoding="utf-8-sig")
        print(f"\nUpdated {transfers_file} in place.")


if __name__ == "__main__":
    main()
