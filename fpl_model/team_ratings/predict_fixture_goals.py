"""
Predicts non-penalty goals for each team in upcoming fixtures, using the
same formula the exponential-smoothing script uses for past matches, applied
forward with current team ratings. This is a building block other facets
(penalty goals, clean sheets) both consume -- not a standalone deliverable.

One row per row of fixture_slate.csv (build_fixture_slate.py): a possible double's extra match is forecast like any
other, and its Likelihood is carried along, to be applied when points are summed per gameweek (§318).

Run locally:
    python -m fpl_model.team_ratings.predict_fixture_goals
"""

import pandas as pd

from fpl_model import paths
from fpl_model.forecast_horizon import HORIZON as NEXT_N_ROUNDS  # set in one place
from fpl_model.league_rates import current_season, mean_npg
from fpl_model.team_ratings.get_next_round import get_next_round
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE

_DATA = paths.CURRENT


SLATE_FILE = paths.current_file("fixture_slate.csv", root=paths.CURRENT)
TEAM_RATINGS_FILE = paths.current_file("team_ratings_current.csv", root=paths.CURRENT)  # latest current ratings
OUT_FILE = paths.current_file("fixture_goal_predictions.csv", root=paths.CURRENT)

CURRENT_SEASON = current_season()
LEAGUE_MEAN_NPG = mean_npg()


def main():
    fixtures = pd.read_csv(SLATE_FILE, encoding="utf-8-sig")
    ratings = pd.read_csv(TEAM_RATINGS_FILE)
    rating_lookup = ratings.set_index("Team")[["Attack_Rating", "Defense_Rating"]].to_dict("index")

    next_round = get_next_round(_DATA, CURRENT_SEASON)
    target_rounds = list(range(next_round, next_round + NEXT_N_ROUNDS))
    if set(fixtures["Round"]) - set(target_rounds):
        raise SystemExit(f"fixture_slate.csv covers rounds {sorted(fixtures['Round'].unique())}, not the window "
                         f"{target_rounds}: run build_fixture_slate first")
    print(f"Forecast window starts at GW{next_round} (first gameweek whose deadline hasn't passed, §290)")
    print(f"Filtered to rounds {target_rounds}: {len(fixtures)} fixtures")

    rows = []
    missing_teams = set()
    for _, row in fixtures.iterrows():
        home, away = row["Home"], row["Away"]
        if home not in rating_lookup:
            missing_teams.add(home)
            continue
        if away not in rating_lookup:
            missing_teams.add(away)
            continue
        h_atk = rating_lookup[home]["Attack_Rating"]
        h_def = rating_lookup[home]["Defense_Rating"]
        a_atk = rating_lookup[away]["Attack_Rating"]
        a_def = rating_lookup[away]["Defense_Rating"]

        pred_home_goals = h_atk * (a_def / LEAGUE_MEAN_NPG) * HOME_ADVANTAGE
        pred_away_goals = a_atk * (h_def / LEAGUE_MEAN_NPG) * (2 - HOME_ADVANTAGE)

        rows.append({
            "MatchID": row["MatchID"], "Round": row["Round"],
            "Home": home, "Away": away,
            "Home_Pred_NPG": pred_home_goals, "Away_Pred_NPG": pred_away_goals,
            "Likelihood": row["Likelihood"],
        })

    if missing_teams:
        print(f"WARNING: {len(missing_teams)} teams not found in {TEAM_RATINGS_FILE}, "
              f"their fixtures were skipped: {sorted(missing_teams)}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out)} fixture predictions to {OUT_FILE}")
    print(out.head())


if __name__ == "__main__":
    main()
