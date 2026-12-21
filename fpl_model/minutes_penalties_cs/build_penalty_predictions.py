"""Predicted penalty attempts, goals and points per player per gameweek.

A team's expected attempts in a fixture are its forecast non-penalty goals times league_rates.penalty_rates(); they
are shared among its players by FPL Review's penalty shares (penalty_share.csv) and the time each is expected on the
pitch in that fixture, then turned into goals and points with each player's shrunk conversion rate. A missed
penalty's BPS is charged in the bonus simulation, not here. Each fixture is forecast as if played;
penalty_predictions_fixtures.csv keeps one row per player and fixture with its Likelihood, and penalty_predictions.csv
the likelihood-weighted sums per gameweek (§318). Reads fixture_goal_predictions.csv, penalty_share.csv,
minutes_probabilities.csv, minutes_probabilities_fixtures.csv, penalty_log.csv and player_match_stats.csv. Part-2
stage, after predict_fixture_goals.

Never normalise a team's shares to sum to 1: they apply while the player is on the pitch (§183).

    python -m fpl_model.minutes_penalties_cs.build_penalty_predictions
"""
import pandas as pd

from fpl_model import paths
from fpl_model.forecast_horizon import GAMEWEEKS  # noqa: E402  (the forecast window, set in one place)
from fpl_model.league_rates import check_minutes_round, penalty_rates, recorded_clock_scale  # noqa: E402

# FPL points for a goal by position, and the points a missed penalty costs.
PTS_PER_GOAL = {"G": 10, "D": 6, "M": 5, "F": 4}
MISSED_PENALTY_PTS = 2
# A taker's conversion is shrunk toward PRIOR_CONVERSION with the weight of PRIOR_ATTEMPTS kicks, because a taker's own
# few kicks say little: conversion barely persists between takers. 0.79 is typed in; league_rates.penalty_rates()
# measures 0.81 on every league penalty, and switching to it is a model change, not a tidy-up.
PRIOR_CONVERSION = 0.79
PRIOR_ATTEMPTS = 10
# penalty_log.csv holds every attempt from 2025/26; earlier seasons come from player_match_stats.csv's fbref columns.
PENALTY_LOG_FIRST_SEASON = 2025

FIXTURE_GOALS_FILE = paths.current_file("fixture_goal_predictions.csv", root=paths.CURRENT)
PENALTY_SHARE_FILE = paths.current_file("penalty_share.csv", root=paths.CURRENT)
PLAYERS_CURRENT_FILE = paths.current_file("players_current.csv", root=paths.CURRENT)
PENALTY_LOG_FILE = paths.current_file("penalty_log.csv", root=paths.CURRENT)
PLAYER_MATCH_STATS_FILE = paths.current_file("player_match_stats.csv", root=paths.CURRENT)
MINUTES_PROBS_FILE = paths.current_file("minutes_probabilities.csv", root=paths.CURRENT)
MINUTES_FIXTURES_FILE = paths.current_file("minutes_probabilities_fixtures.csv", root=paths.CURRENT)
OUT_FILE = paths.current_file("penalty_predictions.csv", root=paths.CURRENT)
FIXTURES_OUT_FILE = paths.current_file("penalty_predictions_fixtures.csv", root=paths.CURRENT)


def resolve_names(pen_share, players_current, name_col):
    """Return each penalty-share row's Web_Name, resolved as build_minutes_probabilities.py does.

    Tries (raw name, team code) first, then (Web_Name, team code) for files already in the disambiguated form.
    Raw names repeat across teams, so the team is always part of the key; penalty_share.csv's Team holds codes
    such as CHE, so the lookups use Team_Short (§183).

    Args:
        pen_share: Penalty-share rows with a name column and Team.
        players_current: players_current.csv.
        name_col: The name column of pen_share.

    Returns:
        A Series of Web_Names, the original name where neither key matches.
    """
    if "Raw_Web_Name" not in players_current.columns:
        print("WARNING: players_current.csv has no Raw_Web_Name column yet (run "
              "fetch_bootstrap.py at least once) -- falling back to matching on "
              "Web_Name directly, which will misresolve any disambiguated names.")
        raw_name_lookup = {}
    else:
        raw_name_lookup = dict(zip(
            zip(players_current["Raw_Web_Name"], players_current["Team_Short"]),
            players_current["Web_Name"]))

    web_name_lookup = dict(zip(
        zip(players_current["Web_Name"], players_current["Team_Short"]),
        players_current["Web_Name"]))

    def resolve_one(name, team):
        if (name, team) in raw_name_lookup:
            return raw_name_lookup[(name, team)]
        if (name, team) in web_name_lookup:
            return web_name_lookup[(name, team)]
        return name

    return pen_share.apply(lambda r: resolve_one(r[name_col], r["Team"]), axis=1)


def on_pitch_share(xmins, scale):
    """Return the share of a match the player is expected to be on the pitch, from his xMins in it.

    FPL Review's shares apply while the player is on the pitch, so a team's shares sum above 1: a
    second-choice taker counts for when the first choice has gone off. Share times this fraction sums
    to about 1 per team (§183). xMins is on the recorded clock, as in build_simulation_features.py.

    Args:
        xmins: FPL Review's xMins in the fixture.
        scale: league_rates.recorded_clock_scale() of this week's minutes.

    Returns:
        Fractions between 0 and 1.
    """
    return (xmins.fillna(0) * scale / 90).clip(upper=1)


def build_conversion_rates(penalty_log, player_match_stats):
    """Return each player's penalty conversion, shrunk toward PRIOR_CONVERSION.

    Args:
        penalty_log: penalty_log.csv, one row per attempt from PENALTY_LOG_FIRST_SEASON, Scored true or false.
        player_match_stats: player_match_stats.csv, whose PK and PKatt cover the earlier seasons.

    Returns:
        A Series of conversion rates by Player.
    """
    prior_stats = player_match_stats[pd.to_numeric(player_match_stats["Season"]) < PENALTY_LOG_FIRST_SEASON]
    prior = prior_stats.groupby("Player")[["PK", "PKatt"]].sum()

    recent = penalty_log.copy()
    recent["Penalties_Scored"] = recent["Scored"].astype(str).str.strip().str.upper().isin(
        ["TRUE", "1", "YES"])
    recent_totals = recent.groupby("Player").agg(
        Penalties_Scored=("Penalties_Scored", "sum"),
        Penalties_Attempted=("Player", "size"),
    )

    totals = prior.rename(columns={"PK": "Penalties_Scored", "PKatt": "Penalties_Attempted"})
    totals = totals.add(recent_totals, fill_value=0)
    return ((PRIOR_CONVERSION * PRIOR_ATTEMPTS + totals["Penalties_Scored"])
            / (PRIOR_ATTEMPTS + totals["Penalties_Attempted"]))


def main():
    attempts_per_goal, _ = penalty_rates()
    fixture_goals = pd.read_csv(FIXTURE_GOALS_FILE)
    pen_share = pd.read_csv(PENALTY_SHARE_FILE)
    players_current = pd.read_csv(PLAYERS_CURRENT_FILE, encoding="utf-8-sig")
    penalty_log = pd.read_csv(PENALTY_LOG_FILE, encoding="utf-8-sig")
    player_match_stats = pd.read_csv(PLAYER_MATCH_STATS_FILE, encoding="utf-8-sig", low_memory=False)
    conversion_rates = build_conversion_rates(penalty_log, player_match_stats)
    minutes_probs = pd.read_csv(MINUTES_PROBS_FILE, encoding="utf-8-sig")
    clock = minutes_probs.melt(id_vars=["Team"], value_vars=[f"xMins_GW{gw}" for gw in GAMEWEEKS],
                               var_name="Round", value_name="xMins_Raw")
    scale = recorded_clock_scale(clock)

    pen_share = pen_share.copy()
    pen_share["Web_Name"] = resolve_names(pen_share, players_current, "Player")

    home_side = fixture_goals[["Round", "MatchID", "Home", "Home_Pred_NPG", "Likelihood"]].rename(
        columns={"Home": "Team", "Home_Pred_NPG": "Team_Pred_NPG"})
    away_side = fixture_goals[["Round", "MatchID", "Away", "Away_Pred_NPG", "Likelihood"]].rename(
        columns={"Away": "Team", "Away_Pred_NPG": "Team_Pred_NPG"})
    team_npg = pd.concat([home_side, away_side], ignore_index=True)
    team_npg["Team_PenAttempts"] = team_npg["Team_Pred_NPG"] * attempts_per_goal

    min_round = fixture_goals["Round"].min()
    check_minutes_round(min_round)
    round_to_gw = {min_round + i: gw for i, gw in enumerate(GAMEWEEKS)}
    team_npg["GW"] = team_npg["Round"].map(round_to_gw)

    out = players_current[["Player", "Web_Name", "Pos", "Team", "Price"]].copy()
    out["PenaltyConversionRate"] = out["Player"].map(conversion_rates).fillna(PRIOR_CONVERSION)

    # One row per player and fixture of his team: the team's attempts in it, his share that gameweek, and the part
    # of that match he is expected to be on the pitch.
    shares = pen_share.melt(id_vars=["Web_Name"], value_vars=[f"GW{gw}" for gw in GAMEWEEKS],
                            var_name="_gw", value_name="Share")
    shares = shares.assign(GW=shares["_gw"].str[2:].astype(int), Share=shares["Share"].astype(float))
    fixture_minutes = pd.read_csv(MINUTES_FIXTURES_FILE, encoding="utf-8-sig")[["Player", "MatchID", "Round", "xMins"]]
    rows = out.merge(team_npg, on="Team", how="inner")
    rows = rows.merge(shares[["Web_Name", "GW", "Share"]], on=["Web_Name", "GW"], how="left")
    rows = rows.merge(fixture_minutes.rename(columns={"Player": "Web_Name"}), on=["Web_Name", "MatchID", "Round"],
                      how="left", validate="many_to_one")
    rows["PenAttempts"] = rows["Team_PenAttempts"] * rows["Share"].fillna(0) * on_pitch_share(rows["xMins"], scale)
    rows["PenGoals"] = rows["PenAttempts"] * rows["PenaltyConversionRate"]
    pts_per_goal = rows["Pos"].map(PTS_PER_GOAL).fillna(0)
    rows["PenPts"] = rows["PenAttempts"] * (
        rows["PenaltyConversionRate"] * pts_per_goal
        - (1 - rows["PenaltyConversionRate"]) * MISSED_PENALTY_PTS
    )

    stats = ["PenAttempts", "PenGoals", "PenPts"]
    weighted = rows[["Player", "GW"]].join(rows[stats].mul(rows["Likelihood"], axis=0))
    weighted = weighted.groupby(["Player", "GW"])[stats].sum()
    for gw in GAMEWEEKS:
        keys = pd.MultiIndex.from_arrays([out["Player"], [gw] * len(out)])
        for stat in stats:
            out[f"{stat}_GW{gw}"] = weighted[stat].reindex(keys).fillna(0).to_numpy().round(4)

    by_fixture = rows[["Player", "Web_Name", "Pos", "Team", "GW", "Round", "MatchID", "Likelihood", *stats]]
    by_fixture = by_fixture.assign(**{stat: by_fixture[stat].round(4) for stat in stats})
    by_fixture.to_csv(FIXTURES_OUT_FILE, index=False, encoding="utf-8-sig")

    out.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out)} players to {OUT_FILE}")
    print(out[out["PenAttempts_GW1"] > 0.01].sort_values("PenAttempts_GW1", ascending=False).head(10))


if __name__ == "__main__":
    main()
