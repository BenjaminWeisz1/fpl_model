"""League and season rates computed from the data each run, so nobody has to edit them by hand.

Reads gameweek_deadlines.csv, match_results.csv, player_match_stats.csv, team_ratings_history.csv and minutes.csv from
data/current; writes nothing. Imported by part 1, part 2 and part 3 stages. Every rate here is derived from the data:
add a new league constant here rather than typing it into a stage (§181).
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from fpl_model import config, paths

_DATA = paths.CURRENT
RECORDED_TEAM_MINUTES = 11 * 90  # Eleven players times 90 recorded minutes a match.


@lru_cache(maxsize=1)
def current_season():
    """Return the season, as the calendar year of GW1's deadline: 2026 for 2026/27.

    gameweek_deadlines.csv is rewritten first in part 1, so the season moves when FPL publishes the new game.
    """
    deadlines = pd.read_csv(paths.current_file("gameweek_deadlines.csv", root=_DATA), encoding="utf-8-sig")
    first = deadlines.loc[deadlines["Gameweek"] == deadlines["Gameweek"].min(), "Deadline_UTC"].iloc[0]
    return int(str(first)[:4])


@lru_cache(maxsize=1)
def mean_npg():
    """Return the mean non-penalty goals per team-match, the ave_goals update_team_ratings.py trains on."""
    results = pd.read_csv(paths.current_file("match_results.csv", root=_DATA), encoding="utf-8-sig", usecols=["Home_NPG", "Away_NPG"])
    return float(pd.concat([results["Home_NPG"], results["Away_NPG"]]).mean())


# The penalty level is set from the seasons since PGMOL's 2024/25 handball and VAR guidance, which cut penalties by
# about a fifth; the earlier seasons describe a different refereeing regime (§311, §313). Move the break season by
# decision when a new guidance change is announced, not on a few weeks' counts.
PENALTY_BREAK_SEASON = 2024
# The prior era: after 2020/21's stricter handball law was reversed, before the break.
PENALTY_PRE_BREAK_SEASONS = (2021, 2022, 2023)
# Standard deviation, on the log scale, of how far a league's penalty level moves between refereeing eras. Chosen,
# not fitted: documented guidance changes moved league rates by 20-50% in a season (§313).
PENALTY_PRIOR_SD = 0.15


def pooled_penalty_ratio(post_attempts, post_forecast, pre_attempts, pre_forecast, prior_sd=PENALTY_PRIOR_SD):
    """Return post-break attempts per forecast goal, shrunk toward the pre-break ratio on the log scale.

    A rate from n attempts has a log variance of about 1 / n, so the post-break seasons get the weight
    n / (n + 1 / prior_sd^2) and the pre-break ratio the rest. A few seasons of a rare event can be high or low by
    luck; the pooling keeps a small sample from setting the level alone.

    Args:
        post_attempts: Penalty attempts in the seasons since the break.
        post_forecast: The pre-match goal forecasts of the same team-matches, summed.
        pre_attempts: Penalty attempts in the pre-break seasons.
        pre_forecast: Their summed goal forecasts.
        prior_sd: How far, on the log scale, the level may move between eras.

    Returns:
        Penalty attempts per forecast non-penalty goal.
    """
    post, pre = post_attempts / post_forecast, pre_attempts / pre_forecast
    weight = post_attempts / (post_attempts + prior_sd ** -2)
    return float(np.exp(weight * np.log(post) + (1 - weight) * np.log(pre)))


def _team_attempts_and_forecasts():
    """Return each team-match's penalty attempts beside the team model's pre-match goal forecast."""
    stats = pd.read_csv(paths.current_file("player_match_stats.csv", root=_DATA), encoding="utf-8-sig", low_memory=False,
                        usecols=["Season", "Team", "Opponent", "Venue", "PKatt"])
    attempts = stats.groupby(["Season", "Team", "Opponent", "Venue"], as_index=False)["PKatt"].sum()
    hist = pd.read_csv(paths.current_file("team_ratings_history.csv", root=_DATA), encoding="utf-8-sig",
                       usecols=["Season", "Home", "Away", "Home_Prediction", "Away_Prediction"])
    forecasts = pd.concat([
        hist.rename(columns={"Home": "Team", "Away": "Opponent", "Home_Prediction": "Pred"}).assign(Venue="Home"),
        hist.rename(columns={"Away": "Team", "Home": "Opponent", "Away_Prediction": "Pred"}).assign(Venue="Away"),
    ])[["Season", "Team", "Opponent", "Venue", "Pred"]]
    rows = forecasts.merge(attempts, on=["Season", "Team", "Opponent", "Venue"], how="left", validate="one_to_one")
    if rows["PKatt"].isna().any():
        raise ValueError(f"{int(rows['PKatt'].isna().sum())} team-matches in team_ratings_history.csv have no player rows")
    return rows


@lru_cache(maxsize=1)
def penalty_rates():
    """Return the league's penalty attempts per forecast non-penalty goal and its penalty conversion.

    The ratio multiplies the team's pre-match goal forecast, so it is measured against forecasts too: the seasons
    since PENALTY_BREAK_SEASON, pooled toward PENALTY_PRE_BREAK_SEASONS (pooled_penalty_ratio). It was adopted by
    user decision; out of time no ratio beat the all-season one with an interval above 0, but that one ran 20% high
    from 2024/25 on (§311-§313). PENALTY_RATE=pooled reverts to attempts per player-row non-penalty goal over every
    season. Recency weighting, in-season updating, a power below 1, a home term, team multipliers and box touches
    all failed out of time (§311, §312, §314). Conversion is over every league penalty either way.

    Returns:
        (attempts per forecast non-penalty goal, goals per attempt).

    Raises:
        ValueError: A team-match in team_ratings_history.csv has no player rows.
    """
    stats = pd.read_csv(paths.current_file("player_match_stats.csv", root=_DATA), encoding="utf-8-sig", low_memory=False,
                        usecols=["PKatt", "PK", "NPG"])
    conversion = float(stats["PK"].sum() / stats["PKatt"].sum())
    if config.get("PENALTY_RATE") == "pooled":
        return float(stats["PKatt"].sum() / stats["NPG"].sum()), conversion
    rows = _team_attempts_and_forecasts()
    post = rows[rows["Season"] >= PENALTY_BREAK_SEASON]
    pre = rows[rows["Season"].isin(PENALTY_PRE_BREAK_SEASONS)]
    return pooled_penalty_ratio(post["PKatt"].sum(), post["Pred"].sum(), pre["PKatt"].sum(), pre["Pred"].sum()), conversion


def check_minutes_round(first_round):
    """Stop if minutes.csv doesn't start at the forecast's first round.

    Later stages pair its rounds with the forecast by position, so a mismatch would give every player
    the wrong week's minutes with no error. Column names such as 10_xMins carry the real round (§184).

    Args:
        first_round: The forecast's first gameweek.

    Raises:
        ValueError: minutes.csv starts at another round.
    """
    columns = pd.read_csv(paths.current_file("minutes.csv", root=_DATA), encoding="utf-8-sig", nrows=0).columns
    rounds = sorted(int(c.split("_")[0]) for c in columns if re.match(r"^\d+_xMins$", c))
    if not rounds or rounds[0] != first_round:
        raise ValueError(f"minutes.csv starts at round {rounds[0] if rounds else None} but the forecast starts at "
                         f"round {first_round}. Refresh minutes.csv, or run part 1 if a deadline has passed since it ran.")


def recorded_clock_scale(rows):
    """Return RECORDED_TEAM_MINUTES divided by FPL Review's typical minutes for one team in one gameweek.

    Computed from this week's xMins, so it follows FPL Review if its clock changes. The median of team-gameweek
    totals keeps a double or blank gameweek from moving it.

    Args:
        rows: Player-fixture rows with Team, Round and xMins_Raw.

    Returns:
        The factor that turns FPL Review's minutes into recorded minutes.
    """
    return RECORDED_TEAM_MINUTES / rows.groupby(["Team", "Round"])["xMins_Raw"].sum().median()


@lru_cache(maxsize=1)
def minute_bands():
    """Return the mean minutes of a 60+ appearance and of a 1-59 appearance, from FPL-era recorded minutes."""
    stats = pd.read_csv(paths.current_file("player_match_stats.csv", root=_DATA), encoding="utf-8-sig", low_memory=False,
                        usecols=["Data_Source", "Minutes"])
    minutes = stats.loc[stats["Data_Source"] == "FPL_API", "Minutes"]
    return float(minutes[minutes >= 60].mean()), float(minutes[(minutes >= 1) & (minutes < 60)].mean())
