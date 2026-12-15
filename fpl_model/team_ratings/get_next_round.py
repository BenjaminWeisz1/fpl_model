"""
The first gameweek to forecast, and the matches still to be played.

Two questions, answered separately since §290 (user decision 2026-12-14):
  * get_next_round -- the forecast window's first gameweek: the first one whose deadline hasn't passed
    (gameweek_deadlines.csv, refreshed by part 1). After a deadline its gameweek can no longer be changed, so the
    forecasts move on even while its last matches are still to be played. Never earlier than the first round with an
    unplayed match, and that round alone when the deadlines file is missing.
  * first_unplayed_round / unplayed_before -- matches not yet played, wherever their gameweek's deadline is. The
    predicted table and the card-ban match count need these, not the window.
Once a gameweek's matches are all played both give the same round, so the outputs only differ between a deadline and
that gameweek's last match.

FPL_MODEL_NOW (config) pins the clock, so a rerun on frozen inputs sees the window they were frozen in.

    from fpl_model.team_ratings.get_next_round import get_next_round
    next_round = get_next_round(data_dir, season=2026)
"""
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from fpl_model import config, paths


def now_utc():
    """The current time, or FPL_MODEL_NOW when set."""
    pinned = config.get("FPL_MODEL_NOW")
    return datetime.fromisoformat(pinned.replace("Z", "+00:00")) if pinned else datetime.now(UTC)


def first_open_deadline(data_dir: Path, now=None):
    """The first gameweek whose deadline is after `now`, or None when the deadlines file is missing or all have passed."""
    file = paths.current_file("gameweek_deadlines.csv", root=data_dir)
    if not file.exists():
        return None
    now = now or now_utc()
    deadlines = pd.read_csv(file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    open_gws = [int(g) for g, d in zip(deadlines["Gameweek"], deadlines["Deadline_UTC"], strict=True)
                if d.strip() and datetime.fromisoformat(d.strip().replace("Z", "+00:00")) > now]
    return min(open_gws) if open_gws else None


def get_next_round(data_dir: Path, season: int, now=None) -> int:
    """The forecast window's first gameweek: the first whose deadline hasn't passed, and no earlier than the first
    round with an unplayed match (see the module docstring)."""
    unplayed = first_unplayed_round(data_dir, season)
    deadline = first_open_deadline(data_dir, now)
    return unplayed if deadline is None else max(unplayed, deadline)


def unplayed_before(data_dir: Path, season: int, round_num: int) -> dict:
    """{team: matches in rounds before round_num not yet played}, e.g. a match still to come after its deadline."""
    played, fixtures = _played_and_fixtures(data_dir, season)
    keys = set(zip(played["Home"], played["Away"]))
    late = fixtures[(fixtures["Round"] < round_num) & fixtures["Round"].notna()]
    late = late[[(h, a) not in keys for h, a in zip(late["Home"], late["Away"], strict=True)]]
    return pd.concat([late["Home"], late["Away"]]).value_counts().to_dict()


def _played_and_fixtures(data_dir, season):
    match_results = pd.read_csv(paths.current_file("match_results.csv", root=data_dir))
    fixtures = pd.read_csv(paths.current_file("fixtures.csv", root=data_dir))
    played = match_results[match_results["Season"] == season].copy()
    fixtures = fixtures[fixtures["Season"] == season].copy()
    for frame in (played, fixtures):
        for side in ("Home", "Away"):
            frame[side] = frame[side].str.strip()
    return played, fixtures


def first_unplayed_round(data_dir: Path, season: int) -> int:
    """The first round with an
    unplayed fixture (§186). A rearranged match leaves an earlier round open,
    so one past the highest played round would skip rounds. A season with no
    played match starts at its first round; a finished season returns one past
    its last round.

    Joins match_results.csv (which has no Round column) against fixtures.csv
    on (Season, Home, Away) to discover which round each played match
    corresponds to. This assumes fixtures.csv Round is current;
    fetch_fixtures_results.py checks it against FPL's event each part 1.
    """
    match_results = pd.read_csv(paths.current_file("match_results.csv", root=data_dir))
    fixtures = pd.read_csv(paths.current_file("fixtures.csv", root=data_dir))

    played = match_results[match_results["Season"] == season]
    fixtures_this_season = fixtures[fixtures["Season"] == season].copy()
    if fixtures_this_season.empty:
        raise ValueError(f"fixtures.csv has no rows for season {season}")
    for side in ("Home", "Away"):
        fixtures_this_season[side] = fixtures_this_season[side].str.strip()

    if played.empty:
        return int(fixtures_this_season["Round"].min())

    merged = played.merge(
        fixtures_this_season[["Season", "Home", "Away", "Round"]],
        on=["Season", "Home", "Away"], how="left", validate="many_to_one"
    )

    unmatched = merged[merged["Round"].isna()]
    if len(unmatched) > 0:
        print(f"WARNING: {len(unmatched)} played match(es) in match_results.csv have no "
              f"corresponding row in fixtures.csv -- check for a team-name mismatch between "
              f"the two files:")
        print(unmatched[["Home", "Away"]].drop_duplicates().to_string(index=False))

    if merged["Round"].notna().sum() == 0:
        raise ValueError(
            f"No played matches for season {season} could be matched to fixtures.csv at all -- "
            f"cannot determine next round. Check team-name consistency between "
            f"match_results.csv and fixtures.csv before proceeding."
        )

    played_keys = set(zip(played["Home"], played["Away"]))
    # A blank Round is a postponed match with no date yet: it belongs to no round, so it can't hold the window.
    open_rounds = [r for h, a, r in zip(fixtures_this_season["Home"], fixtures_this_season["Away"],
                                        fixtures_this_season["Round"]) if (h, a) not in played_keys and pd.notna(r)]
    if not open_rounds:
        return int(fixtures_this_season["Round"].max()) + 1
    return int(min(open_rounds))
