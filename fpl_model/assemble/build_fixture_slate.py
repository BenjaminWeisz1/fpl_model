"""Build the forecast's fixture list: one row per fixture and gameweek, each with FPL Review's likelihood.

Every scheduled fixture of the window (fixtures.csv) is in it. With an FPL Review capture for the window, each
fixture takes FPL Review's likelihood for that gameweek, and a match FPL Review lists in another gameweek than its
scheduled one (a possible double) is added there as an unscheduled row of the same MatchID. A scheduled fixture FPL
Review doesn't list in its gameweek counts as certain, with a warning. Without a capture every fixture is certain.
Every later part-2 stage forecasts each row as if it is played; the likelihood is applied once, when points and stats
are summed per gameweek (user decision, 2026-12-21; §318).

Reads fixtures.csv, players_current.csv, fplreview_capture_status.json and fplreview_minutes_breakdown.csv; writes
fixture_slate.csv (MatchID, Round, Home, Away, Likelihood, Scheduled). Part-2 stage, after the FPL Review capture.

    python -m fpl_model.assemble.build_fixture_slate
"""
import json

import pandas as pd

from fpl_model import paths
from fpl_model.atomic_write import to_csv_atomic
from fpl_model.forecast_horizon import HORIZON
from fpl_model.league_rates import current_season
from fpl_model.team_ratings.get_next_round import get_next_round

DATA = paths.CURRENT
SLATE_FILE = "fixture_slate.csv"
COLUMNS = ["MatchID", "Round", "Home", "Away", "Likelihood", "Scheduled"]


def scheduled_slate(fixtures, season, window):
    """Return the window's scheduled fixtures, each certain."""
    rows = fixtures[(fixtures["Season"] == season) & fixtures["Round"].isin(window)]
    return rows[["MatchID", "Round", "Home", "Away"]].assign(Likelihood=1.0, Scheduled=True).reset_index(drop=True)


def listed_fixtures(breakdown, codes):
    """Return the fixtures FPL Review lists, one per match and gameweek, as full team names with their likelihood.

    Args:
        breakdown: fplreview_minutes_breakdown.csv, one row per player and fixture.
        codes: Team_Short to full team name.

    Returns:
        A frame of Round, Home, Away and Likelihood.

    Raises:
        ValueError: A team code has no name, or the two sides of one fixture carry different likelihoods.
    """
    unknown = sorted(set(breakdown["Team"]) - set(codes) | set(breakdown["Opponent"]) - set(codes))
    if unknown:
        raise ValueError(f"FPL Review team codes without a name in players_current.csv: {unknown}")
    sides = breakdown[["Gameweek", "Team", "Opponent", "Home", "Likelihood"]].drop_duplicates()
    sides = sides.assign(
        Round=sides["Gameweek"].astype(int),
        HomeTeam=[codes[t] if h else codes[o] for t, o, h in zip(sides["Team"], sides["Opponent"], sides["Home"])],
        AwayTeam=[codes[o] if h else codes[t] for t, o, h in zip(sides["Team"], sides["Opponent"], sides["Home"])])
    listed = sides.groupby(["Round", "HomeTeam", "AwayTeam"])["Likelihood"].agg(["min", "max"]).reset_index()
    split = listed[listed["max"] - listed["min"] > 1e-9]
    if len(split):
        raise ValueError(f"Fixtures whose two sides carry different likelihoods: {split.to_dict('records')}")
    return listed.rename(columns={"HomeTeam": "Home", "AwayTeam": "Away", "max": "Likelihood"})[
        ["Round", "Home", "Away", "Likelihood"]]


def build_slate(fixtures, season, window, listed=None):
    """Return the forecast's fixtures for the window.

    Args:
        fixtures: fixtures.csv.
        season: The current season.
        window: The forecast's gameweeks.
        listed: FPL Review's fixtures (listed_fixtures), or None without a capture.

    Returns:
        (slate, warnings): the slate in COLUMNS order and text warnings. Scheduled fixtures keep fixtures.csv's
        order and unscheduled ones follow, by Round and MatchID: the bonus simulation draws its random numbers in
        this order, so a possible match never changes the scheduled ones' draws.
    """
    slate = scheduled_slate(fixtures, season, window)
    if listed is None:
        return slate[COLUMNS], []
    warnings = []
    season_matches = fixtures[fixtures["Season"] == season].set_index(["Home", "Away"])
    keyed = slate.set_index(["Round", "Home", "Away"])
    order = list(keyed.index)
    found, extra = set(), []
    for r in listed.itertuples(index=False):
        key = (r.Round, r.Home, r.Away)
        if key in keyed.index:
            keyed.loc[key, "Likelihood"] = r.Likelihood
            found.add(key)
        elif (r.Home, r.Away) in season_matches.index:
            match = season_matches.loc[(r.Home, r.Away)]
            extra.append({"MatchID": int(match["MatchID"]), "Round": r.Round, "Home": r.Home, "Away": r.Away,
                          "Likelihood": r.Likelihood, "Scheduled": False})
        else:
            warnings.append(f"FPL Review lists {r.Home} v {r.Away} in GW{r.Round}, a match not in this season's "
                            f"fixtures.csv: left out")
    for key in sorted(set(keyed.index) - found):
        warnings.append(f"FPL Review doesn't list {key[1]} v {key[2]} in GW{key[0]}, scheduled there: counted as certain")
    extra = pd.DataFrame(extra, columns=COLUMNS).sort_values(["Round", "MatchID"])
    slate = pd.concat([keyed.loc[order].reset_index(), extra], ignore_index=True)
    slate["MatchID"] = slate["MatchID"].astype(int)
    slate["Scheduled"] = slate["Scheduled"].astype(bool)
    return slate[COLUMNS], warnings


def capture_for(data, window):
    """Return the breakdown of an FPL Review capture that covers exactly the window, or None."""
    status_path = paths.current_file("fplreview_capture_status.json", root=data)
    breakdown_path = paths.current_file("fplreview_minutes_breakdown.csv", root=data)
    if not status_path.is_file() or not breakdown_path.is_file():
        return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if not status.get("used_capture") or status.get("gameweeks") != window:
        return None
    breakdown = pd.read_csv(breakdown_path, encoding="utf-8-sig")
    if "Likelihood" not in breakdown:
        raise SystemExit("fplreview_minutes_breakdown.csv has no Likelihood column: rerun the FPL Review capture stage")
    return breakdown


def main():
    season = current_season()
    first = get_next_round(DATA, season)
    window = list(range(first, first + HORIZON))
    fixtures = pd.read_csv(paths.current_file("fixtures.csv", root=DATA), encoding="utf-8-sig")
    breakdown = capture_for(DATA, window)
    listed = None
    if breakdown is not None:
        players = pd.read_csv(paths.current_file("players_current.csv", root=DATA), encoding="utf-8-sig")
        listed = listed_fixtures(breakdown, dict(zip(players["Team_Short"], players["Team"])))
    slate, warnings = build_slate(fixtures, season, window, listed)
    for w in warnings:
        print(f"WARNING: {w}")
    to_csv_atomic(slate, paths.current_file(SLATE_FILE, root=DATA), index=False, encoding="utf-8-sig")
    unsure = slate[slate["Likelihood"] < 1]
    print(f"Wrote {len(slate)} fixtures for GW{window[0]}-GW{window[-1]} to {SLATE_FILE} "
          f"({'with' if listed is not None else 'without'} FPL Review's likelihoods; {len(unsure)} below certain).")
    if len(unsure):
        print(unsure.to_string(index=False))


if __name__ == "__main__":
    main()
