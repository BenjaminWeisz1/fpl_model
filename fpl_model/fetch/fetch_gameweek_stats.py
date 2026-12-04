"""
Fetches FPL-era player-match rows from the FPL API into player_match_stats.csv.
Must run BEFORE fetch_fixtures_results.py.

A fixture is appended once, when FPL first marks it finished_provisional. FPL keeps
correcting a gameweek (bonus, defensive contributions, xG/xA) until its event is
data_checked, so a gameweek fetched before then is recorded in
state/gameweek_stats_provisional.json and re-pulled on every later run: the value
columns of its existing rows are overwritten with FPL's current figures (MatchID,
Position and identity are kept; penalties still come from penalty_log.csv). It leaves
the list after the first refresh made once FPL has checked it. CHANGELOG §266.

    python -m fpl_model.fetch.fetch_gameweek_stats [--refresh-gameweek N ...]
"""

import argparse
import json

import pandas as pd
import requests

from fpl_model import paths
from fpl_model.fetch import penalty_reconcile
from fpl_model.fetch.team_name_map import to_fbref_name

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
LIVE_URL = "https://fantasy.premierleague.com/api/event/{event_id}/live/"

PLAYER_STATS_FILE = paths.current_file("player_match_stats.csv", root=paths.CURRENT)
PENALTY_LOG_FILE = paths.current_file("penalty_log.csv", root=paths.CURRENT)
PROVISIONAL_FILE = paths.current_file("gameweek_stats_provisional.json", root=paths.CURRENT)

from fpl_model.atomic_write import to_csv_atomic  # noqa: E402
from fpl_model.league_rates import current_season  # noqa: E402

CURRENT_SEASON = current_season()

ROW_KEY = ["Season", "Player", "Team", "Opponent", "Venue"]
# Columns a refresh may overwrite: FPL's own figures. PK/PKatt/NPG/npxG follow from
# penalty_log.csv and xG in penalty_reconcile.
REFRESH_COLUMNS = ["Minutes", "CrdY", "CrdR", "xG", "xAG", "Goals", "Assists", "Tkl", "Recov", "CBI",
                   "Defensive_Contribution", "Clean_Sheet", "Goals_Conceded", "Own_Goals", "Saves",
                   "Bonus", "BPS", "Penalties_Missed", "Penalties_Saved"]


def fetch_json(url):
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def load_provisional(path=None, season=CURRENT_SEASON):
    """Gameweeks of this season fetched before FPL had checked them."""
    path = PROVISIONAL_FILE if path is None else path
    if not path.exists():
        return set()
    state = json.loads(path.read_text(encoding="utf-8"))
    return set(state.get("gameweeks", [])) if state.get("season") == season else set()


def save_provisional(gameweeks, path=None, season=CURRENT_SEASON):
    path = PROVISIONAL_FILE if path is None else path
    path.write_text(json.dumps({"season": season, "gameweeks": sorted(gameweeks)}, indent=2) + "\n",
                    encoding="utf-8")


def still_provisional(provisional, fetched_now, checked):
    """Gameweeks to re-pull next run: listed or fetched now, and not yet checked by FPL."""
    return {gw for gw in (provisional | fetched_now) if not checked.get(gw, False)}


def live_row(stats, player_name, team_name, opp_name, venue, pk, pkatt):
    """One player_match_stats row (without MatchID) from an event/live element's stats."""
    xg = float(stats.get("expected_goals", 0.0) or 0.0)
    return {
        "Player": player_name,
        "Team": team_name,
        "Opponent": opp_name,
        "Venue": venue,
        "Position": pd.NA,
        "Minutes": stats["minutes"],
        "PK": pk,
        "PKatt": pkatt,
        "CrdY": stats["yellow_cards"],
        "CrdR": stats["red_cards"],
        # FPL xG includes penalties; reconcile_player_stats derives npxG from it
        "npxG": xg,
        "xG": xg,
        "xAG": float(stats.get("expected_assists", 0.0) or 0.0),
        "Goals": stats["goals_scored"],
        "Assists": stats["assists"],
        "Tkl": stats.get("tackles"),
        "Recov": stats.get("recoveries"),
        "CBI": stats.get("clearances_blocks_interceptions"),
        "Defensive_Contribution": stats.get("defensive_contribution"),
        "Clean_Sheet": stats["clean_sheets"],
        "Goals_Conceded": stats["goals_conceded"],
        "Own_Goals": stats["own_goals"],
        "Saves": stats["saves"],
        "Bonus": stats["bonus"],
        "BPS": stats["bps"],
        "Penalties_Missed": stats["penalties_missed"],
        "Penalties_Saved": stats["penalties_saved"],
        "NPG": stats["goals_scored"] - pk,
        "Data_Source": "FPL_API",
        "Season": CURRENT_SEASON,
    }


def gameweek_rows(live_data, gw, team_fixture_map, fixture_by_id, player_lookup, team_lookup,
                  pk_lookup, pkatt_lookup):
    """Rows of every player who played in this gameweek's fixtures in team_fixture_map."""
    rows = []
    for el in live_data["elements"]:
        stats = el["stats"]
        if stats["minutes"] <= 0 or el["id"] not in player_lookup:
            continue
        info = player_lookup[el["id"]]
        team_id = info["TeamID"]
        if team_id not in team_fixture_map:
            continue  # this player's team didn't feature in a selected fixture this GW
        opp_id, venue = team_fixture_map[team_id]
        player_name = info["Player"]
        played_in = [fixture_by_id[e["fixture"]] for e in el.get("explain", []) if e["fixture"] in fixture_by_id]
        if played_in and not any(team_id in teams for teams in played_in):
            # moved between the match and this fetch: bootstrap has no record of his club then
            print(f"WARNING: {player_name} played GW{gw} for another club and has moved since; "
                  f"row not added, add it by hand")
            continue
        team_name, opp_name = team_lookup[team_id], team_lookup[opp_id]
        key = (CURRENT_SEASON, player_name, opp_name, venue)
        rows.append(live_row(stats, player_name, team_name, opp_name, venue,
                             pk_lookup.get(key, 0), pkatt_lookup.get(key, 0)))
    return rows


def _differs(a, b):
    if pd.isna(a) and pd.isna(b):
        return False
    if pd.isna(a) or pd.isna(b):
        return True
    return abs(float(a) - float(b)) > 1e-9


def apply_refresh(existing, fresh_rows, fixture_sides):
    """Overwrite REFRESH_COLUMNS of existing FPL-era rows with FPL's current figures.

    fixture_sides: the (Season, Team, Opponent, Venue) sides being refreshed. Returns
    (updated frame, changes, appeared, vanished): changes lists (key, column, old, new);
    appeared holds fresh rows with no existing row (the caller appends them); vanished,
    keys of existing rows on those sides that FPL no longer lists (kept, reported).
    """
    out = existing.copy()
    fpl = out["Data_Source"].eq("FPL_API")
    side = pd.Series(list(zip(out["Season"], out["Team"], out["Opponent"], out["Venue"])), index=out.index)
    index_by_key = {}
    for i in out.index[fpl & side.isin(fixture_sides)]:
        index_by_key.setdefault(tuple(out.loc[i, ROW_KEY]), []).append(i)
    changes, appeared, seen = [], [], set()
    for row in fresh_rows:
        key = tuple(row[c] for c in ROW_KEY)
        hits = index_by_key.get(key, [])
        if not hits:
            appeared.append(row)
            continue
        seen.add(key)
        if len(hits) > 1:
            print(f"WARNING: {len(hits)} rows share {key}; not refreshed")
            continue
        i = hits[0]
        for c in REFRESH_COLUMNS:
            if _differs(out.at[i, c], row[c]):
                changes.append((key, c, out.at[i, c], row[c]))
                if out[c].dtype.kind in "iu" and (pd.isna(row[c]) or float(row[c]) != int(row[c])):
                    out[c] = out[c].astype(float)
                out.at[i, c] = row[c]
    vanished = [k for k in index_by_key if k not in seen]
    return out, changes, appeared, vanished


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch FPL-era player-match rows.")
    parser.add_argument("--refresh-gameweek", type=int, nargs="*", default=[],
                        help="also re-pull these already-fetched gameweeks")
    args = parser.parse_args(argv)

    bootstrap = fetch_json(BOOTSTRAP_URL)
    fixtures = fetch_json(FIXTURES_URL)
    checked = {e["id"]: bool(e.get("data_checked")) for e in bootstrap["events"]}

    team_lookup = {t["id"]: to_fbref_name(t["name"]) for t in bootstrap["teams"]}
    player_lookup = {p["id"]: {
        "Player": f'{p["first_name"]} {p["second_name"]}'.strip(),
        "TeamID": p["team"],
    } for p in bootstrap["elements"]}

    existing = pd.read_csv(PLAYER_STATS_FILE, encoding="utf-8-sig", low_memory=False)
    if "Season" not in existing.columns:
        raise RuntimeError(
            "player_match_stats.csv has no Season column -- run backfill_season_column.py "
            "once before running this script for the first time."
        )
    existing_fpl = existing[existing["Data_Source"] == "FPL_API"]
    # A fixture is fetched once, for both teams together. Only then can bootstrap's team be trusted:
    # it is today's club, so a past gameweek would give a player who has moved a false row (§183).
    fetched = set(zip(
        existing_fpl["Season"], existing_fpl["Team"], existing_fpl["Opponent"], existing_fpl["Venue"]))

    penalty_log = pd.read_csv(PENALTY_LOG_FILE, encoding="utf-8-sig")
    pk_lookup = {}
    pkatt_lookup = {}
    for _, row in penalty_log.iterrows():
        key = (row["Season"], row["Player"], row["Opponent"], row["HomeAway"])
        pkatt_lookup[key] = pkatt_lookup.get(key, 0) + 1
        if str(row["Scored"]).strip().upper() == "TRUE":
            pk_lookup[key] = pk_lookup.get(key, 0) + 1

    fixtures_by_gw = {}
    for f in fixtures:
        if f["finished_provisional"] and f["event"] is not None:
            fixtures_by_gw.setdefault(f["event"], []).append(f)
    gws_finished = sorted(fixtures_by_gw)
    print(f"Finished gameweeks with fixtures: {gws_finished}")

    provisional = load_provisional()
    to_refresh = (provisional | set(args.refresh_gameweek)) & set(gws_finished)
    if to_refresh:
        print(f"Refreshing gameweeks fetched before FPL checked them: {sorted(to_refresh)}")

    new_rows, fresh_rows, refresh_sides, fetched_now = [], [], set(), set()
    for gw in gws_finished:
        new_map, refresh_map, fixture_by_id = {}, {}, {}
        for f in fixtures_by_gw[gw]:
            home_id, away_id = f["team_h"], f["team_a"]
            fixture_by_id[f["id"]] = {home_id, away_id}
            for team_id, opp_id, venue in ((home_id, away_id, "Home"), (away_id, home_id, "Away")):
                side = (CURRENT_SEASON, team_lookup[team_id], team_lookup[opp_id], venue)
                if side not in fetched:
                    new_map[team_id] = (opp_id, venue)
                elif gw in to_refresh:
                    refresh_map[team_id] = (opp_id, venue)
                    refresh_sides.add(side)
        if not new_map and not refresh_map:
            continue

        live_data = fetch_json(LIVE_URL.format(event_id=gw))
        fetched_now.add(gw)
        lookups = (fixture_by_id, player_lookup, team_lookup, pk_lookup, pkatt_lookup)
        if new_map:
            new_rows += gameweek_rows(live_data, gw, new_map, *lookups)
        if refresh_map:
            fresh_rows += gameweek_rows(live_data, gw, refresh_map, *lookups)

    changes = []
    if fresh_rows:
        existing, changes, appeared, vanished = apply_refresh(existing, fresh_rows, refresh_sides)
        new_rows += appeared  # played per FPL's corrected data but missing from the first fetch
        if appeared:
            print(f"Refresh found {len(appeared)} appearances missing from the first fetch; added")
        for key in vanished:
            print(f"WARNING: FPL no longer lists {key} with minutes; row kept, check it by hand")
        print(f"Refresh: {len(changes)} values changed in {len({c[0] for c in changes})} rows")
        for col, n in pd.Series([c[1] for c in changes], dtype=object).value_counts().items():
            print(f"  {col}: {n}")

    next_match_id = existing["MatchID"].max() + 1
    for row in new_rows:
        row["MatchID"] = next_match_id
        next_match_id += 1
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing, new_df], ignore_index=True, sort=False) if new_rows else existing

    # Re-apply penalty_log.csv to every FPL-era row, so penalties logged or corrected after
    # their match was fetched still reach PK/PKatt/NPG (CHANGELOG §73).
    combined, report = penalty_reconcile.reconcile_player_stats(combined, penalty_reconcile.load_log())
    penalty_reconcile.warn(report, "player_match_stats")

    if new_rows or changes or report["rows_changed"]:
        to_csv_atomic(combined, PLAYER_STATS_FILE, index=False, encoding="utf-8-sig")
        print(f"Added {len(new_df)} new player-match rows to {PLAYER_STATS_FILE}; "
              f"refreshed {len(changes)} values; "
              f"penalty_log reconciliation changed {report['rows_changed']} rows")
        if new_rows:
            print(new_df[["Player", "Team", "Opponent", "Venue", "Goals", "PK", "NPG"]].head(10))
    else:
        print("No new player-match rows to add (nothing newly finished, or already fetched).")

    # Written after the data, so a failed data write leaves the gameweek on the list.
    still = still_provisional(provisional, fetched_now, checked)
    if still != provisional:
        save_provisional(still)
    if still:
        print(f"Gameweeks still provisional (re-pulled next run): {sorted(still)}")


if __name__ == "__main__":
    main()
