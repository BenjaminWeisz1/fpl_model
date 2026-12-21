"""Turns the weekly FPL Review capture into minutes.csv, penalty_share.csv and a per-fixture minutes breakdown.

FPL Review's planner (app.fplreview.com, Projections) loads every player's projection into the page at once. Claude
saves FPL Review's own figures (the React prop `originalPlayerData`, not the copy the planner lets you edit) as JSON
before part 2, by the routine in FPLREVIEW.md. This stage replaces the hand downloads of minutes.csv and
review_pk_share.xlsx (§292): it writes the same two files in their old format, so no downstream stage changes, plus
the breakdown that the minutes figure was built from.

Input (data/raw/fplreview/<season>/GW<nn>/fplreview_projections.json, never edited; a recapture overwrites it):
    players[].fixtures[<gw>]   one object per fixture (empty list = blank gameweek), with
        xMins                  expected minutes on FPL Review's 95-minute clock (rescaled later, §176-§177)
        ava                    chance the player is available (not injured or banned)
        min_dist               full / suboff / subon / unused, each {per: probability, min: average minutes};
                               the four add up to 1 and reproduce xMins, and "unused" includes being unavailable
        pk_share               share of the team's penalties while he is on the pitch (sums above 1, §183)
        likelihood             FPL Review's chance the fixture is played in that gameweek (below 1 for a match it
                               thinks may be moved)

Every fixture FPL Review lists is kept with its likelihood, including matches it thinks may move into a gameweek
(possible doubles). Round figures are weighted by it: minutes.csv holds the sum of likelihood x xMins and
penalty_share.csv the likelihood-weighted mean share. The breakdown keeps each fixture unweighted with its
Likelihood, and build_fixture_slate.py turns it into the forecast's fixtures (user decision, 2026-12-21; §317, §318).

Outputs:
    manual/minutes.csv                    Pos, ID, Name, BV, SV, Team, <gw>_xMins: as FPL Review's download, xMins
                                          x likelihood summed over a gameweek's fixtures, rounded half up
    manual/penalty_share.csv              Player, Team, Price, GW1..GW<HORIZON>: as clean_penalty_share_paste.py,
                                          shares to two decimals (the page's percentages), 0 in a blank gameweek
    sourced/fplreview_minutes_breakdown.csv   one row per player and fixture, full precision, with Likelihood; read by
                                          build_fixture_slate, build_minutes_probabilities and the Solver's cover
    sourced/fplreview_capture_status.json what was written from which capture

SV is written equal to BV: the download's sell value differs only for the user's own players, and nothing reads it.

Halts (exit 1) on a capture that fails its checks, covers other gameweeks than the forecast, or is older than a
minutes.csv that says something else (a hand download made after the capture; --force overrides). With no capture
for the coming gameweek it keeps minutes.csv and penalty_share.csv as they are when they already start there, so a
hand download still works.

Run locally:
    python -m fpl_model.fplreview.clean_fplreview_capture [--gameweek N] [--force]
"""
import argparse
import json
import math
import sys
from datetime import UTC, datetime

import pandas as pd

from fpl_model import paths
from fpl_model.atomic_write import to_csv_atomic
from fpl_model.forecast_horizon import GAMEWEEKS, HORIZON
from fpl_model.league_rates import current_season
from fpl_model.team_ratings.get_next_round import get_next_round

DATA = paths.CURRENT
RAW = paths.RAW / "fplreview"
SOURCE_NAME = "fplreview_projections.json"
MINUTES_FILE = "minutes.csv"
PENALTY_FILE = "penalty_share.csv"
BREAKDOWN_FILE = "fplreview_minutes_breakdown.csv"
STATUS_FILE = "fplreview_capture_status.json"

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
OUTCOMES = ("full", "suboff", "subon", "unused")
# The checks a whole capture must pass. FPL Review rounds the probabilities to four decimals and xMins to two, so the
# tolerances sit just above that rounding.
PROBABILITY_TOLERANCE = 0.002
XMINS_TOLERANCE = 0.1
MIN_PLAYERS = 550
TEAMS = 20


def folder_for(season, gameweek):
    folder = RAW / str(season) / f"GW{gameweek:02d}"
    return folder if folder.is_dir() else RAW / str(season) / f"GW{gameweek}"


def load_capture(path):
    capture = json.loads(path.read_text(encoding="utf-8"))
    for key in ("captured_utc", "gameweeks", "players"):
        if key not in capture:
            raise ValueError(f"{path.name} lacks '{key}': recapture with the routine in FPLREVIEW.md")
    return capture


def real_players(capture):
    """The planner's players without its "Empty" placeholders (negative IDs)."""
    return [p for p in capture["players"] if p["id"] > 0]


def round_half_up(x):
    return int(math.floor(x + 0.5))


def fixtures(player, gameweek):
    """Return the player's fixtures in a gameweek, as FPL Review lists them."""
    return player.get("fixtures", {}).get(str(gameweek), [])


def likelihood(fixture):
    """Return FPL Review's chance the fixture is played in its gameweek (1 when the field is absent)."""
    return float(fixture.get("likelihood", 1))


def possible_fixtures(players, window):
    """Return the fixtures listed with a likelihood below 1, as (team, gameweek, opponent, home, likelihood)."""
    return sorted({(p["team_short"], g, e.get("opponent"), bool(e.get("isHome")), likelihood(e))
                   for p in players for g in window for e in fixtures(p, g) if likelihood(e) < 1})


def check_capture(players, window):
    """Problems that make the capture unusable, as text; empty when it passes."""
    problems = []
    if len(players) < MIN_PLAYERS:
        problems.append(f"only {len(players)} players (expected at least {MIN_PLAYERS})")
    teams = {p["team_short"] for p in players}
    if len(teams) != TEAMS:
        problems.append(f"{len(teams)} teams, not {TEAMS}: {sorted(teams)}")
    ids = [p["id"] for p in players]
    if len(ids) != len(set(ids)):
        problems.append("duplicate player IDs")
    unknown = sorted({p["element_type"] for p in players} - set(POSITIONS))
    if unknown:
        problems.append(f"unknown element types {unknown}")
    covered = {int(g) for p in players for g in p.get("fixtures", {})}
    missing = [g for g in window if g not in covered]
    if missing:
        problems.append(f"no gameweek {missing} in the capture (it covers {min(covered, default=None)}-{max(covered, default=None)})")
    bad = []
    for p in players:
        for g in window:
            for e in fixtures(p, g):
                dist = e.get("min_dist")
                if not dist or any(o not in dist for o in OUTCOMES):
                    bad.append((p["web_name"], g, "no min_dist"))
                    continue
                total = sum(dist[o]["per"] for o in OUTCOMES)
                xmins = sum(dist[o]["per"] * dist[o]["min"] for o in OUTCOMES)
                if abs(total - 1) > PROBABILITY_TOLERANCE:
                    bad.append((p["web_name"], g, f"probabilities sum to {total:.4f}"))
                elif abs(xmins - e["xMins"]) > XMINS_TOLERANCE:
                    bad.append((p["web_name"], g, f"breakdown gives {xmins:.2f} minutes, xMins {e['xMins']}"))
                elif not 0 <= e["ava"] <= 1 or not 0 <= e["pk_share"] <= 1:
                    bad.append((p["web_name"], g, f"availability {e['ava']} or penalty share {e['pk_share']} out of range"))
    if bad:
        problems.append(f"{len(bad)} fixtures fail the breakdown checks, e.g. {bad[:3]}")
    return problems


def build_minutes(players, window):
    rows = []
    for p in sorted(players, key=lambda p: p["id"]):
        price = round(p["now_cost"] / 10, 1)
        row = {"Pos": POSITIONS[p["element_type"]], "ID": p["id"], "Name": p["web_name"], "BV": price, "SV": price,
               "Team": p["team_short"]}
        row.update({f"{g}_xMins": round_half_up(sum(likelihood(e) * e["xMins"] for e in fixtures(p, g))) for g in window})
        rows.append(row)
    return pd.DataFrame(rows)


def build_penalty_share(players, window):
    """Relative labels GW1..GW<HORIZON> (GW1 = the coming gameweek), as clean_penalty_share_paste.py writes them.

    A gameweek's share is the likelihood-weighted mean over its fixtures, 0 in a blank gameweek.
    """
    rows = []
    for p in sorted(players, key=lambda p: p["id"]):
        row = {"Player": p["web_name"], "Team": p["team_short"], "Price": round(p["now_cost"] / 10, 1)}
        for label, g in zip(GAMEWEEKS, window, strict=True):
            listed = fixtures(p, g)
            weight = sum(likelihood(e) for e in listed)
            row[f"GW{label}"] = round(sum(likelihood(e) * e["pk_share"] for e in listed) / weight, 2) if weight else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def build_breakdown(players, window):
    rows = []
    for p in sorted(players, key=lambda p: p["id"]):
        for g in window:
            for slot, e in enumerate(fixtures(p, g), start=1):
                dist = e["min_dist"]
                rows.append({
                    "ID": p["id"], "Name": p["web_name"], "Team": p["team_short"], "Pos": POSITIONS[p["element_type"]],
                    "Gameweek": g, "Fixture": slot, "Opponent": e.get("opponent"), "Home": bool(e.get("isHome")),
                    "Likelihood": likelihood(e),
                    "xMins": e["xMins"], "Availability": e["ava"],
                    "P_Full": dist["full"]["per"], "Min_Full": dist["full"]["min"],
                    "P_SubOff": dist["suboff"]["per"], "Min_SubOff": dist["suboff"]["min"],
                    "P_SubOn": dist["subon"]["per"], "Min_SubOn": dist["subon"]["min"],
                    "P_Unused": dist["unused"]["per"], "PK_Share": e["pk_share"]})
    return pd.DataFrame(rows)


def minutes_start(data):
    """The first gameweek minutes.csv covers, or None without one."""
    path = paths.current_file(MINUTES_FILE, root=data)
    if not path.is_file():
        return None
    rounds = [int(c.split("_")[0]) for c in pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns if c.endswith("_xMins")]
    return min(rounds) if rounds else None


def newer_hand_download(data, captured, minutes):
    """True when minutes.csv was saved after the capture and says something else: overwriting it would lose news."""
    path = paths.current_file(MINUTES_FILE, root=data)
    if not path.is_file():
        return False
    saved = datetime.fromtimestamp(path.stat().st_mtime, UTC)
    if saved <= captured:
        return False
    existing = pd.read_csv(path, encoding="utf-8-sig")
    return not (list(existing.columns) == list(minutes.columns) and existing.equals(minutes))


def run(first_gameweek, season, data=None, force=False):
    """Clean the capture for first_gameweek; returns the status written (also when nothing was captured)."""
    data = data or DATA
    window = list(range(first_gameweek, first_gameweek + HORIZON))
    source = folder_for(season, first_gameweek) / SOURCE_NAME
    status = {"first_gameweek": first_gameweek, "source": str(source.relative_to(paths.ROOT)) if source.is_relative_to(paths.ROOT) else str(source),
              "checked_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    if not source.is_file():
        start = minutes_start(data)
        if start != first_gameweek:
            raise SystemExit(f"No FPL Review capture for GW{first_gameweek} ({source}) and minutes.csv starts at "
                             f"GW{start}. Capture it (fpl_model/fplreview/FPLREVIEW.md) or download minutes.csv and "
                             f"the penalty share by hand.")
        status.update({"used_capture": False, "note": "no capture: minutes.csv and penalty_share.csv kept as they are"})
        print(f"No FPL Review capture for GW{first_gameweek}; keeping minutes.csv and penalty_share.csv as they are "
              f"(they start at GW{start}).")
        return status
    capture = load_capture(source)
    players = real_players(capture)
    captured = datetime.fromisoformat(capture["captured_utc"].replace("Z", "+00:00"))
    if min(capture["gameweeks"]) != first_gameweek:
        raise SystemExit(f"The capture starts at GW{min(capture['gameweeks'])}, the forecast at GW{first_gameweek}: "
                         f"recapture FPL Review.")
    problems = check_capture(players, window)
    if problems:
        raise SystemExit("FPL Review capture failed its checks:\n  " + "\n  ".join(problems))
    possible = possible_fixtures(players, window)
    for team, g, opponent, home, chance in possible:
        if home:
            print(f"Possible fixture: {team} v {opponent} in GW{g}, likelihood {chance}.")
    minutes = build_minutes(players, window)
    if newer_hand_download(data, captured, minutes) and not force:
        raise SystemExit(f"minutes.csv was saved after the capture ({capture['captured_utc']}) and differs from it: "
                         f"recapture FPL Review, or rerun with --force to replace the hand download.")
    penalty = build_penalty_share(players, window)
    breakdown = build_breakdown(players, window)
    for frame, name in ((minutes, MINUTES_FILE), (penalty, PENALTY_FILE), (breakdown, BREAKDOWN_FILE)):
        to_csv_atomic(frame, paths.current_file(name, root=data), index=False, encoding="utf-8-sig")
    fringe = breakdown["Availability"].between(0, 1, inclusive="neither")
    status.update({"used_capture": True, "captured_utc": capture["captured_utc"], "players": len(players),
                   "gameweeks": window, "fixtures": len(breakdown), "doubtful_fixtures": int(fringe.sum()),
                   "unavailable_fixtures": int(breakdown["Availability"].eq(0).sum()),
                   "fixtures_below_certain": [list(d) for d in possible if d[3]],
                   "written": [MINUTES_FILE, PENALTY_FILE, BREAKDOWN_FILE]})
    print(f"FPL Review capture of {capture['captured_utc']}: {len(players)} players, GW{window[0]}-GW{window[-1]}; "
          f"wrote {MINUTES_FILE}, {PENALTY_FILE}, {BREAKDOWN_FILE} ({len(breakdown)} fixtures, "
          f"{int(fringe.sum())} with availability between 0 and 1).")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gameweek", type=int, help="first gameweek of the window (default: the coming one)")
    parser.add_argument("--force", action="store_true", help="replace a minutes.csv saved after the capture")
    args = parser.parse_args(argv)
    season = current_season()
    first = args.gameweek or get_next_round(DATA, season)
    status = run(first, season, force=args.force)
    path = paths.current_file(STATUS_FILE, root=DATA)
    path.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
