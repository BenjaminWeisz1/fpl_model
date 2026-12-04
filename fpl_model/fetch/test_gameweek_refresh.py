"""Refresh of provisional gameweeks (CHANGELOG §266): fetch_gameweek_stats and fetch_fixtures_results."""
import pandas as pd

from fpl_model.fetch import fetch_fixtures_results as ffr
from fpl_model.fetch import fetch_gameweek_stats as fgs

S = fgs.CURRENT_SEASON


def stats_frame():
    rows = [
        {"MatchID": 1, "Season": S, "Player": "A One", "Team": "X", "Opponent": "Y", "Venue": "Home",
         "Position": "DC", "Defensive_Contribution": 9, "Bonus": 0, "BPS": 20, "xG": 0.1, "Data_Source": "FPL_API"},
        {"MatchID": 2, "Season": S, "Player": "B Two", "Team": "X", "Opponent": "Y", "Venue": "Home",
         "Position": "FW", "Defensive_Contribution": 1, "Bonus": 0, "BPS": 30, "xG": 0.6, "Data_Source": "FPL_API"},
        {"MatchID": 3, "Season": S, "Player": "C Three", "Team": "X", "Opponent": "Z", "Venue": "Away",
         "Position": "FW", "Defensive_Contribution": 2, "Bonus": 3, "BPS": 40, "xG": 0.9, "Data_Source": "FPL_API"},
    ]
    frame = pd.DataFrame(rows)
    for c in fgs.REFRESH_COLUMNS:
        if c not in frame:
            frame[c] = 0
    return frame


def fresh(player, **values):
    row = {"Season": S, "Player": player, "Team": "X", "Opponent": "Y", "Venue": "Home"}
    row.update({c: 0 for c in fgs.REFRESH_COLUMNS})
    row.update(values)
    return row


SIDES = {(S, "X", "Y", "Home")}


def test_refresh_overwrites_values_and_keeps_identity():
    existing = stats_frame()
    out, changes, appeared, vanished = fgs.apply_refresh(
        existing, [fresh("A One", Defensive_Contribution=10, BPS=20, xG=0.1),
                   fresh("B Two", Defensive_Contribution=1, Bonus=2, BPS=30, xG=0.6)], SIDES)
    a = out[out["Player"] == "A One"].iloc[0]
    assert a["Defensive_Contribution"] == 10 and a["MatchID"] == 1 and a["Position"] == "DC"
    assert out[out["Player"] == "B Two"].iloc[0]["Bonus"] == 2
    assert {(k[1], c) for k, c, _, _ in changes} == {("A One", "Defensive_Contribution"), ("B Two", "Bonus")}
    assert appeared == [] and vanished == []
    assert len(out) == len(existing)


def test_refresh_leaves_other_fixtures_alone():
    out, _, _, _ = fgs.apply_refresh(stats_frame(), [fresh("A One", Defensive_Contribution=12)], SIDES)
    c = out[out["Player"] == "C Three"].iloc[0]
    assert c["Bonus"] == 3 and c["Defensive_Contribution"] == 2


def test_refresh_reports_new_and_vanished_appearances():
    _, _, appeared, vanished = fgs.apply_refresh(
        stats_frame(), [fresh("A One", Defensive_Contribution=9, BPS=20, xG=0.1), fresh("D Four")], SIDES)
    assert [r["Player"] for r in appeared] == ["D Four"]
    assert vanished == [(S, "B Two", "X", "Y", "Home")]


def test_gameweek_stays_provisional_until_checked():
    assert fgs.still_provisional(set(), {12}, {12: False}) == {12}
    assert fgs.still_provisional({12}, {12}, {12: True}) == set()
    assert fgs.still_provisional({11}, {12}, {11: True, 12: True}) == set()
    # listed but not re-pulled this run (e.g. no fixtures): stays until a refresh after FPL checks it
    assert fgs.still_provisional({12}, set(), {12: False}) == {12}


def test_provisional_state_round_trip(tmp_path):
    path = tmp_path / "state.json"
    assert fgs.load_provisional(path) == set()
    fgs.save_provisional({12, 11}, path)
    assert fgs.load_provisional(path) == {11, 12}
    assert fgs.load_provisional(path, season=S + 1) == set()


def results_frame():
    return pd.DataFrame([
        {"Season": S, "Home": "X", "Away": "Y", "Home_Goals": 1, "Away_Goals": 0,
         "Home_NPxG_Adj": 0.7, "Away_NPxG_Adj": 0.0, "Home_PKatt": 0, "Away_PKatt": 0},
        {"Season": S, "Home": "Z", "Away": "X", "Home_Goals": 0, "Away_Goals": 2,
         "Home_NPxG_Adj": 0.5, "Away_NPxG_Adj": 0.9, "Home_PKatt": 0, "Away_PKatt": 0},
    ])


TEAMS = {1: "X", 2: "Y", 3: "Z"}
FIXTURES = [{"team_h": 1, "team_a": 2, "team_h_score": 1, "team_a_score": 0},
            {"team_h": 3, "team_a": 1, "team_h_score": 0, "team_a_score": 2}]


def test_results_follow_refreshed_player_xg():
    stats = stats_frame()
    stats.loc[stats["Player"] == "A One", "xG"] = 0.3  # corrected 0.1 -> 0.3: team xG 0.7 -> 0.9
    out, changes = ffr.refresh_existing(results_frame(), FIXTURES, TEAMS, stats, set())
    assert abs(out.at[0, "Home_NPxG_Adj"] - 0.9) < 1e-9
    assert ("X", "Y", "Home_NPxG_Adj", 0.7, 0.9) in changes
    assert out.at[0, "Away_NPxG_Adj"] == 0.0  # Y has no player rows: left as is


def test_results_leave_red_card_matches_to_red_card_adjust():
    stats = stats_frame()
    stats.loc[stats["Player"] == "A One", "xG"] = 0.3
    out, changes = ffr.refresh_existing(results_frame(), FIXTURES, TEAMS, stats, {(S, "X", "Y")})
    assert out.at[0, "Home_NPxG_Adj"] == 0.7 and changes == []


def test_results_unchanged_when_nothing_moved():
    out, changes = ffr.refresh_existing(results_frame(), FIXTURES, TEAMS, stats_frame(), set())
    assert changes == []
    pd.testing.assert_frame_equal(out, results_frame())
