"""Tests for the FotMob passing-stats stage, on made-up pages."""
import pandas as pd

from fpl_model.fetch import build_fotmob_player_stats as b


def page():
    stat = lambda **k: [{"stats": {n: {"key": n, "stat": {"value": v}} for n, v in k.items()}}]      # noqa: E731
    return {"general": {"homeTeam": {"id": 1, "name": "Arsenal"}, "awayTeam": {"id": 2, "name": "Chelsea"}},
            "content": {"playerStats": {"10": {"name": "Joe One", "teamId": 1, "stats": stat(minutes_played=90, corners=4, chances_created=2)},
                                        "11": {"name": "Unused Man", "teamId": 1, "stats": []},
                                        "20": {"name": "Sam Two", "teamId": 2, "stats": stat(minutes_played=12, accurate_crosses=1)}}}}


def test_page_rows_skip_unused_players_and_count_missing_stats_as_none():
    rows = b.page_rows(page())
    assert [(r["Player_ID_FotMob"], r["Team"], r["Venue"], r["Corners"], r["Crosses"], r["Key_Passes"]) for r in rows] == [
        (10, "Arsenal", "Home", 4., 0., 2.), (20, "Chelsea", "Away", 0., 1., 0.)]


def test_match_names_uses_each_player_once_and_checks_minutes():
    ours = pd.DataFrame({"Player": ["Joe One", "Joe One Junior", "Late Sub"], "Minutes": [90, 20, 5]})
    theirs = pd.DataFrame({"Name": ["Joe One", "Joe One Junior", "Late Sub"], "Minutes": [90, 20, 60]})
    assert b.match_names(ours, theirs) == {0: 0, 1: 1}
