"""python -m pytest fpl_model/team_ratings/test_get_next_round.py"""
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

from fpl_model.team_ratings.get_next_round import first_unplayed_round, get_next_round, now_utc, unplayed_before

FIXTURES = [(2026, 1, "A", "B"), (2026, 1, "C", "D"), (2026, 2, "A", "C"), (2026, 2, "B", "D"),
            (2026, 3, "A", "D"), (2026, 3, "B", "C")]


DEADLINES = {1: "2026-08-21T17:30:00Z", 2: "2026-08-28T17:30:00Z", 3: "2026-09-04T17:30:00Z"}


def write(d, played, fixtures, deadlines):
    pd.DataFrame(fixtures, columns=["Season", "Round", "Home", "Away"]).to_csv(Path(d) / "fixtures.csv", index=False)
    pd.DataFrame([(2026, h, a) for h, a in played], columns=["Season", "Home", "Away"]).to_csv(
        Path(d) / "match_results.csv", index=False)
    if deadlines is not None:
        pd.DataFrame(list(deadlines.items()), columns=["Gameweek", "Deadline_UTC"]).to_csv(
            Path(d) / "gameweek_deadlines.csv", index=False)


def next_round(played, fixtures=FIXTURES, deadlines=None, now=None):
    with tempfile.TemporaryDirectory() as d:
        write(d, played, fixtures, deadlines)
        return get_next_round(Path(d), 2026, now)


class NextRound(unittest.TestCase):
    def test_no_played_match(self):
        self.assertEqual(next_round([]), 1)

    def test_partly_played_round_stays_open(self):
        self.assertEqual(next_round([("A", "B")]), 1)

    def test_full_rounds(self):
        self.assertEqual(next_round([("A", "B"), ("C", "D")]), 2)

    def test_rearranged_match_is_not_skipped(self):
        self.assertEqual(next_round([("A", "B"), ("A", "C"), ("B", "D"), ("A", "D"), ("B", "C")]), 1)

    def test_season_finished(self):
        self.assertEqual(next_round([(h, a) for _, _, h, a in FIXTURES]), 4)

    def test_blank_round_holds_nothing(self):
        fixtures = [(s, None if (h, a) == ("C", "D") else r, h, a) for s, r, h, a in FIXTURES]
        self.assertEqual(next_round([("A", "B")], fixtures), 2)

    def test_trailing_space_in_fixtures(self):
        fixtures = [(s, r, h + "\n", a) for s, r, h, a in FIXTURES]
        self.assertEqual(next_round([("A", "B"), ("C", "D")], fixtures), 2)

    def test_repeated_fixture_stops(self):
        with self.assertRaises(ValueError):
            next_round([("A", "B")], FIXTURES + [(2026, 3, "A", "B")])


def at(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


class DeadlineWindow(unittest.TestCase):
    """The window starts at the first gameweek whose deadline hasn't passed (§290)."""

    def test_a_passed_deadline_moves_the_window_before_its_last_match(self):
        # GW1's deadline has passed, C v D is still to play: the window is GW2, the unplayed match is still GW1.
        self.assertEqual(next_round([("A", "B")], deadlines=DEADLINES, now=at("2026-08-23T12:00:00Z")), 2)
        with tempfile.TemporaryDirectory() as d:
            write(d, [("A", "B")], FIXTURES, DEADLINES)
            self.assertEqual(first_unplayed_round(Path(d), 2026), 1)
            self.assertEqual(unplayed_before(Path(d), 2026, 2), {"C": 1, "D": 1})

    def test_before_the_deadline_the_window_is_unchanged(self):
        self.assertEqual(next_round([("A", "B"), ("C", "D")], deadlines=DEADLINES, now=at("2026-08-25T12:00:00Z")), 2)

    def test_a_finished_gameweek_gives_the_same_round_either_way(self):
        self.assertEqual(next_round([("A", "B"), ("C", "D")], deadlines=DEADLINES, now=at("2026-08-29T12:00:00Z")), 3)

    def test_never_before_the_first_unplayed_round(self):
        self.assertEqual(next_round([("A", "B"), ("C", "D")], deadlines=DEADLINES, now=at("2026-08-01T00:00:00Z")), 2)

    def test_without_open_deadlines_the_first_unplayed_round_is_used(self):
        self.assertEqual(next_round([("A", "B")], deadlines=DEADLINES, now=at("2026-12-01T00:00:00Z")), 1)

    def test_nothing_unplayed_before_the_window_in_a_finished_gameweek(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, [("A", "B"), ("C", "D")], FIXTURES, DEADLINES)
            self.assertEqual(unplayed_before(Path(d), 2026, 2), {})

    def test_fpl_model_now_pins_the_clock(self):
        with mock.patch.dict(os.environ, {"FPL_MODEL_NOW": "2026-08-23T12:00:00Z"}):
            self.assertEqual(now_utc(), at("2026-08-23T12:00:00Z"))
            self.assertEqual(next_round([("A", "B")], deadlines=DEADLINES), 2)


if __name__ == "__main__":
    unittest.main()
