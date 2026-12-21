"""Tests of the forecast's fixture list and its likelihoods (§318)."""
import unittest

import pandas as pd

from fpl_model.assemble import build_fixture_slate as b

FIXTURES = pd.DataFrame([
    {"MatchID": 11, "Season": 2026, "Round": 25, "Home": "Man City", "Away": "Spurs"},
    {"MatchID": 10, "Season": 2026, "Round": 25, "Home": "Fulham", "Away": "Arsenal"},
    {"MatchID": 12, "Season": 2026, "Round": 26, "Home": "Man Utd", "Away": "Fulham"},
    {"MatchID": 30, "Season": 2026, "Round": 30, "Home": "Man City", "Away": "Man Utd"},
    {"MatchID": 1, "Season": 2025, "Round": 25, "Home": "Man City", "Away": "Man Utd"},
])
CODES = {"MCI": "Man City", "TOT": "Spurs", "FUL": "Fulham", "ARS": "Arsenal", "MUN": "Man Utd"}


def breakdown(rows):
    """Player-fixture rows (Gameweek, Team, Opponent, Home, Likelihood), one player per side."""
    return pd.DataFrame(rows, columns=["Gameweek", "Team", "Opponent", "Home", "Likelihood"])


class Slate(unittest.TestCase):
    def test_without_a_capture_every_scheduled_fixture_is_certain_in_file_order(self):
        slate, warnings = b.build_slate(FIXTURES, 2026, [25, 26])
        self.assertEqual(slate["MatchID"].tolist(), [11, 10, 12])
        self.assertTrue((slate["Likelihood"] == 1).all() and slate["Scheduled"].all())
        self.assertEqual(warnings, [])

    def test_possible_match_is_added_and_scheduled_ones_take_fpl_reviews_likelihood(self):
        listed = b.listed_fixtures(breakdown([
            (25, "MCI", "TOT", True, 1.0), (25, "TOT", "MCI", False, 1.0),
            (25, "FUL", "ARS", True, 0.9), (25, "ARS", "FUL", False, 0.9),
            (25, "MCI", "MUN", True, 0.06), (25, "MUN", "MCI", False, 0.06),
            (26, "MUN", "FUL", True, 1.0), (26, "FUL", "MUN", False, 1.0),
        ]), CODES)
        slate, warnings = b.build_slate(FIXTURES, 2026, [25, 26], listed)
        self.assertEqual(slate["MatchID"].tolist(), [11, 10, 12, 30])  # The possible match last.
        extra = slate.iloc[3]
        self.assertEqual((extra.Round, extra.Home, extra.Away, extra.Likelihood, extra.Scheduled),
                         (25, "Man City", "Man Utd", 0.06, False))  # This season's MatchID, not 2025's.
        self.assertEqual(slate.loc[slate["MatchID"] == 10, "Likelihood"].item(), 0.9)
        self.assertEqual(warnings, [])

    def test_scheduled_fixture_fpl_review_does_not_list_stays_certain_with_a_warning(self):
        listed = b.listed_fixtures(breakdown([(25, "MCI", "TOT", True, 1.0)]), CODES)
        slate, warnings = b.build_slate(FIXTURES, 2026, [25, 26], listed)
        self.assertTrue((slate["Likelihood"] == 1).all())
        self.assertEqual(len(warnings), 2)  # Fulham v Arsenal and Man Utd v Fulham.

    def test_sides_with_different_likelihoods_stop(self):
        with self.assertRaises(ValueError):
            b.listed_fixtures(breakdown([(25, "MCI", "TOT", True, 1.0), (25, "TOT", "MCI", False, 0.5)]), CODES)


if __name__ == "__main__":
    unittest.main()
