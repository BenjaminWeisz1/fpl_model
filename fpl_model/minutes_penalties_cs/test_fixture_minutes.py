"""Tests of each player's minutes per fixture, for doubles and possible doubles (§318)."""
import unittest

import pandas as pd

from fpl_model.defcon_scaling import MINUTE_COLUMNS
from fpl_model.minutes_penalties_cs.build_minutes_probabilities import NAME_COL, fixture_minutes

CODES = {"Man City": "MCI", "Spurs": "TOT", "Man Utd": "MUN"}
SLATE = pd.DataFrame([
    {"MatchID": 1, "Round": 25, "Home": "Man City", "Away": "Spurs", "Likelihood": 1.0, "Scheduled": True},
    {"MatchID": 2, "Round": 25, "Home": "Man City", "Away": "Man Utd", "Likelihood": 0.06, "Scheduled": False},
    {"MatchID": 3, "Round": 26, "Home": "Spurs", "Away": "Man Utd", "Likelihood": 1.0, "Scheduled": True},
])
MINUTES = pd.DataFrame([
    {NAME_COL: "Haaland", "Pos": "FWD", "Team": "MCI", "ID": 411, "25_xMins": 88, "26_xMins": 0},
    {NAME_COL: "Son", "Pos": "MID", "Team": "TOT", "ID": 7, "25_xMins": 80, "26_xMins": 70},
])


class FixtureMinutes(unittest.TestCase):
    def test_capture_gives_each_fixture_its_own_unweighted_minutes(self):
        breakdown = pd.DataFrame([
            {"ID": 411, "Gameweek": 25, "Opponent": "TOT", "Home": True, "xMins": 83.4},
            {"ID": 411, "Gameweek": 25, "Opponent": "MUN", "Home": True, "xMins": 81.5},
            {"ID": 7, "Gameweek": 25, "Opponent": "MCI", "Home": False, "xMins": 80.0},
            {"ID": 7, "Gameweek": 26, "Opponent": "MUN", "Home": True, "xMins": 70.0},
        ]).assign(P_Full=.4, P_SubOff=.4, Min_SubOff=72.0, P_SubOn=.1, Min_SubOn=20.0)
        out = fixture_minutes(MINUTES, SLATE, CODES, [25, 26], breakdown).set_index(["Player", "MatchID"])
        self.assertEqual(out.loc[("Haaland", 1), "xMins"], 83)
        self.assertEqual(out.loc[("Haaland", 2), "xMins"], 82)  # Half up, as minutes.csv.
        self.assertEqual(out.loc[("Haaland", 2), "Likelihood"], 0.06)
        self.assertEqual(out.loc[("Son", 3), "xMins"], 70)
        self.assertEqual(out.loc[("Son", 3), MINUTE_COLUMNS].tolist(), [.4, .4, 72.0, .1, 20.0])
        self.assertEqual(len(out), 4)  # Haaland has no fixture in round 26: a blank.

    def test_without_a_capture_a_double_shares_the_round_figure(self):
        out = fixture_minutes(MINUTES, SLATE, CODES, [25, 26]).set_index(["Player", "MatchID"])
        self.assertEqual(out.loc[("Haaland", 1), "xMins"], 44)
        self.assertEqual(out.loc[("Haaland", 2), "xMins"], 44)
        self.assertEqual(out.loc[("Son", 1), "xMins"], 80)
        self.assertTrue(out[MINUTE_COLUMNS].isna().all(axis=None))


if __name__ == "__main__":
    unittest.main()
