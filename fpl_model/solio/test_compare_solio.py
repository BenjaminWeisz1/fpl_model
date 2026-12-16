"""Tests for the Solio comparison's derived values. Run: python -m unittest test_compare_solio (from this folder)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from fpl_model.solio import compare_solio as c


def solio_team(team="LIV", npg=1.7, assists=1.75):
    """Four players whose G/90 and A/90 follow Solio's identity; the first also takes penalties (+0.2 G/90)."""
    rows = []
    for name, mins, gs, as_, pen in (("A", 90, 0.4, 0.2, 0.2), ("B", 80, 0.3, 0.3, 0.0),
                                     ("C", 70, 0.2, 0.3, 0.0), ("D", 10, 0.1, 0.2, 0.0)):
        g90 = gs * npg * 90 / mins + pen
        a90 = as_ * assists * 90 / mins
        rows.append({"Web_Name": name, "Team_Short": team, "Solio_Mins": mins, "Solio_G90": g90 if mins >= 18 else 0.0,
                     "Solio_A90": a90 if mins >= 18 else 0.0, "Solio_Goal_Share": gs, "Solio_Assist_Share": as_,
                     "Solio_Per90_Suppressed": mins < 18, "Solio_Team_CS": 0.3})
    return pd.DataFrame(rows)


class SolioDerived(unittest.TestCase):
    def test_team_rates_ignore_the_penalty_taker(self):
        t = c.solio_team_rates(solio_team())
        self.assertAlmostEqual(t.loc["LIV", "Solio_Team_NPG"], 1.7, places=6)
        self.assertAlmostEqual(t.loc["LIV", "Solio_Team_Assists"], 1.75, places=6)
        self.assertGreater(t.loc["LIV", "Solio_Team_NPG_Max_Over"], 0.1)  # the taker sits above

    def test_goal_split_recovers_penalties(self):
        s = c.solio_split_goals(solio_team()).set_index("Web_Name")
        self.assertAlmostEqual(s.loc["A", "Solio_PenG90"], 0.2, places=6)
        self.assertAlmostEqual(s.loc["B", "Solio_PenG90"], 0.0, places=6)
        self.assertAlmostEqual(s.loc["B", "Solio_NPG90"], 0.3 * 1.7 * 90 / 80, places=6)
        self.assertTrue(pd.isna(s.loc["D", "Solio_NPG90"]))  # suppressed per-90 row stays blank


def fake_snapshot(root, usable):
    """A snapshot folder 2026/GW15/<name> whose forecast starts at GW15, with or without a usable Solio copy."""
    snap = Path(root) / "2026" / "GW15" / "x_GW15_pre_deadline_partall"
    (snap / "outputs").mkdir(parents=True)
    (snap / "solio").mkdir()
    pd.DataFrame({"Round": [15, 16]}).to_csv(snap / "outputs" / "predicted_components.csv", index=False)
    (snap / "solio" / "solio_status.json").write_text(json.dumps({"usable_for_comparison": usable, "gameweek": 15}))
    if usable:
        pd.DataFrame({"Web_Name": ["own copy"]}).to_csv(snap / "solio" / "solio_baselines.csv", index=False)
    return snap


class SolioForSnapshot(unittest.TestCase):
    def test_usable_snapshot_copy_wins(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(c.clean_solio_baselines, "build") as build:
            table, status = c.solio_for_snapshot(fake_snapshot(root, usable=True))
            build.assert_not_called()
            self.assertEqual(table["Web_Name"].tolist(), ["own copy"])

    def test_falls_back_to_the_raw_capture_for_the_first_gameweek(self):
        raw = (pd.DataFrame({"Web_Name": ["raw"]}), {"usable_for_comparison": True, "gameweek": 15})
        with tempfile.TemporaryDirectory() as root, mock.patch.object(c.clean_solio_baselines, "build", return_value=raw) as build:
            table, status = c.solio_for_snapshot(fake_snapshot(root, usable=False))
            build.assert_called_once_with(15, 2026)
            self.assertEqual(table["Web_Name"].tolist(), ["raw"])
            self.assertIn("raw capture", status["notes"][-1])

    def test_unusable_raw_capture_gives_no_table(self):
        raw = (pd.DataFrame({"Web_Name": ["late"]}), {"usable_for_comparison": False, "reasons": ["after the deadline"]})
        with tempfile.TemporaryDirectory() as root, mock.patch.object(c.clean_solio_baselines, "build", return_value=raw):
            table, status = c.solio_for_snapshot(fake_snapshot(root, usable=False))
            self.assertIsNone(table)
            self.assertFalse(status["usable_for_comparison"])


if __name__ == "__main__":
    unittest.main()
