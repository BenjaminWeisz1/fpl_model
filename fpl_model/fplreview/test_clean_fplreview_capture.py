"""Tests for the FPL Review capture cleaner."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from fpl_model.forecast_horizon import HORIZON
from fpl_model.fplreview import clean_fplreview_capture as c

TEAMS = [f"T{i:02d}" for i in range(1, 21)]
FIRST = 16


def fixture(xmins_full=0.9, ava=1.0, pk=0.0, opponent="T02", likelihood=1):
    """A fixture whose breakdown reproduces its xMins: full 95 with xmins_full, else unused."""
    dist = {"full": {"per": xmins_full, "min": 95}, "suboff": {"per": 0.0, "min": 70},
            "subon": {"per": 0.0, "min": 25}, "unused": {"per": round(1 - xmins_full, 4), "min": 0}}
    return {"opponent": opponent, "isHome": True, "xMins": round(95 * xmins_full, 2), "ava": ava, "pk_share": pk,
            "min_dist": dist, "likelihood": likelihood}


def capture(captured="2026-12-15T08:00:00Z", first=FIRST, blank_for=None, double_for=None, break_sum=False,
            possible_for=None):
    players = [{"id": -1, "code": 0, "web_name": "Empty", "team_short": "UNK", "element_type": 1, "now_cost": 0,
                "fixtures": {}}]
    pid = 0
    for team in TEAMS:
        for k in range(30):
            pid += 1
            fx = {}
            for g in range(first, first + HORIZON + 4):
                if blank_for == pid and g == first + 1:
                    fx[str(g)] = []
                elif double_for == pid and g == first:
                    fx[str(g)] = [fixture(0.5, pk=0.6), fixture(0.7, pk=0.8, opponent="T03")]
                elif possible_for == pid and g == first:
                    fx[str(g)] = [fixture(0.9), fixture(0.9, opponent="T04", likelihood=0.06)]
                else:
                    fx[str(g)] = [fixture(0.9 if k < 11 else 0.1, ava=0.75 if k == 0 else 1.0, pk=0.95 if k == 1 else 0.0)]
            if break_sum and pid == 5:
                fx[str(first)][0]["min_dist"]["unused"]["per"] = 0.5
            players.append({"id": pid, "code": 1000 + pid, "web_name": f"P{pid}", "team_short": team,
                            "element_type": 1 + k % 4, "now_cost": 45 + k, "fixtures": fx})
    gws = list(range(first, first + HORIZON + 4))
    return {"source": "test", "captured_utc": captured, "gameweeks": gws, "players": players}


class Clean(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.data = self.root / "data" / "current"
        self.data.mkdir(parents=True)  # a root other than data/current is flat (paths.current_file)
        self.raw = self.root / "data" / "raw" / "fplreview"
        self.folder = self.raw / "2026" / f"GW{FIRST}"
        self.folder.mkdir(parents=True)

    def write_capture(self, **kw):
        (self.folder / c.SOURCE_NAME).write_text(json.dumps(capture(**kw)), encoding="utf-8")

    def run_clean(self, force=False):
        with patch.object(c, "RAW", self.raw):
            return c.run(FIRST, 2026, data=self.data, force=force)

    def read(self, name):
        return pd.read_csv(self.data / name, encoding="utf-8-sig")

    def test_writes_minutes_and_penalty_share_in_the_old_format(self):
        self.write_capture(blank_for=3, double_for=4)
        status = self.run_clean()
        minutes = self.read(c.MINUTES_FILE)
        self.assertEqual(list(minutes.columns)[:6], ["Pos", "ID", "Name", "BV", "SV", "Team"])
        self.assertEqual(list(minutes.columns)[6:], [f"{g}_xMins" for g in range(FIRST, FIRST + HORIZON)])
        self.assertEqual(len(minutes), 600)  # the "Empty" placeholder is dropped
        p1 = minutes[minutes.ID == 1].iloc[0]
        self.assertEqual((p1.Pos, p1.BV, p1.SV, p1[f"{FIRST}_xMins"]), ("GKP", 4.5, 4.5, 86))  # 85.5 rounds up
        self.assertEqual(minutes.loc[minutes.ID == 3, f"{FIRST + 1}_xMins"].item(), 0)  # blank gameweek
        self.assertEqual(minutes.loc[minutes.ID == 4, f"{FIRST}_xMins"].item(), 114)  # 47.5 + 66.5 summed
        pens = self.read(c.PENALTY_FILE)
        self.assertEqual(list(pens.columns), ["Player", "Team", "Price"] + [f"GW{i}" for i in range(1, HORIZON + 1)])
        self.assertEqual(pens.loc[pens.Player == "P2", "GW1"].item(), 0.95)
        self.assertEqual(pens.loc[pens.Player == "P4", "GW1"].item(), 0.7)  # mean over a double gameweek
        self.assertEqual(pens.loc[pens.Player == "P3", "GW2"].item(), 0.0)
        breakdown = self.read(c.BREAKDOWN_FILE)
        self.assertEqual(len(breakdown), 600 * HORIZON)  # one blank (-1) and one double (+1)
        self.assertTrue(status["used_capture"])
        self.assertEqual(status["doubtful_fixtures"], 20 * HORIZON)

    def test_possible_fixture_is_kept_and_weighted_by_its_likelihood(self):
        self.write_capture(possible_for=5)  # P5 (team T01) has a 6% possible second match v T04.
        status = self.run_clean()
        minutes = self.read(c.MINUTES_FILE)
        self.assertEqual(minutes.loc[minutes.ID == 5, f"{FIRST}_xMins"].item(), 91)  # 85.5 + 0.06 x 85.5 = 90.63
        breakdown = self.read(c.BREAKDOWN_FILE)
        both = breakdown[(breakdown.ID == 5) & (breakdown.Gameweek == FIRST)]
        self.assertEqual(sorted(both.Likelihood), [0.06, 1.0])  # Each fixture unweighted, with its likelihood.
        self.assertEqual(both.xMins.tolist(), [85.5, 85.5])
        self.assertEqual(status["fixtures_below_certain"], [["T01", FIRST, "T04", True, 0.06]])

    def test_broken_breakdown_halts(self):
        self.write_capture(break_sum=True)
        with self.assertRaises(SystemExit) as stop:
            self.run_clean()
        self.assertIn("probabilities sum", str(stop.exception))

    def test_capture_for_another_gameweek_halts(self):
        self.write_capture(first=FIRST - 1)
        with self.assertRaises(SystemExit) as stop:
            self.run_clean()
        self.assertIn("recapture", str(stop.exception))

    def test_newer_different_hand_download_is_kept_unless_forced(self):
        self.write_capture(captured="2026-12-15T08:00:00Z")
        hand = self.data / c.MINUTES_FILE
        hand.write_text("Pos,ID,Name,BV,SV,Team," + ",".join(f"{g}_xMins" for g in range(FIRST, FIRST + HORIZON)) + "\n")
        later = time.mktime((2026, 12, 15, 12, 0, 0, 0, 0, 0))
        os.utime(hand, (later, later))
        with self.assertRaises(SystemExit) as stop:
            self.run_clean()
        self.assertIn("--force", str(stop.exception))
        self.run_clean(force=True)
        self.assertEqual(len(self.read(c.MINUTES_FILE)), 600)

    def test_no_capture_keeps_hand_files_that_start_at_the_gameweek(self):
        hand = self.data / c.MINUTES_FILE
        hand.write_text("Pos,ID,Name,BV,SV,Team," + ",".join(f"{g}_xMins" for g in range(FIRST, FIRST + HORIZON)) + "\n")
        status = self.run_clean()
        self.assertFalse(status["used_capture"])
        hand.write_text("Pos,ID,Name,BV,SV,Team," + ",".join(f"{g}_xMins" for g in range(FIRST - 1, FIRST - 1 + HORIZON)) + "\n")
        with self.assertRaises(SystemExit):
            self.run_clean()


if __name__ == "__main__":
    unittest.main()
