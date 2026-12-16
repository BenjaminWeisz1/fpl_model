"""Tests for the bench and captain cover terms (cover.py) and the scaled chances of 0 minutes (availability.py)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_model.optimizer import availability, cover

# A 3-5-2: keeper 1, defenders 2-4, midfielders 5-9, forwards 10-11; bench keeper 12, then 13 (M), 14 (M), 15 (D).
LINEUP = [(1, "G"), (2, "D"), (3, "D"), (4, "D"), (5, "M"), (6, "M"), (7, "M"), (8, "M"), (9, "M"), (10, "F"), (11, "F")]
BENCH = [(12, "G"), (13, "M"), (14, "M"), (15, "D")]
EVERYONE = [i for i, _ in LINEUP + BENCH]


def plays(n, out=(), maybe=None):
    """Everyone plays except `out`; `maybe` = {id: bool array}."""
    p = {i: np.ones(n, dtype=bool) for i in EVERYONE}
    for i in out:
        p[i] = np.zeros(n, dtype=bool)
    p.update(maybe or {})
    return p


class Autosubs(unittest.TestCase):
    def run_sim(self, played):
        outfield = [x for x in LINEUP if x[1] != "G"]
        return cover.simulate(1, outfield, [12, *BENCH[1:]], {}, played)

    def test_keeper_only_replaced_by_bench_keeper(self):
        on = self.run_sim(plays(1, out=[1]))
        self.assertEqual(on[0].tolist(), [True, False, False, False])

    def test_formation_skips_midfielders_for_a_missing_defender(self):
        # three defenders: losing one needs the defender in slot 3, not the midfielders in slots 1-2
        on = self.run_sim(plays(1, out=[2]))
        self.assertEqual(on[0].tolist(), [False, False, False, True])

    def test_bench_order_and_bench_players_who_did_not_play(self):
        on = self.run_sim(plays(1, out=[5, 13]))  # midfielder out, first sub didn't play: the second comes on
        self.assertEqual(on[0].tolist(), [False, False, True, False])
        on = self.run_sim(plays(1, out=[5, 6]))
        self.assertEqual(on[0].tolist(), [False, True, True, False])


class Terms(unittest.TestCase):
    def setUp(self):
        self.points = {i: 4.0 for i in EVERYONE}

    def test_nobody_blanks_no_bench_credit_but_cover_value_for_an_extra_blank(self):
        p0 = dict.fromkeys(EVERYONE, 0.0)
        weights, vice_w, cover_by_pos, vice_pts = cover.week_terms(LINEUP, BENCH, 10, 11, p0, self.points, samples=200)
        self.assertEqual(weights, {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0})
        self.assertEqual(vice_w, 0.0)
        self.assertEqual(vice_pts, 4.0)
        # a forced blank anywhere is covered by a bench player worth 4 points
        self.assertEqual(cover_by_pos, {"G": 4.0, "D": 4.0, "M": 4.0, "F": 4.0})

    def test_weights_follow_chances(self):
        p0 = dict.fromkeys(EVERYONE, 0.0)
        p0[5] = 0.5    # a midfielder blanks half the time
        p0[13] = 0.5   # the first sub plays half the time; his points if playing are 8
        points = {**self.points, 13: 4.0}
        weights, *_ = cover.week_terms(LINEUP, BENCH, 10, 11, p0, points, samples=40000)
        # slot 1 comes on when 5 blanks and 13 plays (0.25); its weight is that over 13's chance of playing (0.5)
        self.assertAlmostEqual(weights[1], 0.5, delta=0.02)
        # slot 2 comes on when 5 blanks and 13 doesn't play (0.25); 14 always plays
        self.assertAlmostEqual(weights[2], 0.25, delta=0.02)
        self.assertEqual(weights[3], 0.0)

    def test_bench_boost_week_has_no_cover(self):
        p0 = dict.fromkeys(EVERYONE, 0.3)
        weights, vice_w, cover_by_pos, _ = cover.week_terms(LINEUP + BENCH, [], 10, 11, p0, self.points)
        self.assertEqual(set(weights.values()), {0.0})
        self.assertEqual(set(cover_by_pos.values()), {0.0})
        self.assertEqual(vice_w, 0.3)

    def test_plan_terms_and_json_round_trip(self):
        rows = [{"id": i, "week": 16, "pos": {"G": "GKP", "D": "DEF", "M": "MID", "F": "FWD"}[q], "lineup": 1,
                 "bench": -1, "captain": int(i == 10), "vicecaptain": int(i == 11)} for i, q in LINEUP]
        rows += [{"id": i, "week": 16, "pos": {"G": "GKP", "D": "DEF", "M": "MID", "F": "FWD"}[q], "lineup": 0,
                  "bench": k, "captain": 0, "vicecaptain": 0} for k, (i, q) in enumerate(BENCH)]
        rows += [{"id": 99, "week": 16, "pos": "MID", "lineup": 0, "bench": -1, "captain": 0, "vicecaptain": 0}]
        picks = pd.DataFrame(rows)
        positions = {i: q for i, q in LINEUP + BENCH} | {99: "M"}
        p0 = {(i, 16): 0.1 for i in positions}
        points = {(i, 16): 4.0 for i in positions}
        terms, summary = cover.plan_terms(picks, p0, points, positions, [16])
        self.assertAlmostEqual(terms["captain_bonus"][16][99], 0.1 * 4.0)
        self.assertGreater(terms["lineup_bonus"][16][99], 0)  # a player outside the squad gets the bonus too
        self.assertEqual(summary[16]["captain"], 10)
        self.assertEqual(cover.from_json(json.loads(json.dumps(cover.to_json(terms)))), terms)


class Scaling(unittest.TestCase):
    """availability.zero_minute_probabilities on a small world: one team of regulars and a rotation player."""

    def setUp(self):
        self.data = Path(tempfile.mkdtemp())
        opponents = ["Beta", "Gamma", "Delta", "Echo", "Foxtrot"]  # a (team, opponent, venue) key is once a season
        fixtures, results = [], []
        for r, opponent in enumerate(opponents, start=1):
            home, away = ("Alpha", opponent) if r % 2 else (opponent, "Alpha")
            fixtures.append({"MatchID": r, "Season": 2026, "Round": r, "Home": home, "Away": away})
            results.append({"MatchID": r, "Season": 2026, "Home": home, "Away": away, "Home_Goals": 1, "Away_Goals": 0})
        pd.DataFrame(fixtures).to_csv(self.data / "fixtures.csv", index=False)
        pd.DataFrame(results).to_csv(self.data / "match_results.csv", index=False)
        players, stats, breakdown = [], [], []
        for pid, (name, minutes, pos) in enumerate([("Reg", 90, "MID"), ("Rot", 40, "MID"), ("Keep", 90, "GKP")], start=1):
            players.append({"Player": f"{name} Full", "Web_Name": name, "Raw_Web_Name": name, "Pos": pos[0],
                            "Team": "Alpha", "Team_Short": "ALP", "Price": 5.0, "Status": "a"})
            for f in fixtures:
                opponent = f["Away"] if f["Home"] == "Alpha" else f["Home"]
                stats.append({"Season": 2026, "Player": f"{name} Full", "Team": "Alpha", "Opponent": opponent,
                              "Venue": "Home" if f["Home"] == "Alpha" else "Away", "Minutes": minutes})
            for gw in range(6, 11):
                breakdown.append({"ID": pid, "Name": name, "Team": "ALP", "Pos": pos, "Gameweek": gw, "Fixture": 1,
                                  "P_Unused": 0.1, "Availability": 1.0})
        pd.DataFrame(players).to_csv(self.data / "players_current.csv", index=False)
        pd.DataFrame(stats).to_csv(self.data / "player_match_stats.csv", index=False)
        pd.DataFrame(breakdown).to_csv(self.data / "fplreview_minutes_breakdown.csv", index=False)
        (self.data / availability.RATES_FILE).write_text(json.dumps({"rates": {"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.4}}))

    def test_regular_scaled_from_the_third_fixture_keeper_and_group_d_not(self):
        p0, report = availability.zero_minute_probabilities(range(6, 11), self.data)
        self.assertAlmostEqual(report["factors"]["A"], 2.0)
        self.assertAlmostEqual(p0[1, 6], 0.1)    # first two fixtures as FPL Review has them
        self.assertAlmostEqual(p0[1, 7], 0.1)
        self.assertAlmostEqual(p0[1, 8], 0.2)    # from the third on, scaled to the group's history
        self.assertAlmostEqual(p0[2, 9], 0.1)    # 40 minutes a match: group D, not scaled
        self.assertAlmostEqual(p0[3, 9], 0.1)    # keepers not scaled


if __name__ == "__main__":
    unittest.main()


class CoverByModeTest(unittest.TestCase):
    """OPTIMIZER_COVER names the modes that use cover (§297): Deep by default, Fast only with 'all'."""

    def test_modes(self):
        from unittest import mock

        from fpl_model.optimizer import solve_modes
        with mock.patch.dict("os.environ", {}, clear=False) as env:
            env.pop("OPTIMIZER_COVER", None)
            self.assertTrue(solve_modes.cover_on("deep"))
            self.assertFalse(solve_modes.cover_on("fast"))
            fast_plain = solve_modes.time_limit("fast")
            env["OPTIMIZER_COVER"] = "all"
            self.assertTrue(solve_modes.cover_on("fast"))
            self.assertGreater(solve_modes.time_limit("fast"), fast_plain)
            env["OPTIMIZER_COVER"] = "off"
            self.assertFalse(solve_modes.cover_on("deep"))


class PrecomputedChancesTest(unittest.TestCase):
    """Without the breakdown (the cloud image) the chances come from the precomputed file, for the asked weeks."""

    def test_reads_file_when_no_breakdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"ID": [1, 1, 2], "Gameweek": [16, 17, 16], "P0": [0.1, 0.2, 1.0]}).to_csv(
                Path(tmp) / availability.CHANCES_FILE, index=False)
            p0, report = availability.zero_minute_probabilities([16], Path(tmp))
        self.assertEqual(p0, {(1, 16): 0.1, (2, 16): 1.0})
        self.assertEqual(report["source"], availability.CHANCES_FILE)
