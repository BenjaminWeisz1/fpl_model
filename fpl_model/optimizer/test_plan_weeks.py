"""Tests for run_optimizer's plan weeks: FPL's next gameweek onwards, cut to the weeks the projections cover, so the
Solver keeps working between a deadline and the next part 2 (no network):
python -m unittest fpl_model/optimizer/test_plan_weeks.py"""
import tempfile
import unittest
from pathlib import Path

from fpl_model import paths
from fpl_model.optimizer import run_optimizer


def fpl(next_gw):
    return {"events": [{"id": g, "is_next": g == next_gw} for g in range(1, 39)]}


class PlanWeeks(unittest.TestCase):
    def test_fresh_projections_give_the_full_horizon(self):
        self.assertEqual(run_optimizer.plan_weeks(fpl(15), covered=range(15, 25)), list(range(15, 25)))

    def test_after_a_deadline_the_plan_starts_at_the_next_gameweek(self):
        self.assertEqual(run_optimizer.plan_weeks(fpl(16), covered=range(15, 25)), list(range(16, 25)))

    def test_a_shorter_horizon_is_kept(self):
        self.assertEqual(run_optimizer.plan_weeks(fpl(16), horizon=3, covered=range(15, 25)), [16, 17, 18])

    def test_the_plan_stops_at_the_first_week_not_covered(self):
        self.assertEqual(run_optimizer.plan_weeks(fpl(16), covered=[16, 17, 19, 20]), [16, 17])

    def test_the_season_end_cuts_the_plan(self):
        self.assertEqual(run_optimizer.plan_weeks(fpl(36), covered=range(30, 39)), [36, 37, 38])

    def test_projections_that_miss_the_next_gameweek_are_refused(self):
        with self.assertRaisesRegex(ValueError, "GW15-24, not FPL's next gameweek GW25: run part 2 first"):
            run_optimizer.plan_weeks(fpl(25), covered=range(15, 25))

    def test_a_horizon_outside_the_window_is_refused(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            run_optimizer.plan_weeks(fpl(16), horizon=0, covered=range(15, 25))


class ProjectedWeeks(unittest.TestCase):
    def test_weeks_are_those_both_files_cover(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            points = paths.current_file("predicted_points.csv", root=data)
            minutes = paths.current_file("minutes.csv", root=data)
            for file in (points, minutes):
                file.parent.mkdir(parents=True, exist_ok=True)
            points.write_text("Player,Team,Pos,Price," + ",".join(str(w) for w in range(15, 25)) + ",Total\n",
                              encoding="utf-8")
            minutes.write_text("ID,Name,Team,BV," + ",".join(f"{w}_xMins" for w in range(16, 26)) + "\n",
                               encoding="utf-8")
            self.assertEqual(run_optimizer.projected_weeks(data), list(range(16, 25)))
            self.assertEqual(run_optimizer.forecast_start(data), 15)


if __name__ == "__main__":
    unittest.main()
