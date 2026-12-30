import unittest
from unittest import mock

import numpy as np
import pandas as pd

from fpl_model import defcon_scaling as scaling

ROW = {"Pos": "M", "Defcon_Mu90": 9.0, "Threshold": 12, "xMins": 60.0, "P1": 0.8, "P60": 0.6,
       "Full": 0.0, "Taken_Off": 0.0, "Off_Minute": 0.0, "Brought_On": 0.0, "On_Minutes": 0.0}


def rows(*changes):
    return pd.DataFrame([{**ROW, **c} for c in changes])


@mock.patch.object(scaling, "minute_bands", lambda: (85.0, 20.0))
class HitChanceTests(unittest.TestCase):
    def test_full_match_is_the_90_minute_chance(self):
        self.assertAlmostEqual(scaling.hit_chance(rows({"Full": 1.0}))[0], float(scaling.prob_at_minutes(9.0, 90, 12)))

    def test_all_or_nothing_beats_a_sure_part(self):
        either = scaling.hit_chance(rows({"Full": 0.5}))[0]
        self.assertGreater(either, float(scaling.prob_at_minutes(9.0, 45, 12)))

    def test_taken_off_lies_around_its_minute(self):
        off = scaling.hit_chance(rows({"Taken_Off": 1.0, "Off_Minute": 70.0}))[0]
        self.assertTrue(scaling.prob_at_minutes(9.0, 60, 12) < off < scaling.prob_at_minutes(9.0, 80, 12))

    def test_not_expected_to_play_is_zero(self):
        self.assertEqual(scaling.hit_chance(rows({}))[0], 0.0)

    def test_without_a_capture_uses_p1_and_p60(self):
        blank = dict.fromkeys(scaling.MINUTE_COLUMNS, np.nan)
        want = .6 * scaling.prob_at_minutes(9.0, 90, 12) + .2 * scaling.prob_at_minutes(9.0, 20, 12)   # (60 - .2 x 20) / .6 > 90
        self.assertAlmostEqual(scaling.hit_chance(rows(blank))[0], float(want))
        older = rows(blank).drop(columns=scaling.MINUTE_COLUMNS)   # outputs made before the columns existed
        self.assertAlmostEqual(scaling.hit_chance(older)[0], float(want))

    def test_mixed_rows_keep_their_places(self):
        blank = dict.fromkeys(scaling.MINUTE_COLUMNS, np.nan)
        both = scaling.hit_chance(rows({"Full": 1.0}, blank))
        self.assertAlmostEqual(both[0], scaling.hit_chance(rows({"Full": 1.0}))[0])
        self.assertAlmostEqual(both[1], scaling.hit_chance(rows(blank))[0])

    def test_mean_at_chance_undoes_the_tail(self):
        self.assertAlmostEqual(float(scaling.mean_at_chance(scaling.nb_sf(7.3, 9), 10)), 7.3, places=4)
        self.assertEqual(float(scaling.mean_at_chance(0.0, 10)), 0.0)


if __name__ == "__main__":
    unittest.main()
