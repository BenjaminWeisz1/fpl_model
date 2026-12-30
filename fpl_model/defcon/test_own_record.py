import unittest

import numpy as np
import pandas as pd

from fpl_model.defcon.own_record import mixed_mean, own_averages, role_of
from fpl_model.defcon_scaling import points_mu90


def match(player, season, minutes, count, position="M", slot="DM"):
    return {"Player": player, "Season": season, "Minutes": minutes, "Defensive_Contribution": count, "Position": position, "Slot": slot}


class OwnRecordTests(unittest.TestCase):
    def setUp(self):
        self.matches = pd.DataFrame([
            match("Old", 2024, 90, np.nan),                                  # before last season: his slot only
            match("A", 2025, 90, 10), match("B", 2025, 90, 6), match("W", 2025, 90, 4, slot="LW"),
            match("A", 2026, 90, 14), match("A", 2026, 30, 9),               # a cameo doesn't count
        ])

    def test_average_weights_seasons_and_role(self):
        own = own_averages(self.matches, ["A", "New", "Old", "W"], "M", 2026)
        # Role average last season: central (10 + 6) / 2 = 8, wide 4.
        self.assertAlmostEqual(own["A"], (14 + .5 * 10 + 4 * 8) / (1 + .5 + 4))
        self.assertAlmostEqual(own["New"], 4)
        self.assertAlmostEqual(own["Old"], 8)
        self.assertAlmostEqual(own["W"], 4)

    def test_no_matches_last_season_raises(self):
        with self.assertRaises(ValueError):
            own_averages(self.matches, ["A"], "D", 2026)

    def test_mix(self):
        # Half of each, his own average moved by the model's fixture effect.
        self.assertAlmostEqual(float(mixed_mean(6.0, 5.0, 10.0, "M")), .5 * 6 + .5 * 10 * 1.2)
        # A defender's own average, in FPL's count, comes back after the points factor.
        self.assertAlmostEqual(float(points_mu90(mixed_mean(5.0, 5.0, float(points_mu90(5.0, "D")), "D"), "D")), float(points_mu90(5.0, "D")))
        self.assertAlmostEqual(float(mixed_mean(0.0, 0.0, 8.0, "M")), 4.0)

    def test_forward_keeps_the_model_unless_it_has_no_mean(self):
        self.assertEqual(mixed_mean([3.0, 0.0], [3.0, 0.0], [5.0, 4.5], "F").tolist(), [3.0, 4.5])

    def test_role(self):
        self.assertEqual([role_of("CB,FB", "D"), role_of("LB", "D"), role_of(np.nan, "D"), role_of("CM", "M"), role_of("LW", "M")],
                         ["CB", "FB", "CB", "DM", "AM"])


if __name__ == "__main__":
    unittest.main()
