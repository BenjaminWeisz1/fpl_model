"""Tests of the clean-sheet chance of players taken off after 60 minutes."""
import numpy as np
import pytest

from fpl_model.clean_sheet_exposure import GOAL_SHARE, clean_sheet_given_60, off_after_60


def test_only_midfielders_gain_from_going_off():
    chance = clean_sheet_given_60([.3, .3, .3, .3], [.5, .5, .5, 0], ["G", "D", "M", "M"])
    assert chance[[0, 1, 3]] == pytest.approx([.3, .3, .3])
    assert chance[2] == pytest.approx(.5 * .3 + .5 * .3 ** GOAL_SHARE)
    assert .3 < chance[2] < 1


def test_off_after_60_is_a_chance_and_rises_with_the_minute():
    off = off_after_60([.4, .4, .4, 1, 0], [.4, .4, 0, 0, 0], [72, 50, 0, 0, 0])
    assert off[0] > off[1] > 0
    assert off[2:] == pytest.approx([0, 0, 0])  # never taken off; always full; not playing
    assert np.all((off >= 0) & (off < .5))
