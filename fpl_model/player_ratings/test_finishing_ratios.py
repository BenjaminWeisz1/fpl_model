"""Tests of the career finishing ratio in build_player_ratings.py."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fpl_model.player_ratings.build_player_ratings")
from fpl_model.player_ratings import build_player_ratings as b  # noqa: E402


def matches(player, slot, goals, npxg, minutes=90, pk=0):
    return {"Player": player, "_MatchPos": slot, "Goals": goals, "PK": pk, "npxG": npxg, "Minutes": minutes}


STATS = pd.DataFrame([matches("back", "CB", 8, 10), matches("mixed", "CB", 0, 0), matches("mixed", "LB", 0, 0),
                      matches("forward", "FW", 12, 10, pk=2), matches("keeper", "GK", 0, 0)])
NOW = pd.DataFrame({"Player": ["back", "mixed", "forward", "keeper", "new back", "new forward"],
                    "Pos": ["D", "D", "F", "G", "D", "F"]})
LISTED = {"new back": (np.array([2020]), np.array(["CB"], dtype=object))}
AVERAGE = (8 + 30) / (10 + 30)


def test_centre_backs_shrink_to_their_own_average(monkeypatch):
    monkeypatch.setattr(b, "FINISHING", "cb")
    monkeypatch.setattr(b, "current_season", lambda: 2026)      # the real one reads data/, which CI does not have
    r = b.finishing_ratios(STATS, NOW, LISTED)
    assert r["back"] == pytest.approx((8 + 55 * AVERAGE) / 65)
    assert r["mixed"] == pytest.approx((1 + AVERAGE) / 2)       # half his minutes at centre-back
    assert r["forward"] == pytest.approx(1.0)                   # penalties left out
    assert r["keeper"] == 1.0
    assert r["new back"] == pytest.approx(AVERAGE)
    assert r["new forward"] == 1.0


def test_revert_switch_is_the_old_formula(monkeypatch):
    monkeypatch.setattr(b, "FINISHING", "one")
    r = b.finishing_ratios(STATS, NOW, LISTED)
    assert r["back"] == pytest.approx(38 / 40)
    assert "new back" not in r                                  # the caller uses 1
