"""research.player_ratings.group_scoring: group changes, differences between groups, Holm correction, default splits."""
import numpy as np
import pandas as pd
import pytest

from research.player_ratings import group_scoring as gs


def _errors(n_players=300, rows_each=20, seed=0):
    rng = np.random.default_rng(seed)
    players = np.repeat([f"p{i}" for i in range(n_players)], rows_each)
    err = rng.gamma(0.5, 0.05, size=len(players))
    return players, err


def test_identical_arms_change_nothing():
    players, err = _errors()
    labels = np.where(np.arange(len(players)) % 2 == 0, "a", "b").astype(object)
    rows = gs.score_by_group(err, err.copy(), players, labels, n_boot=200)
    for r in rows:
        assert r["change_pct"] == 0 and r["ci95_pct"] == [0, 0] and r["diff_v_rest_pct"] == 0


def test_opposite_effects_hidden_overall_are_found():
    players, err = _errors()
    group = np.where(np.char.startswith(players.astype(str), "p1"), "a", "b").astype(object)
    share_a = err[group == "a"].sum() / err.sum()
    # Group a 10% better, group b worse by enough to leave the total unchanged.
    arm = np.where(group == "a", err * 0.90, err * (1 + 0.10 * share_a / (1 - share_a)))
    assert arm.sum() == pytest.approx(err.sum())
    rows = {r["group"]: r for r in gs.score_by_group(err, arm, players, group, n_boot=500)}
    assert rows["a"]["change_pct"] == pytest.approx(-10.0, abs=1e-6)
    assert rows["b"]["change_pct"] > 0
    assert rows["a"]["diff_ci95_pct"][1] < 0 < rows["b"]["diff_ci95_pct"][0]
    assert rows["a"]["p_diff"] < 0.01


def test_rows_without_a_label_are_left_out():
    players, err = _errors(n_players=50)
    labels = np.array([None] * len(players), dtype=object)
    labels[: len(players) // 2] = "a"
    rows = gs.score_by_group(err, err * 1.1, players, labels, n_boot=100)
    assert [r["group"] for r in rows] == ["a"] and rows[0]["rows"] == len(players) // 2
    assert rows[0]["diff_v_rest_pct"] is None and rows[0]["p_diff"] is None


def test_holm():
    adj = gs.holm([0.01, 0.04, 0.03, 0.20])
    # Sorted 0.01, 0.03, 0.04, 0.20 -> x4, x3, x2, x1, kept non-decreasing.
    assert list(np.round(adj, 4)) == [0.04, 0.09, 0.09, 0.2]


def test_default_splits():
    log = pd.DataFrame({
        "Player": ["old", "old", "new", "new", "new", "new"],
        "Season": [2017, 2023, 2020, 2021, 2022, 2025],
        "Data_Source": ["fbref", "fbref", "fbref", "fbref", "fbref", "FPL_API"],
    })
    transfers = pd.DataFrame({"Player": ["old", "new", "new"], "Season": [2017, 2020, 2022],
                              "Pos": ["CB", "W,FW", "GK"]})
    assert list(gs.era_groups(log)) == ["fbref"] * 5 + ["FPL"]
    assert list(gs.stage_groups(log)) == ["established", "established", "entrant", "entrant", "established",
                                         "established"]
    assert list(gs.position_groups(log, transfers)) == ["CB", "CB", "AW", "AW", None, None]
