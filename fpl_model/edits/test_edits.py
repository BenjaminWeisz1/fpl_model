"""Tests for the local site's edits: what is stored and when it resets, the steady draws, and a full recalculation."""
import numpy as np
import pytest

from fpl_model.edits import edit_store
from fpl_model.edits.steady_draws import SteadyDraws

SAKA = {"stat": "start", "id": 7, "weeks": [17, 18], "value": .5}


def test_a_change_is_added_and_undone():
    edits = edit_store.changed(edit_store.empty_edits(), SAKA)
    assert edits["start"] == {"7": {"17": .5, "18": .5}}
    edits = edit_store.changed(edits, {"stat": "attack", "team": "ARS", "value": 2.1})
    assert edit_store.count(edits) == 2
    edits = edit_store.changed(edits, {**SAKA, "weeks": [17], "value": None})
    assert edits["start"] == {"7": {"18": .5}}
    edits = edit_store.changed(edits, {**SAKA, "value": None})
    assert edits["start"] == {} and edits["teams"] == {"ARS": {"attack": 2.1}}


@pytest.mark.parametrize(("stat", "value"), [("start", 1.2), ("npg", -1), ("npg", float("nan")), ("npg", "1"), ("share", True), ("xg", 1)])
def test_values_out_of_range_are_refused(stat, value):
    with pytest.raises(ValueError):
        edit_store.changed(edit_store.empty_edits(), {"stat": stat, "id": 7, "team": "ARS", "weeks": [17], "value": value})


def test_edits_reset_after_the_deadline_and_can_be_brought_back(tmp_path):
    store = edit_store.EditStore(tmp_path)
    edits = edit_store.changed(edit_store.empty_edits(), SAKA)
    store.save(17, edits)
    assert store.load(17) == edits and store.previous(17) is None
    assert store.load(18) == edit_store.empty_edits()
    assert store.previous(18) == {"gameweek": 17, "edits": edits}
    assert store.load(19) == edit_store.empty_edits() and store.previous(19)["gameweek"] == 17  # a week without edits


def test_steady_draws_follow_the_distributions():
    means = np.repeat([[.2], [2.5], [0.0]], 40_000, axis=1)
    assert np.allclose(SteadyDraws(1).poisson(means).mean(axis=1), [.2, 2.5, 0], atol=.03)
    actions = SteadyDraws(1).negative_binomial(3 * np.repeat([[1.0], [9.0]], 40_000, axis=1), .75)
    assert np.allclose(actions.mean(axis=1), [1, 9], atol=.07)
    assert np.allclose(actions.var(axis=1), [4 / 3, 12], rtol=.05)
    kept = SteadyDraws(1).binomial(np.full((1, 40_000), 3), np.full((1, 40_000), .4))
    assert abs(kept.mean() - 1.2) < .02


def test_a_changed_mean_moves_no_other_draw():
    means = np.full((3, 500), 1.0)
    other = means.copy()
    other[1] = 2.0
    a, b = SteadyDraws(5), SteadyDraws(5)
    first, second = a.poisson(means), b.poisson(other)
    assert (first[[0, 2]] == second[[0, 2]]).all() and (second[1] >= first[1]).all() and second[1].sum() > first[1].sum()
    assert (a.random((2, 9)) == b.random((2, 9))).all()


@pytest.fixture(scope="module")
def model():
    from fpl_model.edits.recalculate import Model
    return Model()


@pytest.mark.needs_data
def test_no_edits_gives_the_published_figures(model):
    result = model.recalculate(edit_store.empty_edits())
    assert not any("model" in p for p in result.projections["players"] + result.ratings["players"])
    assert result.projections["players"] == model.published[0]["players"] and result.teams == model.published[2]


@pytest.mark.needs_data
def test_an_edit_reaches_only_its_matches(model):
    player = max((p for p in model.published[0]["players"] if p["id"] and p["start"] and p["pos"] == "M"), key=lambda p: p["points"][0] or 0)
    week = model.rounds[0]
    edits = edit_store.changed(edit_store.empty_edits(), {"stat": "start", "id": player["id"], "weeks": [week], "value": .1})
    result = model.recalculate(edits)
    now = next(p for p in result.projections["players"] if p["id"] == player["id"])
    assert now["points"][0] < player["points"][0] * .6 and now["points"][1:] == player["points"][1:]
    assert now["start"][0] == .1 and now["model"]["start"][0] == player["start"][0]
    rows = model.rows[(model.rows["Round"] == week) & (model.rows["ID"] == player["id"])]
    clubs = set(rows["Code"]) | set(rows["Opp_Code"])
    assert {p["team"] for p in result.projections["players"] if "points" in p.get("model", {})} <= clubs
    chance = result.chances.set_index(["ID", "Gameweek"])["P0"]
    assert chance[player["id"], week] > .4
    table = result.frames["predicted_points.csv"].set_index(["Player", "Team"])
    assert table.loc[(player["name"], player["team"]), str(week)] == pytest.approx(now["points"][0], abs=.006)


@pytest.mark.needs_data
def test_a_better_attack_lifts_its_players_and_a_typed_rating_stays(model):
    code = model.published[2]["ratings"][0]["team"]
    attack = model.published[2]["ratings"][0]["attack"]
    ours = [p for p in model.published[1]["players"] if p["team"] == code and p["id"] and p["npg"] > .1]
    edits = edit_store.changed(edit_store.empty_edits(), {"stat": "attack", "team": code, "value": attack * 1.2})
    edits = edit_store.changed(edits, {"stat": "npg", "id": ours[0]["id"], "value": .25})
    now = {p["id"]: p for p in model.recalculate(edits).ratings["players"]}
    assert now[ours[0]["id"]]["npg"] == .25
    assert now[ours[1]["id"]]["npg"] == pytest.approx(ours[1]["npg"] * 1.2, rel=.002)
