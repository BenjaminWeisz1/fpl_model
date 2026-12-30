"""The Solver page's score breakdown adds up to the objective the solver maximises."""
import pytest

from fpl_model.optimizer import replay_plans


def test_parts_add_up_to_the_objective(monkeypatch):
    # Two free transfers banked and nothing spent: the baseline's own objective is the total to match.
    inputs = {"gws": [18, 19, 20]}
    monkeypatch.setattr(replay_plans, "opening_state", lambda _: ({}, 0, 2))
    monkeypatch.setattr(replay_plans, "best_selection", lambda gw, *_: (50.0 + gw, 1.5, [], [], 1, 2))
    base = replay_plans.baseline(inputs)
    parts = replay_plans.objective_parts(base["weeks"])
    assert sum(parts.values()) == pytest.approx(base["objective"])
    assert parts["prices"] == 0
    assert parts["free_transfers"] > 0


def test_each_part_is_decayed():
    decay = replay_plans.DECAY
    weeks = [{"gw": 18, "decayed": 60.0, "extras": 1.0, "ft_credit": -1.5, "price_credit": 0.2},
             {"gw": 19, "decayed": 50 * decay, "extras": 2.0, "ft_credit": 1.5, "price_credit": 0.0}]
    parts = replay_plans.objective_parts(weeks)
    assert parts["points"] == pytest.approx(60 + 50 * decay)
    assert parts["bench"] == pytest.approx(1 + 2 * decay)
    assert parts["free_transfers"] == pytest.approx(-1.5 * decay + 1.5 * decay**2)
    assert parts["prices"] == pytest.approx(0.2)
