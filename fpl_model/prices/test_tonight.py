"""Tonight's chances (interim rule) and the money credits for first-week moves."""
import pytest

from fpl_model.prices import tonight

DEADLINE = "2026-12-22T00:00:00Z"


def element(pid, cost, percent, locked=None, calibrating=False):
    return {"id": pid, "now_cost": cost, "price_change_locked_until": locked, "price_change_calibrating": calibrating,
            "price_change_projections": [{"offset": 0, "projected_percent": str(percent), "likelihood": 0},
                                         {"offset": 1, "projected_percent": "0.0", "likelihood": 0}]}


def bootstrap(*elements):
    return {"elements": list(elements), "game_config": {"settings": {"price_change_deadlines": [DEADLINE]}}}


@pytest.mark.parametrize(("percent", "expected"), [
    (100.0, (1.0, 0.0)), (127.2, (1.0, 0.0)), (99.9, (0.75, 0.0)), (95.0, (0.75, 0.0)), (94.9, (0.0, 0.0)),
    (-100.0, (0.0, 1.0)), (-96.0, (0.0, 0.75)), (-20.0, (0.0, 0.0)),
])
def test_interim_rule(percent, expected):
    assert tonight.chance_from_progress(percent) == expected


def test_money_value_is_undiscounted_per_gameweek_left():
    assert tonight.money_value(17) == pytest.approx(0.66)
    assert tonight.money_value(38) == pytest.approx(0.03)


def test_locked_and_calibrating_players_have_no_chance():
    fpl = bootstrap(element(1, 50, 120), element(2, 50, 120, locked="2026-12-25T14:30:00Z"),
                    element(3, 50, 120, locked="2026-12-21T10:00:00Z"), element(4, 50, -120, calibrating=True))
    assert tonight.chances(fpl) == {1: (1.0, 0.0), 3: (1.0, 0.0)}


@pytest.mark.parametrize(("purchase", "current", "expected"), [(115, 119, 117), (115, 120, 117), (75, 74, 74), (50, 50, 50)])
def test_selling_price_rule(purchase, current, expected):
    assert tonight.selling_price(purchase, current) == expected


def test_credits_follow_the_selling_price_rule():
    v = tonight.money_value(17)
    fpl = bootstrap(
        element(10, 60, 110),    # not owned, certain riser: buying now saves 0.1M
        element(11, 60, -97),    # not owned, likely faller: buying now costs 0.75 x 0.1M
        element(20, 53, -110),   # owned from 50, gain 3 tenths (SP 51): a fall to 52 keeps SP 51, no credit
        element(21, 52, -110),   # owned from 50, gain 2 (SP 51): a fall to 51 drops SP to 50, selling now saves 0.1M
        element(22, 51, 105),    # owned from 50, gain 1 (SP 50): a rise to 52 lifts SP to 51, selling now forgoes it
        element(23, 52, 105),    # owned from 50, gain 2 (SP 51): a rise to 53 leaves SP at 51, nothing forgone
        element(24, 48, -100),   # owned from 50 below the purchase price: every fall costs 0.1M
    )
    team = {"picks": [{"element": p, "purchase_price": 50} for p in (20, 21, 22, 23, 24)]}
    credits = tonight.move_credits(fpl, team, 17)
    assert credits["buy"] == {10: pytest.approx(v), 11: pytest.approx(-0.75 * v)}
    assert credits["sell"] == {21: pytest.approx(v), 22: pytest.approx(-v), 24: pytest.approx(v)}
    assert credits["deadline"] == DEADLINE
