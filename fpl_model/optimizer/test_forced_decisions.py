"""Target/hold and avoid/sell for this week or every week: solver options, request checks and the replay's check (§322).
No data needed."""
import pytest

from fpl_model.optimizer import replay_plans, run_optimizer

GWS = [17, 18, 19]


def constraints(**kw):
    return {**run_optimizer.NO_CONSTRAINTS, "chips": {}, **kw}


def test_options_by_scope():
    options = {}
    run_optimizer.apply_constraints(options, constraints(hold=[1], hold_week=[2], avoid=[3], avoid_week=[4]), GWS)
    assert options["locked"] == [1]
    assert options["locked_next_gw"] == [[2, 17]]   # the first planned week, owned or not
    assert options["banned"] == [3]
    assert options["banned_next_gw"] == [[4, 17]]


def test_a_player_once_only():
    projection = {"ID": [1, 2, 3]}
    with pytest.raises(ValueError, match="only once"):
        run_optimizer.validate_constraints(constraints(hold=[1], hold_week=[1]), GWS, projection)
    with pytest.raises(ValueError, match="only once"):
        run_optimizer.validate_constraints(constraints(hold_week=[2], avoid=[2]), GWS, projection)
    with pytest.raises(ValueError, match="Unknown"):
        run_optimizer.validate_constraints(constraints(avoid_week=[9]), GWS, projection)
    run_optimizer.validate_constraints(constraints(hold=[1], hold_week=[2], avoid_week=[3]), GWS, projection)


def plan(*squads):
    """Weeks whose real squad and playing squad are the given sets."""
    return {"weeks": [{"gw": gw, "squad": sorted(s), "playing": sorted(s), "in": [], "out": []} for gw, s in zip(GWS, squads, strict=True)]}


@pytest.mark.parametrize(("rule", "squads", "ok"), [
    ({"hold_week": [5]}, ({5}, set(), set()), True),        # bought this week, sold later: allowed
    ({"hold_week": [5]}, (set(), {5}, {5}), False),         # not in the squad this week
    ({"hold": [5]}, ({5}, {5}, set()), False),              # sold before the last week
    ({"hold": [5]}, ({5}, {5}, {5}), True),
    ({"avoid_week": [5]}, (set(), {5}, {5}), True),         # sold this week, bought back later: allowed
    ({"avoid_week": [5]}, ({5}, set(), set()), False),
    ({"avoid": [5]}, (set(), set(), {5}), False),           # bought back later
    ({"avoid": [5]}, (set(), set(), set()), True),
])
def test_replay_checks_scope(rule, squads, ok):
    check = lambda: replay_plans.check_constraints(plan(*squads), constraints(**rule), inputs=None)  # noqa: E731
    if ok:
        check()
    else:
        with pytest.raises(AssertionError):
            check()


def test_free_hit_week_counts_the_free_hit_squad():
    week = {"gw": 17, "squad": [1], "playing": [5], "in": [], "out": []}   # Free Hit week: plays 5, keeps 1
    replay_plans.check_constraints({"weeks": [week]}, constraints(hold_week=[5]), inputs=None)
    with pytest.raises(AssertionError):
        replay_plans.check_constraints({"weeks": [week]}, constraints(avoid_week=[1]), inputs=None)
