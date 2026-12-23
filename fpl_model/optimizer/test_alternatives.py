"""Another plan must differ from the plans already made (alternatives.py, §325). No data needed."""
import highspy
import pytest

from fpl_model.optimizer import alternatives, solve_modes, solver_jobs

GWS = [17, 18, 19]


def constraints(**kw):
    return {"moves": [], "chips": {}, "previous": [], **kw}


def weeks(first=((), ()), second=((), ()), lineup=(1, 2)):
    return [{"gw": 17, "in": list(first[0]), "out": list(first[1]), "lineup": list(lineup)},
            {"gw": 18, "in": list(second[0]), "out": list(second[1]), "lineup": [1, 2]},
            {"gw": 19, "in": [], "out": [], "lineup": [1, 2]}]


@pytest.mark.parametrize(("rule", "expected"), [
    ({}, (17, "transfers")),
    ({"moves": [{"gw": 17, "in": 3, "out": 1}]}, (18, "transfers")),
    ({"moves": [{"gw": 17, "in": 3, "out": 1}], "chips": {"fh": 18}}, (19, "transfers")),
    ({"chips": {"fh": 17}}, (17, "lineup")),
])
def test_where_plans_differ(rule, expected):
    assert alternatives.differs_in(constraints(**rule), GWS) == expected


def test_repeats_finds_the_same_moves_only():
    rule = constraints(previous=[weeks(), weeks(first=([3], [1]))])
    assert alternatives.repeats(weeks(second=([4], [2])), rule, GWS) == [1]  # a later change isn't a different plan
    assert alternatives.repeats(weeks(first=([3], [1])), rule, GWS) == [2]
    assert alternatives.repeats(weeks(first=([4], [1])), rule, GWS) == []


def test_bad_or_old_previous_plans_are_refused():
    for bad in ("x", [[{"gw": 17}]], [3], [[]] * 51):
        with pytest.raises(ValueError):
            alternatives.check_previous(bad)
    with pytest.raises(ValueError, match="solve again"):
        alternatives.exclusions(constraints(previous=[weeks()]), [18, 19])


def test_the_message_when_none_is_left():
    assert "different GW17 transfers" in solver_jobs.infeasible_message(constraints(previous=[weeks()]))
    assert solver_jobs.infeasible_message(constraints()) == solver_jobs.INFEASIBLE_MESSAGE


def solve(exclude):
    """Swap player 1 or 2 for 3 (+5) or 4 (+4), or do nothing; at most one swap. Returns the GW17 (in, out)."""
    class Module:
        pass
    Module.highspy = type("H", (), {})
    cls = type("Fresh", (solve_modes.ModeHighs,), {})
    solve_modes.install(Module, settings={}, cls=cls, exclude=exclude)
    m = Module.highspy.Highs()
    m.setOptionValue("output_flag", False)
    tin = {p: m.addBinary(obj=-v, name=f"transfer_in({p},17)") for p, v in ((1, 0), (2, 0), (3, 5), (4, 4))}
    tout = {p: m.addBinary(obj=v, name=f"tr_out_first({p},17)") for p, v in ((1, 1), (2, 2), (3, 0), (4, 0))}
    m.addConstr(sum(tin.values()) == sum(tout.values()))
    m.addConstr(sum(tin.values()) <= 1)
    for p in tin:
        m.addConstr(tin[p] + tout[p] <= 1)
    m.addConstr(tin[1] + tin[2] + tout[3] + tout[4] == 0)
    m.run()
    if m.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None
    moves = m.gw_now_moves()
    return tuple(moves["in"]), tuple(moves["out"])


def test_the_solver_never_repeats_a_plan_and_then_runs_out():
    found = []
    while (plan := solve([{"gw": 17, "in": i, "out": o} for i, o in found])) is not None:
        assert plan not in found
        found.append(plan)
    assert found[0] == ((3,), (1,))
    assert len(found) == 5  # four swaps and no transfer


def test_a_lineup_exclusion_needs_another_starter():
    m = type("Fresh", (solve_modes.ModeHighs,), {"settings": {}})()
    m.setOptionValue("output_flag", False)
    starts = {p: m.addBinary(obj=-v, name=f"lineup({p},17)") for p, v in ((1, 3), (2, 2), (3, 1))}
    m.addConstr(sum(starts.values()) == 2)
    m.add_exclusions([{"gw": 17, "lineup": [1, 2]}])
    highspy.Highs.run(m)
    assert [p for p in starts if m.getSolution().col_value[starts[p].index] > 0.5] == [1, 3]
