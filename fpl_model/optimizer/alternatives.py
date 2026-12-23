"""What makes another plan different from the plans already made (§325).

The Solver page can ask for one more plan after a solve. It sends the same request with "previous": one list of weeks per
plan already made, each week {"gw", "in", "out", "lineup"} from plan.json. The new plan must differ from every one of them
in the transfers of the coming gameweek, because that is the decision to act on now: allowing any difference would return
the same moves with a trivial change weeks ahead. Two cases have no such choice:
- a planned move in the coming gameweek: the plans differ in the first week without one;
- a Free Hit in the coming gameweek: they differ in that week's starting XI.
run_optimizer.py gives the solver one no-good row per earlier plan (solve_modes.ModeHighs.add_exclusions), and
replay_plans.py checks the result.
"""
MAX_PREVIOUS = 50
NONE_LEFT = "No other plan with {what} fits your squad and settings."
SIDES = ("in", "out", "lineup")


def differs_in(constraints, gws):
    """(gameweek, "transfers" or "lineup"): where the plans of one request must differ."""
    free_hit = (constraints.get("chips") or {}).get("fh")
    if free_hit == gws[0]:
        return gws[0], "lineup"
    booked = {m["gw"] for m in constraints["moves"]}
    weeks = [w for w in gws if w != free_hit]
    return next((w for w in weeks if w not in booked), weeks[-1]), "transfers"


def check_previous(previous):
    """The request's earlier plans, reduced to the fields used; raises ValueError if they aren't in that shape."""
    if not isinstance(previous, list) or len(previous) > MAX_PREVIOUS:
        raise ValueError(f"The earlier plans must be a list of at most {MAX_PREVIOUS}.")
    try:
        return [[{"gw": int(w["gw"]), **{k: sorted(int(p) for p in w[k]) for k in SIDES}} for w in weeks] for weeks in previous]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("The earlier plans couldn't be read: solve again.") from error


def exclusions(constraints, gws):
    """One ModeHighs.add_exclusions entry per earlier plan; raises ValueError if one doesn't cover the week they differ in."""
    week, kind = differs_in(constraints, gws)
    found = []
    for weeks in constraints.get("previous", []):
        plan = next((w for w in weeks if w["gw"] == week), None)
        if plan is None or weeks[0]["gw"] != gws[0]:
            raise ValueError("The gameweeks have changed since the earlier plans were made: solve again.")
        found.append({"gw": week, "lineup": plan["lineup"]} if kind == "lineup"
                     else {"gw": week, "in": plan["in"], "out": plan["out"]})
    return found


def repeats(weeks, constraints, gws):
    """The numbers (from 1) of the earlier plans that `weeks`, a replayed plan's weeks, doesn't differ from."""
    week, kind = differs_in(constraints, gws)
    sides = ("lineup",) if kind == "lineup" else ("in", "out")
    new = next(w for w in weeks if w["gw"] == week)
    return [n for n, old in enumerate(exclusions(constraints, gws), start=1) if all(set(old[s]) == set(new[s]) for s in sides)]


def none_left(constraints, gws=None):
    """The message when no other plan exists."""
    if gws is None:
        gws = [w["gw"] for w in constraints["previous"][0]]
    week, kind = differs_in(constraints, gws)
    return NONE_LEFT.format(what=f"different GW{week} transfers" if kind == "transfers" else f"a different GW{week} starting XI")
