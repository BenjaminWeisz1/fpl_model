"""Check the solver's plans without the solver, score the no-transfer baseline and write plans.md.

Replays each plan_<n>.csv against the rules in optimizer_brief.md, recomputing squad legality, money (in integer
tenths), free transfers, hits, raw points and the decayed objective from team_data.json and predicted_points.csv,
and that any forced decisions in the folder's constraints.json were honoured. With price.json (run_optimizer.py
--prices, §319) the first week's buys and sales carry its money credits, as in the solver's objective. Any broken rule stops the script. The numbers in plans.md are this replay's, not the solver's.

Chips (§226, rules in optimizer_brief.md) are replayed from the FPL rules, not from the solver's model: Wildcard (free,
permanent moves), Free Hit (a separate legal squad within bank + selling value; the real squad returns the next week),
Bench Boost (all 15 score, no bench weights), Triple Captain (captain x3). After a Wildcard or Free Hit the free
transfers carry over unchanged. The chip weeks must be exactly the ones fixed in constraints.json.

    python -u -X utf8 -m fpl_model.optimizer.replay_plans [plan_folder]

With no folder it uses the GW folder solved most recently. The gameweeks come from that folder's projection.csv.
A partial folder (run_optimizer.py --partial: its summary has "plans_expected") is checked the same way; plans.html
then shows the plans still being solved as loading columns.
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from fpl_model import paths
from fpl_model.optimizer import alternatives, cover
from fpl_model.optimizer import chips as chip_rules
from fpl_model.optimizer.render_plans_html import write_html

_ROOT = paths.ROOT
from fpl_model.forecast_horizon import TIME_DECAY as DECAY  # noqa: E402  (the solver's decay_base, declared once)

FT_VALUE = 1.5
HIT_COST = 4
VICE_WEIGHT = 0.1
BENCH_WEIGHTS = [0.03, 0.21, 0.06, 0.002]
MAX_FT = 5
MAX_PER_CLUB = 3
TOLERANCE = 1e-6


def weight(gw, first_gw):
    return DECAY ** (gw - first_gw)


def latest_folder():
    summaries = (_ROOT / "data" / "optimizer").glob("GW*/solver_summary.json")
    return max(summaries, key=lambda path: path.stat().st_mtime).parent


def load_inputs(folder, team_file=None, check_source=True):
    """team_file: the squad to replay from (default the folder's team.json, written by run_optimizer.py; folders
    solved before §228 have none and use the repo's team_data.json). check_source: the projection must equal
    predicted_points.csv (off for benchmark instances built from older forecasts)."""
    fpl = json.loads((folder / "bootstrap_static.json").read_text(encoding="utf-8"))
    team_file = team_file or (folder / "team.json" if (folder / "team.json").exists() else _ROOT / "team_data.json")
    team = json.loads(team_file.read_text(encoding="utf-8-sig"))
    live = {e["id"]: e for e in fpl["elements"]}
    club = {t["id"]: t["short_name"] for t in fpl["teams"]}
    types = {t["id"]: t for t in fpl["element_types"]}

    projection = pd.read_csv(folder / "projection.csv", encoding="utf-8")
    gws = sorted(int(c.split("_")[0]) for c in projection.columns if c.endswith("_Pts"))
    if check_source:
        summary = folder / "solver_summary.json"
        data = json.loads(summary.read_text(encoding="utf-8")).get("data") if summary.exists() else None
        source = pd.read_csv(paths.current_file("predicted_points.csv", root=Path(data) if data else paths.CURRENT), encoding="utf-8-sig")
        source = source.set_index(["Player", "Team"])
    points = {}
    for values in projection.to_dict("records"):
        for gw in gws:
            if check_source:
                assert values[f"{gw}_Pts"] == source.loc[(values["Name"], values["Team"]), str(gw)], values["Name"]
            points[values["ID"], gw] = values[f"{gw}_Pts"]
    names = {pid: live[pid]["web_name"] for pid in projection["ID"]}
    cover_file = folder / "cover.json"  # written by run_optimizer.py when the mode uses cover (§294, §297)
    cover_terms = cover.from_json(json.loads(cover_file.read_text(encoding="utf-8"))["terms"]) if cover_file.exists() else None
    price_file = folder / "price.json"  # written by run_optimizer.py with the price option (§319)
    price = json.loads(price_file.read_text(encoding="utf-8")) if price_file.exists() else None
    if price:
        price = {**price, "buy": {int(p): c for p, c in price["buy"].items()}, "sell": {int(p): c for p, c in price["sell"].items()}}
    return {"gws": gws, "live": live, "club": club, "types": types, "team": team, "points": points, "names": names,
            "cover": cover_terms, "price": price}


def opening_state(inputs):
    held = {}
    for pick in inputs["team"]["picks"]:
        cost, bought = inputs["live"][pick["element"]]["now_cost"], pick["purchase_price"]
        held[pick["element"]] = bought + (cost - bought) // 2 if cost > bought else cost
        assert held[pick["element"]] == pick["selling_price"]
    transfers = inputs["team"]["transfers"]
    return held, transfers["bank"], max(0, transfers["limit"] - transfers["made"])


def check_squad(squad, inputs):
    live = inputs["live"]
    assert len(squad) == 15
    counts = Counter(live[p]["element_type"] for p in squad)
    for type_id, spec in inputs["types"].items():
        assert counts[type_id] == spec["squad_select"], counts
    assert max(Counter(live[p]["team"] for p in squad).values()) <= MAX_PER_CLUB


def check_selection(lineup, bench, captain, vice, squad, inputs, bench_boost=False):
    """A legal 11 and ordered bench of 4 with the keeper first; on a Bench Boost all 15 play and there is no bench."""
    live = inputs["live"]
    assert set(lineup) | set(bench) == set(squad) and not set(lineup) & set(bench)
    assert captain in lineup and vice in lineup and captain != vice
    if bench_boost:
        assert len(lineup) == 15 and not bench
        return
    assert len(lineup) == 11 and len(bench) == 4
    counts = Counter(live[p]["element_type"] for p in lineup)
    for type_id, spec in inputs["types"].items():
        assert spec["squad_min_play"] <= counts[type_id] <= spec["squad_max_play"], counts
    assert live[bench[0]]["element_type"] == 1


def score_week(gw, lineup, bench, captain, vice, inputs, triple=False):
    """(points, tie-breakers): the lineup plus the captain once more (twice on a Triple Captain); 0.1 x vice and the
    bench weights are tie-breakers, not points. With cover terms (cover.json, §294) the vice and bench weights are the
    week's own and the extras also carry the starters' and captain's cover credits: expected points from the bench
    and vice, still kept out of the points column."""
    pts = lambda p: inputs["points"][p, gw]  # noqa: E731
    lineup_xp = sum(pts(p) for p in lineup)
    terms = inputs.get("cover")
    vice_weight = terms["vcap_weight_by_week"][gw] if terms else VICE_WEIGHT
    bench_weights = [terms["bench_weights_by_week"][gw][o] for o in range(4)] if terms else BENCH_WEIGHTS
    # a Bench Boost week has no bench (all 15 in the lineup), so no bench tie-breakers, as in the solver
    extras = vice_weight * pts(vice) + (sum(w * pts(p) for w, p in zip(bench_weights, bench, strict=True)) if bench else 0)
    if terms:  # cover credits for the starters and the captain (cover.py), as in the solver's objective
        extras += sum(terms["lineup_bonus"][gw].get(p, 0) for p in lineup) + terms["captain_bonus"][gw].get(captain, 0)
    return lineup_xp + (2 if triple else 1) * pts(captain), extras


def next_fts(fts, transfers):
    return min(MAX_FT, max(1, fts - transfers + 1))


def week_chip(week):
    """The chip the solver's picks show for a week (wc/fh/bb/tc or None). WC/FH/BB mark every row, TC the captain."""
    text = set(week["chip"].dropna().astype(str)) - {""}
    assert len(text) <= 1, text
    by_text = {v: k for k, v in chip_rules.SOLVER_TEXT.items()}
    return by_text[text.pop()] if text else None


def opening_fts(inputs, chips):
    """FTs in the first week; a Wildcard there makes the week's transfers already made free (FT count = the limit)."""
    transfers = inputs["team"]["transfers"]
    if chip_rules.normalise(chips)["wc"] == inputs["gws"][0]:
        return transfers["limit"]
    return max(0, transfers["limit"] - transfers["made"])


def free_hit_squad(week, held, bank, inputs):
    """The Free Hit week's squad, checked against FPL's budget: bank + selling value of the real squad. A current
    player kept costs his selling price, any other player his current price."""
    squad = sorted(int(p) for p in week.loc[week["squad"] == 1, "id"])
    check_squad(squad, inputs)
    cost = sum(held[p] if p in held else inputs["live"][p]["now_cost"] for p in squad)
    assert cost <= bank + sum(held.values()), f"Free Hit squad costs {cost}, budget {bank + sum(held.values())}"
    return squad


def by_position(players, live):
    """Players ordered keeper to forward. A week buys as many of each position as it sells, so its two lists ordered
    this way pair each sale with a purchase of the same position; the plan's pages pair them by place in the list."""
    return sorted(players, key=lambda p: live[p]["element_type"])


def replay_plan(folder, n, inputs, chips=None):
    picks = pd.read_csv(folder / f"plan_{n}.csv", encoding="utf-8")
    held, bank, _ = opening_state(inputs)
    fts = opening_fts(inputs, chips)
    expected = chip_rules.fixed(chips)
    live = inputs["live"]
    first = inputs["gws"][0]
    weeks = []
    objective = 0.0
    for gw in inputs["gws"]:
        week = picks[picks["week"] == gw]
        chip = week_chip(week)
        assert chip == expected.get(gw), f"GW{gw}: plan plays {chip}, fixed {expected.get(gw)}"
        bought = [int(p) for p in week.loc[week["transfer_in"] == 1, "id"]]
        sold = [int(p) for p in week.loc[week["transfer_out"] == 1, "id"]]
        assert len(bought) == len(sold) and not set(bought) & set(sold)
        assert set(sold) <= set(held) and not set(bought) & set(held)
        if chip == "fh":
            assert not bought, f"GW{gw}: Free Hit week with permanent transfers"
        bank_before = bank
        for p in sold:
            bank += held.pop(p)
        for p in bought:
            bank -= live[p]["now_cost"]
            held[p] = live[p]["now_cost"]  # a rebought player sells at the buy price
        assert bank >= 0, f"GW{gw} bank {bank}"
        check_squad(held, inputs)
        playing = free_hit_squad(week, held, bank, inputs) if chip == "fh" else sorted(held)

        lineup = [int(p) for p in week.loc[week["lineup"] == 1, "id"]]
        benched = week[week["bench"] >= 0].sort_values("bench")
        assert benched["bench"].tolist() == ([] if chip == "bb" else [0, 1, 2, 3])
        bench = [int(p) for p in benched["id"]]
        captain = int(week.loc[week["captain"] == 1, "id"].item())
        vice = int(week.loc[week["vicecaptain"] == 1, "id"].item())
        assert set(week.loc[week["squad"] == 1, "id"]) == set(playing)
        check_selection(lineup, bench, captain, vice, playing, inputs, bench_boost=chip == "bb")

        if chip in ("wc", "fh"):  # unlimited free moves; the FT count carries over unchanged (optimizer_brief.md)
            hits, after = 0, fts
        else:
            hits, after = max(0, len(bought) - fts), next_fts(fts, len(bought))
        ft_credit = FT_VALUE * (after - fts)
        points, extras = score_week(gw, lineup, bench, captain, vice, inputs, triple=chip == "tc")
        raw = points - HIT_COST * hits
        price_credit = 0.0
        if inputs.get("price") and gw == first:  # moves made before tonight's price change (§319)
            price_credit = (sum(inputs["price"]["buy"].get(p, 0) for p in bought)
                            + sum(inputs["price"]["sell"].get(p, 0) for p in sold))
        objective += weight(gw, first) * (raw + extras + price_credit) + weight(gw + 1, first) * ft_credit
        weeks.append(
            {"gw": gw, "chip": chip, "fts": fts, "transfers": len(bought), "hits": hits, "bank_before": bank_before, "bank": bank,
             "in": by_position(bought, live), "out": by_position(sold, live), "squad": sorted(held), "playing": playing, "lineup": lineup, "bench": bench,
             "captain": captain, "vice": vice, "raw": raw, "decayed": weight(gw, first) * raw, "extras": extras,
             "ft_credit": ft_credit, "price_credit": price_credit}
        )
        fts = after
    return {"weeks": weeks, "objective": objective, "ft_end": fts}


def check_constraints(plan, constraints, inputs):
    weeks = plan["weeks"]
    # The solver's rules (run_optimizer.apply_constraints, §322). A held player is in the squad that plays each week (on a
    # Free Hit week the Free Hit squad); an avoided one is in neither that nor the real squad.
    for p in constraints["hold"]:
        assert all(p in w["playing"] for w in weeks), f"Hold (every week) broken: {p}"
    for p in constraints.get("hold_week", []):
        assert p in weeks[0]["playing"], f"Hold (this week) broken: {p}"
    for p in constraints["avoid"]:
        assert not any(p in w["playing"] or p in w["squad"] for w in weeks), f"Avoid (every week) broken: {p}"
    for p in constraints.get("avoid_week", []):
        assert p not in weeks[0]["playing"] and p not in weeks[0]["squad"], f"Avoid (this week) broken: {p}"
    by_gw = {w["gw"]: w for w in weeks}
    for move in constraints["moves"]:
        week = by_gw[move["gw"]]
        assert move["out"] is None or move["out"] in week["out"], f"Planned move broken: {move}"
        assert move["in"] is None or move["in"] in week["in"], f"Planned move broken: {move}"


def best_selection(gw, squad, inputs):
    """Best legal XI by the brief's weekly value, by enumeration. Bench credits are small but count."""
    live, pts = inputs["live"], lambda p: inputs["points"][p, gw]
    keepers = [p for p in squad if live[p]["element_type"] == 1]
    outfield = [p for p in squad if live[p]["element_type"] != 1]
    best = None
    for keeper in keepers:
        spare = next(p for p in keepers if p != keeper)
        for chosen in itertools.combinations(outfield, 10):
            counts = Counter(live[p]["element_type"] for p in chosen)
            if not all(inputs["types"][t]["squad_min_play"] <= counts[t] <= inputs["types"][t]["squad_max_play"] for t in (2, 3, 4)):
                continue
            lineup = [keeper, *chosen]
            ranked = sorted(lineup, key=pts, reverse=True)
            subs = sorted((p for p in outfield if p not in chosen), key=pts, reverse=True)
            bench = [spare, *subs]
            points, extras = score_week(gw, lineup, bench, ranked[0], ranked[1], inputs)
            if best is None or points + extras > best[0] + best[1]:
                best = (points, extras, lineup, bench, ranked[0], ranked[1])
    return best


def baseline(inputs):
    held, _, fts = opening_state(inputs)
    first = inputs["gws"][0]
    weeks, objective = [], 0.0
    for gw in inputs["gws"]:
        points, extras, _, _, captain, _ = best_selection(gw, held, inputs)
        after = next_fts(fts, 0)
        credit = FT_VALUE * (after - fts)
        objective += weight(gw, first) * (points + extras) + weight(gw + 1, first) * credit
        weeks.append({"gw": gw, "raw": points, "decayed": weight(gw, first) * points, "captain": captain, "fts": fts,
                      "extras": extras, "ft_credit": credit, "price_credit": 0.0})
        fts = after
    return {"weeks": weeks, "objective": objective}


def objective_parts(weeks):
    """The objective split into its parts, each with the time decay applied; they add up to the objective."""
    first = weeks[0]["gw"]
    return {
        "points": sum(w["decayed"] for w in weeks),
        "bench": sum(weight(w["gw"], first) * w["extras"] for w in weeks),
        "free_transfers": sum(weight(w["gw"] + 1, first) * w["ft_credit"] for w in weeks),
        "prices": sum(weight(w["gw"], first) * w["price_credit"] for w in weeks),
    }


def label(p, gw, inputs):
    e = inputs["live"][p]
    return f"{e['web_name']} ({inputs['club'][e['team']]} {inputs['points'][p, gw]:.2f})"


def render_plan(n, plan, base, inputs):
    names = inputs["names"]
    first = inputs["gws"][0]
    raw = sum(w["raw"] for w in plan["weeks"])
    decayed = sum(w["decayed"] for w in plan["weeks"])
    credit = sum(weight(w["gw"] + 1, first) * w["ft_credit"] for w in plan["weeks"])
    extras = sum(weight(w["gw"], first) * w["extras"] for w in plan["weeks"])
    lines = [
        f"## Plan {n}", "",
        f"Objective **{plan['objective']:.2f}** ({plan['objective'] - base['objective']:+.2f} vs no transfers). "
        f"Raw {raw:.2f}, decayed {decayed:.2f}, bench and vice tie-breakers {extras:+.2f}, "
        f"FT credit {credit:+.2f} (not points scored)."
        + (f" Price credit {sum(w['price_credit'] for w in plan['weeks']):+.2f} for moves made before tonight's price "
           f"change (0.1M = {inputs['price']['value_per_tenth']:.2f} points)." if inputs.get("price") else ""), "",
        "| GW | Chip | FT | Moves | Hits | Bank | Raw xP after hits | Decayed |", "|---|---|---|---|---|---|---|---|",
    ]
    for w in plan["weeks"]:
        moves = ", ".join(f"{names[o]} → {names[i]}" for o, i in zip(w["out"], w["in"], strict=True)) or "Roll"
        if w["chip"] == "fh":
            moves = "Free Hit squad (real squad returns next week)"
        chip = chip_rules.LABELS[w["chip"]] if w["chip"] else ""
        lines.append(f"| {w['gw']} | {chip} | {w['fts']} | {moves} | {w['hits']} | {w['bank'] / 10:.1f} | {w['raw']:.2f} | {w['decayed']:.2f} |")
    lines.append(f"| Total | | | | {sum(w['hits'] for w in plan['weeks'])} | | {raw:.2f} | {decayed:.2f} |")
    lines.append("")
    for w in plan["weeks"]:
        gw = w["gw"]
        lines += [
            f"**GW{gw}.** Captain {names[w['captain']]}, vice {names[w['vice']]}.",
            "- XI: " + ", ".join(label(p, gw, inputs) for p in w["lineup"]),
            "- Bench: " + ", ".join(f"{i}. {label(p, gw, inputs)}" for i, p in enumerate(w["bench"])),
            "",
        ]
    return lines


def site_plan(plan, base, inputs, run, constraints):
    """The best plan as the website's Solver page draws it (plan.json, §282): replayed numbers only, with each
    player's name, club, position, prices and projected points for every week, so the page needs nothing else."""
    held, bank, fts = opening_state(inputs)
    live, gws = inputs["live"], inputs["gws"]
    ids = set(held) | {p for w in plan["weeks"] for p in (*w["playing"], *w["squad"])}
    players = {
        str(p): {"name": inputs["names"][p], "team": inputs["club"][live[p]["team"]], "pos": "GDMF"[live[p]["element_type"] - 1],
                 "now": live[p]["now_cost"] / 10, "sell": held[p] / 10 if p in held else None,
                 "points": [round(float(inputs["points"][p, gw]), 2) for gw in gws]}
        for p in sorted(ids)
    }
    weeks = [{"gw": w["gw"], "chip": w["chip"], "fts": w["fts"], "transfers": w["transfers"], "hits": w["hits"],
              "bank": w["bank"] / 10, "in": w["in"], "out": w["out"], "squad": w["squad"], "playing": w["playing"],
              "lineup": w["lineup"], "bench": w["bench"], "captain": w["captain"], "vice": w["vice"],
              "xp": round(w["raw"], 2), "baseline_xp": round(b["raw"], 2)}
             for w, b in zip(plan["weeks"], base["weeks"], strict=True)]
    parts, base_parts = objective_parts(plan["weeks"]), objective_parts(base["weeks"])
    unproven = plan.get("unproven")
    return {"mode": run.get("mode", "deep"), "measured": run.get("measured"), "gws": gws,
            "proven": unproven is None, "gap": unproven["gap"] if unproven else None,
            "objective": round(plan["objective"], 2), "baseline_objective": round(base["objective"], 2),
            "objective_gain": {"total": round(plan["objective"] - base["objective"], 2),
                               **{k: round(parts[k] - base_parts[k], 2) for k in parts}},
            "price": ({"credit": round(sum(w["price_credit"] for w in plan["weeks"]), 2),
                       "value_per_tenth": inputs["price"]["value_per_tenth"], "deadline": inputs["price"]["deadline"],
                       "chances": {str(p): c for p, c in inputs["price"]["chances"].items() if int(p) in ids}}
                      if inputs.get("price") else None),
            "opening": {"bank": bank / 10, "fts": fts, "squad": sorted(held)},
            "constraints": {k: constraints.get(k, []) for k in ("hold", "avoid", "hold_week", "avoid_week", "moves")}, "chips": constraints["chips"],
            "differs_in": dict(zip(("gw", "by"), alternatives.differs_in(constraints, gws), strict=True)),
            "weeks": weeks, "players": players}


def solver_constant(inputs, chips):
    """Upstream's score carries 1.5 x (opening FTs + 1); see PINNED.md."""
    return FT_VALUE * (opening_fts(inputs, chips) + 1)


def check_against_solver(plan, summary, inputs, chips, require_optimal=True):
    """The replayed objective must equal the solver's, and its end-of-horizon FTs too."""
    difference = plan["objective"] - (summary["score"] - solver_constant(inputs, chips))
    assert abs(difference) < TOLERANCE, f"Plan {summary['plan']}: replay and solver differ by {difference}"
    assert plan["ft_end"] == round(summary["ft_end"])
    if require_optimal:
        assert summary["solve_status"] == "Optimal", summary["solve_status"]


def read_constraints(folder):
    constraints_file = folder / "constraints.json"
    constraints = json.loads(constraints_file.read_text(encoding="utf-8")) if constraints_file.exists() else {}
    return {"hold": [], "avoid": [], "hold_week": [], "avoid_week": [], "moves": [], "previous": [], **constraints, "chips": chip_rules.normalise(constraints.get("chips"))}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_folder()
    inputs = load_inputs(folder)
    run = json.loads((folder / "solver_summary.json").read_text(encoding="utf-8"))
    solver_plans = run["plans"]
    # Every plan is checked in full whether or not the solver proved it best: the approximate modes (solve_modes.py,
    # §227) stop at a gap by design, and a Deep plan can reach its per-plan time limit first. A Deep plan that did is
    # kept and marked "not proven best" with its gap, rather than failing the whole run.
    mode = run.get("mode", "deep")
    base = baseline(inputs)
    constraints = read_constraints(folder)
    chips = constraints["chips"]
    print(f"No-transfer baseline: objective {base['objective']:.4f}, raw {sum(w['raw'] for w in base['weeks']):.2f}, "
          f"decayed {sum(w['decayed'] for w in base['weeks']):.2f}")

    plans = {}
    for summary in solver_plans:
        n = summary["plan"]
        plans[n] = replay_plan(folder, n, inputs, chips)
        check_constraints(plans[n], constraints, inputs)
        repeated = alternatives.repeats(plans[n]["weeks"], constraints, inputs["gws"])
        assert not repeated, f"The new plan repeats plan {repeated[0]}"
        check_against_solver(plans[n], summary, inputs, chips, require_optimal=False)
        if mode == "deep" and summary["solve_status"] != "Optimal":
            plans[n]["unproven"] = {"status": summary["solve_status"], "gap": summary["mip_gap"]}
        print(f"Plan {n}: replay objective {plans[n]['objective']:.4f} = solver {summary['score'] - solver_constant(inputs, chips):.4f}; "
              f"gap {summary['mip_gap']}")
    moves = [tuple((frozenset(w["in"]), frozenset(w["out"])) for w in p["weeks"]) for p in plans.values()]
    if chips["fh"] != inputs["gws"][0]:  # a first-week Free Hit makes the plans differ in that week's lineup instead
        assert len(set(moves)) == len(moves), "Two plans make identical moves"
    assert all(a["objective"] >= b["objective"] for a, b in itertools.pairwise(plans.values()))

    lines = [f"# GW{inputs['gws'][0]}-{inputs['gws'][-1]} plans", "", "All figures come from `replay_plans.py`. Points are from `predicted_points.csv`; prices are fixed at the saved live snapshot.", ""]
    lines += [f"Chips: {chip_rules.describe(chips)}.", ""]
    lines += [f"Solve mode: {mode}" + ("." if mode == "deep" else f", an approximation; measured cost against Deep: {run.get('measured', 'not recorded')}."), ""]
    lines += [
        f"No-transfer baseline (no chips): objective {base['objective']:.2f}, raw {sum(w['raw'] for w in base['weeks']):.2f}, "
        f"decayed {sum(w['decayed'] for w in base['weeks']):.2f}. "
        "Captains: " + ", ".join(f"GW{w['gw']} {inputs['names'][w['captain']]}" for w in base["weeks"]) + ".", "",
    ]
    for n, plan in plans.items():
        if plan.get("unproven"):
            lines += [f"Plan {n} is not proven best: {plan['unproven']['status']}, gap {plan['unproven']['gap']:.2%}.", ""]
        lines += render_plan(n, plan, base, inputs)
    (folder / "plans.md").write_text("\n".join(lines), encoding="utf-8")
    (folder / "verification.json").write_text(json.dumps({"baseline": base, "plans": plans}, indent=2), encoding="utf-8")
    best = plans[min(plans)]
    (folder / "plan.json").write_text(json.dumps(site_plan(best, base, inputs, run, constraints)), encoding="utf-8")
    pending = max(0, run.get("plans_expected", 0) - len(plans))
    write_html(folder / "plans.html", plans, base, inputs, constraints, mode, run.get("measured"), pending=pending)
    print(f"Wrote {folder / 'plans.html'}")


if __name__ == "__main__":
    main()
