"""Solve the multi-week transfer plan with the pinned open-fpl-solver (brief: optimizer_brief.md).

Builds the projection from data/current/forecasts/predicted_points.csv (points) and data/current/manual/minutes.csv (IDs and xMins), with live
bootstrap-static prices, then writes the plan (one per solve mode's num_iterations) to data/optimizer/GW<nn>/. Reads production data, never writes it.
The gameweek comes from bootstrap-static (is_next); free transfers and bank come from team_data.json. Each week: run
part 2, refresh team_data.json, then run this and replay_plans.py. The plans the replay reports are the checked ones.

    python -u -X utf8 -m fpl_model.optimizer.run_optimizer [--mode fast|deep] [--full-pool] [--constraints file.json]
        [--team file.json] [--horizon N] [--out folder]

--mode picks the solve mode (solve_modes.py, §227): how long the solver searches and how close to the optimum it must
get. The default is solve_modes.DEFAULT_MODE.

--team takes the squad from another file in team_data.json's format (the website's Solver page, team_source.py);
--horizon solves fewer weeks than HORIZON; --out writes the plans to another folder. The squad used is copied to the
plan folder as team.json, which replay_plans.py checks against.

--partial also writes each plan as soon as the solver finds it: after plan k, partial/<k>/ holds the plans found so
far (ranked by score), their solver_summary.json (with "plans_expected") and the inputs replay_plans.py needs, then
the line "[plan-ready] k <folder>" is printed. The website's solve job replays each one while the next plan solves.

In the modes OPTIMIZER_COVER names (config.py: Deep only by default since §297; §294) the bench and vice-captain are credited from each player's chance of 0
minutes (availability.py, cover.py): Fast solves are repeated, each with cover terms built from the plan before, until
the XI, bench and captain settle (at most COVER_PASSES), then the chosen mode solves once with the last terms.
cover.json in the plan folder holds those terms (replay_plans.py scores with them) and each week's summary.

--prices (or "prices": true in the constraints file, as the website's checkbox sends) takes this week's moves to be
made before tonight's price change: each first-week buy and sale gets a money credit in points from FPL's projected
progress (fpl_model/prices/tonight.py, §319). price.json in the plan folder holds the credits; replay_plans.py scores
with them.

--full-pool skips upstream's EV-per-price filter (a robustness check); output goes to a full_pool/ subfolder.
--constraints takes forced decisions, usually from optimizer_app.py: {"hold": [ids], "avoid": [ids],
"hold_week": [ids], "avoid_week": [ids] (every week, or the first week only; §322), "moves": [{"gw": 11, "out": id or null, "in": id or null}], "chips": {"wc": gw or null, "fh": .., "bb": .., "tc": ..}}.
See apply_constraints; chips are fixed weeks, never picked by the solver (chips.py, §226). Exits 3 if no plan satisfies
them.
"""
import argparse
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

from fpl_model import paths

_HERE = Path(__file__).resolve().parent
_ROOT = paths.ROOT
_DATA = paths.CURRENT
_SOLVER = _HERE / "open_fpl_solver"
sys.path.insert(0, str(_SOLVER))  # vendored solver: imported as `dev.solver`, not part of the package

from dev import solver  # noqa: E402

from fpl_model.forecast_horizon import (  # noqa: E402  (the pipeline's forecast window and week weighting, set in one place)
    HORIZON,
    TIME_DECAY,
)
from fpl_model.optimizer import (  # noqa: E402
    alternatives,
    availability,
    cover,
    solve_modes,  # noqa: E402
)
from fpl_model.optimizer import chips as chip_rules  # noqa: E402
from fpl_model.optimizer.squad_rules import BENCH_WEIGHTS  # noqa: E402
from fpl_model.prices import tonight  # noqa: E402

BASE_URL = "https://fantasy.premierleague.com/api"
LAST_GW = 38
# Upstream's minimum total xMins for the player pool is 300 over its default 8-week horizon; the brief scales it
# to the horizon (190 over 5 weeks, §148). Kept at that rate per week: 375 over 10.
XMIN_LB_PER_GW = 37.5
NOT_IN_FPL_BV = 99.9
INFEASIBLE_EXIT = 3
COVER_PASSES = solve_modes.COVER_PASSES  # Fast solves at most before the final one; each takes about a minute
COVER_OPTIONS = ("bench_weights_by_week", "vcap_weight_by_week", "lineup_bonus", "captain_bonus")
PRICE_OPTIONS = ("transfer_in_bonus", "transfer_out_bonus")  # price_terms.patch
PRICE_FILE = "price.json"
NO_CONSTRAINTS = {"hold": [], "avoid": [], "hold_week": [], "avoid_week": [], "moves": [], "chips": dict(chip_rules.NO_CHIPS), "prices": False, "previous": []}

# Every setting the brief fixes; the rest stays at upstream's comprehensive_settings.json.
OVERRIDES = {
    "horizon": HORIZON,
    "objective": "decay",
    "decay_base": TIME_DECAY,
    "ft_value": 1.5,
    "ft_value_list": {},
    "weekly_hit_limit": None,
    "no_transfer_last_gws": 0,
    "ft_use_penalty": 0,
    "itb_value": 0,
    "xmin_lb": round(XMIN_LB_PER_GW * HORIZON),
    "chip_limits": {"bb": 0, "wc": 0, "fh": 0, "tc": 0},
    "iteration_criteria": "this_gw_transfer_in_out",
    "bench_weights": dict(BENCH_WEIGHTS),
    "vcap_weight": 0.1,
    "verbose": False,
}  # gap, secs and num_iterations come from the solve mode (solve_modes.MODES)


def fetch(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def build_projection(fpl, gws, data=None):
    """predicted_points (Player, Team) -> players_current -> (Raw_Web_Name, Team_Short) -> bootstrap ID.

    data: a folder laid out like data/current to read instead (the local site's edited projections)."""
    data = _DATA if data is None else data
    points = pd.read_csv(paths.current_file("predicted_points.csv", root=data), encoding="utf-8-sig")
    assert not points.duplicated(["Player", "Team"]).any()
    weeks = [int(c) for c in points.columns if c.isdigit()]
    if not set(gws) <= set(weeks):
        raise ValueError(f"predicted_points.csv covers GW{weeks}, the plan needs GW{gws}: run part 2 first.")

    current = pd.read_csv(paths.current_file("players_current.csv", root=data), encoding="utf-8-sig")
    current = current[["Web_Name", "Raw_Web_Name", "Team_Short"]].drop_duplicates(["Web_Name", "Team_Short"])
    merged = points.merge(current, left_on=["Player", "Team"], right_on=["Web_Name", "Team_Short"], how="left", validate="1:1")
    # A part 1 run after part 2 can rename a player (a namesake joined, so fetch_bootstrap gave both initials, §5.1):
    # predicted_points still holds FPL's own name, which with the club is unique.
    renamed = merged["Raw_Web_Name"].isna()
    if renamed.any():
        raw = current.drop_duplicates(["Raw_Web_Name", "Team_Short"], keep=False).set_index(["Raw_Web_Name", "Team_Short"])
        keys = list(zip(merged.loc[renamed, "Player"], merged.loc[renamed, "Team"], strict=True))
        found = [k in raw.index for k in keys]
        merged.loc[renamed[renamed].index[found], "Raw_Web_Name"] = [k[0] for k, f in zip(keys, found, strict=True) if f]
        merged.loc[renamed[renamed].index[found], "Team_Short"] = [k[1] for k, f in zip(keys, found, strict=True) if f]

    teams = {t["id"]: t["short_name"] for t in fpl["teams"]}
    types = {1: "G", 2: "D", 3: "M", 4: "F"}
    bootstrap = pd.DataFrame(
        [
            {"ID": e["id"], "Raw_Web_Name": e["web_name"], "Team_Short": teams[e["team"]], "Live_Pos": types[e["element_type"]], "now_cost": e["now_cost"]}
            for e in fpl["elements"]
        ]
    )
    merged = merged.merge(bootstrap, on=["Raw_Web_Name", "Team_Short"], how="left", validate="1:1")
    assert merged["ID"].notna().all(), merged.loc[merged["ID"].isna(), "Player"].tolist()
    merged["ID"] = merged["ID"].astype(int)
    assert merged["ID"].is_unique and (merged["Pos"] == merged["Live_Pos"]).all()

    minutes = pd.read_csv(paths.current_file("minutes.csv", root=data), encoding="utf-8-sig")
    minutes = minutes[minutes["BV"] != NOT_IN_FPL_BV]
    # minutes.csv may be newer than the projections and list players FPL added since; those have no points to plan with.
    assert minutes["ID"].is_unique and set(merged["ID"]) <= set(minutes["ID"])
    merged = merged.merge(minutes[["ID", "Team", *[f"{w}_xMins" for w in gws]]], on="ID", how="left", suffixes=("", "_minutes"), validate="1:1")
    assert (merged["Team"] == merged["Team_minutes"]).all()

    moved = merged[(merged["Price"] * 10).round().astype(int) != merged["now_cost"]]
    print(f"Prices: {len(moved)} players moved from predicted_points.csv; live prices used.")

    out = pd.DataFrame({"ID": merged["ID"], "Name": merged["Player"], "Pos": merged["Pos"], "Team": merged["Team"], "Value": merged["now_cost"] / 10})
    for w in gws:
        out[f"{w}_Pts"] = merged[str(w)]
        out[f"{w}_xMins"] = merged[f"{w}_xMins"]
    assert out.notna().all().all()
    return out


def check_team(team, fpl, projection):
    costs = {e["id"]: e["now_cost"] for e in fpl["elements"]}
    for pick in team["picks"]:
        cost, bought = costs[pick["element"]], pick["purchase_price"]
        expected = bought + (cost - bought) // 2 if cost > bought else cost
        assert expected == pick["selling_price"], f"{pick['element']}: rule {expected}, file {pick['selling_price']}; refresh team_data.json"
    assert {p["element"] for p in team["picks"]} <= set(projection["ID"])
    active = [c["name"] for c in team["chips"] if c.get("status_for_entry") == "active"]
    assert team["transfers"]["limit"] is not None and not active, f"Chip active {active}: fix it as a chip week instead."


TEAM_FILE = paths.ROOT / "team_data.json"


def team_saved_utc(team_file=TEAM_FILE):
    """When the team file was saved: its modified time. picks_last_updated is when the picks changed."""
    return datetime.fromtimestamp(Path(team_file).stat().st_mtime, UTC)


def check_team_fresh(saved, events, now=None):
    """Free transfers, bank and picks all change at a deadline, so a file from before the latest one is stale."""
    now = now or datetime.now(UTC)
    deadlines = [datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) for e in events]
    passed = [d for d in deadlines if d <= now]
    if passed and saved < max(passed):
        raise ValueError(f"team_data.json was saved {saved:%Y-%m-%d %H:%M} UTC, before the {max(passed):%Y-%m-%d %H:%M} "
                         f"UTC deadline; refresh it.")


def forecast_start(data=None):
    """The first gameweek of predicted_points.csv: the next gameweek when part 2 ran."""
    data = _DATA if data is None else data
    points = pd.read_csv(paths.current_file("predicted_points.csv", root=data), encoding="utf-8-sig", nrows=0)
    return min(int(c) for c in points.columns if c.isdigit())


def projected_weeks(data=None):
    """The gameweeks both predicted_points.csv (points) and minutes.csv (xMins) cover."""
    data = _DATA if data is None else data
    points = pd.read_csv(paths.current_file("predicted_points.csv", root=data), encoding="utf-8-sig", nrows=0)
    minutes = pd.read_csv(paths.current_file("minutes.csv", root=data), encoding="utf-8-sig", nrows=0)
    xmins = {int(c.split("_")[0]) for c in minutes.columns if c.endswith("_xMins") and c.split("_")[0].isdigit()}
    return sorted({int(c) for c in points.columns if c.isdigit()} & xmins)


def plan_weeks(fpl, horizon=HORIZON, covered=None):
    """FPL's next gameweek onwards, up to `horizon` weeks, cut to the weeks the projections cover.

    Projections made before a deadline still serve after it: a deadline turns their first week into the past, so the
    plan starts at FPL's next gameweek and runs for the weeks left (GW16-24 from a GW15-24 forecast) until part 2 is
    rerun. This keeps the Solver working between a deadline and the next part 2 (user decision 2026-12-14).
    """
    if not 1 <= horizon <= HORIZON:
        raise ValueError(f"Horizon {horizon} is outside 1-{HORIZON}.")
    covered = set(projected_weeks() if covered is None else covered)
    next_gw = next(e["id"] for e in fpl["events"] if e["is_next"])
    if next_gw not in covered:
        span = f"GW{min(covered)}-{max(covered)}" if covered else "no gameweeks"
        raise ValueError(f"The projections cover {span}, not FPL's next gameweek GW{next_gw}: run part 2 first.")
    gws = []
    for gw in range(next_gw, min(next_gw + horizon, LAST_GW + 1)):
        if gw not in covered:
            break
        gws.append(gw)
    return gws


def load_state(team_file=TEAM_FILE, horizon=HORIZON, data=None):
    fpl = fetch(f"{BASE_URL}/bootstrap-static/")
    fixtures = fetch(f"{BASE_URL}/fixtures/")
    gws = plan_weeks(fpl, horizon, projected_weeks(data))
    with open(team_file, encoding="utf-8-sig") as f:
        team = json.load(f)
    check_team_fresh(team_saved_utc(team_file), fpl["events"])
    projection = build_projection(fpl, gws, data)
    check_team(team, fpl, projection)
    return fpl, fixtures, team, gws, projection


def validate_constraints(constraints, gws, projection, fpl=None, team=None):
    """Checks the forced decisions, normalising constraints["chips"] in place (fpl and team are needed for chips)."""
    constraints["chips"] = chip_rules.normalise(constraints.get("chips"))
    if any(constraints["chips"].values()):
        constraints["chips"] = chip_rules.validate(constraints["chips"], gws, fpl, team)
    free_hit = constraints["chips"]["fh"]
    known = set(projection["ID"])
    moves = constraints["moves"]
    chosen = [*constraints["hold"], *constraints["hold_week"], *constraints["avoid"], *constraints["avoid_week"]]
    ids = [*chosen, *[m[side] for m in moves for side in ("out", "in") if m[side] is not None]]
    if not set(ids) <= known:
        raise ValueError(f"Unknown player IDs: {sorted(set(ids) - known)}")
    if len(set(chosen)) < len(chosen):
        raise ValueError("A player can be held or avoided only once, for this week or for every week.")
    for move in moves:
        if move["gw"] not in gws or (move["out"] is None and move["in"] is None):
            raise ValueError(f"Bad planned move: {move}")
        if move["gw"] == free_hit:
            raise ValueError(f"GW{free_hit} is the Free Hit week; its moves aren't transfers: {move}")


def apply_constraints(options, constraints, gws):
    """Hold: in the squad in every planned week; hold_week: in it in the first week. Avoid: in it in no planned week;
    avoid_week: not in it in the first week. Owned or not alike, so an unowned hold is bought in the first week and an
    owned avoid is sold then (user decision 2026-12-21: this week or every week only, §322). On a Free Hit week the rule
    applies to the Free Hit squad (the solver's locked and banned rules)."""
    options["locked"] = list(constraints["hold"])
    options["locked_next_gw"] = [[p, gws[0]] for p in constraints["hold_week"]]
    options["banned"] = list(constraints["avoid"])
    options["banned_next_gw"] = [[p, gws[0]] for p in constraints["avoid_week"]]
    options["booked_transfers"] = [{"gw": m["gw"], "transfer_out": m["out"], "transfer_in": m["in"]} for m in constraints["moves"]]
    options.update(chip_rules.solver_options(constraints.get("chips")))

    # The plans must differ in a week still open to choice, or a planned move in the first GW forces pointless extra moves.
    booked = {m["gw"] for m in constraints["moves"]}
    if gws[0] in booked:
        options["iteration_criteria"] = "target_gws_transfer_in"
        options["iteration_target"] = [next((w for w in gws if w not in booked), gws[-1])]


def apply_prices(options, constraints, fpl, team, gws, out_dir):
    """With the price option on, set the first-week money credits and write price.json; otherwise remove it."""
    target = out_dir / PRICE_FILE
    if not constraints.get("prices"):
        target.unlink(missing_ok=True)
        return None
    credits = tonight.move_credits(fpl, team, gws[0])
    options["transfer_in_bonus"], options["transfer_out_bonus"] = credits["buy"], credits["sell"]
    target.write_text(json.dumps(credits, indent=1), encoding="utf-8")
    print(f"Price changes before {credits['deadline']}: 0.1M = {credits['value_per_tenth']:.2f} points; "
          f"{len(credits['chances'])} players likely to change, {len(credits['buy'])} buy and "
          f"{len(credits['sell'])} sale credits")
    return credits


PLAN_READY = "[plan-ready]"  # printed after each --partial folder is written (solver_jobs.py reads it)
SHARED_FILES = ("projection.csv", "bootstrap_static.json", "team.json", "constraints.json")


def write_plans(out_dir, results, run, expected=None):
    """plan_<rank>.csv per plan (ranked by score) and solver_summary.json; `expected` marks a partial set."""
    summary = []
    for rank, result in enumerate(sorted(results, key=lambda r: -r["score"]), start=1):
        result["picks"].to_csv(out_dir / f"plan_{rank}.csv", index=False, encoding="utf-8")
        row = {k: result[k] for k in ("score", "solve_status", "mip_gap", "ft_end", "buy", "sell", "chip")}
        summary.append({"plan": rank, **row})
    run = {**run, "plans": summary, **({"plans_expected": expected} if expected else {})}
    (out_dir / "solver_summary.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    return summary


def partial_writer(out_dir, run, expected):
    """The solver's on_solution callback for --partial: partial/<k>/ after each plan (see the module docstring)."""
    def on_solution(results):
        folder = out_dir / "partial" / str(len(results))
        folder.mkdir(parents=True, exist_ok=True)
        for name in SHARED_FILES:
            shutil.copyfile(out_dir / name, folder / name)
        if (out_dir / PRICE_FILE).exists():
            shutil.copyfile(out_dir / PRICE_FILE, folder / PRICE_FILE)
        write_plans(folder, results, run, expected)
        print(f"{PLAN_READY} {len(results)} {folder}", flush=True)
    return on_solution


def cover_inputs(projection, gws, data=None):
    """({(id, gw): chance of 0 minutes}, {(id, gw): points}, {id: G/D/M/F}, availability report) for the cover terms.

    A player FPL Review gives no fixture (none in its breakdown) plays 0 minutes when his xMins are 0; otherwise his
    chance is taken as 0.
    """
    p0, report = availability.zero_minute_probabilities(gws, _DATA if data is None else data)
    points, positions = {}, {}
    for row in projection.to_dict("records"):
        positions[row["ID"]] = row["Pos"]
        for w in gws:
            points[row["ID"], w] = float(row[f"{w}_Pts"])
            if (row["ID"], w) not in p0:
                p0[row["ID"], w] = 1.0 if row[f"{w}_xMins"] == 0 else 0.0
    return p0, points, positions, report


def plan_shape(summary):
    return {w: (s["lineup"], s["bench"], s["captain"]) for w, s in summary.items()}


def progress(text):
    """One line of the Solver page's progress text (solver_jobs.py and cloud_service.py read PROGRESS lines; §323)."""
    print(f"{solve_modes.PROGRESS} {text}", flush=True)


def solve_with_cover(data, options, mode, projection, gws, on_solution=None, exclude=(), source=None):
    """Fast passes until the plan's XI, bench and captain stop changing, then the chosen mode with the last terms.

    source: the folder the projections came from, if not data/current. Returns (results, cover record for cover.json).
    """
    p0, points, positions, report = cover_inputs(projection, gws, source)
    fast = {**options, **solve_modes.solver_options("fast")}
    passes, terms, shape = [], {}, None
    for k in range(COVER_PASSES):
        progress(f"Step 1 of 2: quick plans to see who may miss games ({k + 1} of up to {COVER_PASSES})")
        solve_modes.install(solver, "fast", exclude=exclude)
        results = solver.solve_multi_period_fpl(data, {**fast, **terms})
        if not results:
            return results, None
        terms, summary = cover.plan_terms(results[0]["picks"], p0, points, positions, gws)
        new_shape = plan_shape(summary)
        passes.append({"pass": k + 1, "score": results[0]["score"], "settled": new_shape == shape})
        print(f"Cover pass {k + 1}: score {results[0]['score']:.2f}" + (" (XI, bench and captain settled)" if new_shape == shape else ""))
        if new_shape == shape:
            break
        shape = new_shape
    progress("Step 2 of 2: finding the best plan")
    solve_modes.install(solver, mode, exclude=exclude)
    final_options = {**options, **terms}
    if on_solution:
        final_options["on_solution"] = on_solution
    results = solver.solve_multi_period_fpl(data, final_options)
    record = {"availability": report, "passes": passes, "mode": mode, "terms": cover.to_json(terms),
              "summary": {str(w): s for w, s in summary.items()}}
    return results, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-pool", action="store_true")
    parser.add_argument("--constraints", type=Path)
    parser.add_argument("--mode", choices=list(solve_modes.MODES), default=solve_modes.DEFAULT_MODE)
    parser.add_argument("--team", type=Path, default=TEAM_FILE)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--prices", action="store_true")
    parser.add_argument("--data", type=Path, help="projections to plan with, laid out like data/current (default)")
    args = parser.parse_args()
    started = time.monotonic()
    progress("Getting FPL's data and your squad ready")

    fpl, fixtures, team, gws, projection = load_state(args.team, args.horizon, args.data)
    constraints = json.loads(args.constraints.read_text(encoding="utf-8")) if args.constraints else NO_CONSTRAINTS
    constraints = {**NO_CONSTRAINTS, **constraints}
    constraints["prices"] = bool(constraints["prices"] or args.prices)
    validate_constraints(constraints, gws, projection, fpl, team)
    print(f"Chips: {chip_rules.describe(constraints['chips'])}")

    out_dir = args.out or _ROOT / "data" / "optimizer" / f"GW{gws[0]:02d}"
    if args.full_pool:
        out_dir = out_dir / "full_pool"
    out_dir.mkdir(parents=True, exist_ok=True)

    transfers = team["transfers"]
    print(f"GW{gws[0]}-{gws[-1]}: {max(0, transfers['limit'] - transfers['made'])} free transfers, bank {transfers['bank'] / 10:.1f}")
    projection.to_csv(out_dir / "projection.csv", index=False, encoding="utf-8")
    (out_dir / "bootstrap_static.json").write_text(json.dumps(fpl), encoding="utf-8")
    (out_dir / "team.json").write_text(json.dumps(team, indent=1), encoding="utf-8")

    with open(_SOLVER / "comprehensive_settings.json") as f:
        options = {**json.load(f), **OVERRIDES, "horizon": len(gws), "xmin_lb": round(XMIN_LB_PER_GW * len(gws))}
    options.update(solve_modes.solver_options(args.mode))
    constraints["previous"] = alternatives.check_previous(constraints["previous"])
    exclude = alternatives.exclusions(constraints, gws)
    solve_modes.install(solver, args.mode, exclude=exclude)
    if exclude:
        print(f"Differs from {len(exclude)} earlier plan(s) in GW{exclude[0]['gw']}")
    print(f"Solve mode: {args.mode}" + (f" (measured: {solve_modes.MEASURED[args.mode]})" if args.mode in solve_modes.MEASURED else ""))
    if args.full_pool:
        options["ev_per_price_cutoff"] = 0
    apply_constraints(options, constraints, gws)
    apply_prices(options, constraints, fpl, team, gws, out_dir)

    # Upstream's lookups go through these two; feed them the snapshot just saved so the solve and the replay see one state.
    responses = {f"{BASE_URL}/bootstrap-static/": fpl, f"{BASE_URL}/fixtures/": fixtures}
    solver.cached_request = responses.__getitem__
    solver.read_data = lambda _options: projection.copy()

    data = solver.prep_data(team, options)
    (out_dir / "constraints.json").write_text(json.dumps(constraints, indent=2), encoding="utf-8")
    run = {"mode": args.mode, "measured": solve_modes.MEASURED.get(args.mode), "pool_size": len(data["merged_data"]), "team_file": str(args.team), "team_data_saved_utc": team_saved_utc(args.team).isoformat(),
           "settings": {k: v for k, v in options.items() if k not in PRICE_OPTIONS}}
    if args.data:
        run["data"] = str(args.data)  # replay_plans.py checks the plan's points against the same projections
    if args.partial:
        shutil.rmtree(out_dir / "partial", ignore_errors=True)
        options["on_solution"] = partial_writer(out_dir, run, options.get("num_iterations", 1))
    use_cover = solve_modes.cover_on(args.mode)
    run["cover"] = bool(use_cover)
    run["prices"] = bool(constraints["prices"])
    prepared = time.monotonic()
    if use_cover:
        on_solution = options.pop("on_solution", None)
        results, record = solve_with_cover(data, options, args.mode, projection, gws, on_solution, exclude, args.data)
        if record:
            (out_dir / "cover.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            run["cover_passes"] = len(record["passes"])
    else:
        (out_dir / "cover.json").unlink(missing_ok=True)
        progress("Finding the plan")
        results = solver.solve_multi_period_fpl(data, options)
    options.pop("on_solution", None)
    if not results:
        print("No plan satisfies these constraints.")
        sys.exit(INFEASIBLE_EXIT)

    # Seconds per phase (§319 addendum): fetching and building, then the cover passes and the mode's own solve together.
    run["seconds"] = {"prepare": round(prepared - started, 1), "solve": round(time.monotonic() - prepared, 1)}
    settings = {k: v for k, v in options.items() if k not in (*COVER_OPTIONS, *PRICE_OPTIONS)}
    for row in write_plans(out_dir, results, {**run, "settings": settings}):
        print({k: v for k, v in row.items() if k != "plan"})


if __name__ == "__main__":
    main()
