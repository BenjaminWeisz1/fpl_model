"""Solve jobs for the website's Solver page (website_plan.md step 5, §228): one at a time, in the background.

A job writes the request's squad and forced decisions to data/optimizer/site/, runs run_optimizer.py (--team,
--horizon, --mode, --constraints, --out) and then replay_plans.py on that folder, so the plans the page shows are the
replay-checked ones. Each run replaces the folder's plans. The page polls status(); the solver's [progress] lines
(solve_modes.py) say which plan is being solved. A job is stopped at solve_modes.time_limit(mode), or by cancel().

Plans are shown as they finish: run_optimizer.py --partial writes partial/<k>/ after plan k and says so with a
[plan-ready] line; the job replays that folder in the background (newest only, one at a time) and, once it passes,
status() reports "partial": k and plans_page() serves its plans.html, whose unfinished plans are loading columns.
The final replay of the whole folder replaces it when the run is done. A run stopped (cancelled or at its time limit)
after k plans keeps them: the newest partial folder is replayed once more without its loading columns, and status()
reports "stopped" with "partial": k. A run that fails after k plans (a solver error, or the final replay check) keeps
them the same way: "failed" with "partial": k and plans_page() serving them.
"""
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from fpl_model import paths
from fpl_model.forecast_horizon import HORIZON
from fpl_model.optimizer import alternatives, run_optimizer, solve_modes, team_source
from fpl_model.optimizer import chips as chip_rules

_ROOT = paths.ROOT
FOLDER = paths.OPTIMIZER / "site"
TEAM_FILE = paths.OPTIMIZER / "site" / "request_team.json"
CONSTRAINTS_FILE = paths.OPTIMIZER / "site" / "request_constraints.json"
KEEP_LINES = 40
PAGE_HORIZON = 6  # weeks the Solver page selects at first; the projections cover HORIZON (user decision 2026-12-16)
STATE_CACHE_SECONDS = 300
# Files a run writes; cleared before each run so an older run's plan_3 never sits beside a one-plan run
RUN_FILES = ("plan_*.csv", "solver_summary.json", "plans.md", "plans.html", "plan.json", "verification.json", "constraints.json",
             "projection.csv", "bootstrap_static.json", "team.json")


def mode_info():
    return [{"name": m, "measured": solve_modes.MEASURED[m],
             "plans": solve_modes.solver_options(m)["num_iterations"], "limit_s": solve_modes.time_limit(m),
             "solver_s": solve_modes.solver_options(m)["secs"],
             "minutes": {h: solve_modes.run_minutes(m, h) for h in range(1, HORIZON + 1)}}
            for m in solve_modes.MODES]


_cache = {"at": 0, "value": None}
_projections = None  # a folder laid out like data/current to plan with instead (the local site's edits)


def use_projections(folder):
    """Plan with the projections in `folder` (None: data/current's own) from now on; a running solve keeps its copy."""
    global _projections
    _projections = folder
    _cache["value"] = None


def page_state():
    """Weeks, modes and the player list for the hold / avoid / move pickers (no squad needed)."""
    if _cache["value"] and time.time() - _cache["at"] < STATE_CACHE_SECONDS:
        return _cache["value"]
    try:
        fpl = run_optimizer.fetch(f"{run_optimizer.BASE_URL}/bootstrap-static/")
        gws = run_optimizer.plan_weeks(fpl)
        projection = run_optimizer.build_projection(fpl, gws, _projections)
        projected_from = run_optimizer.forecast_start()
    except (AssertionError, ValueError, OSError, KeyError) as error:
        return {"error": str(error) or type(error).__name__}
    live = {e["id"]: e for e in fpl["elements"]}
    totals = projection[[f"{w}_Pts" for w in gws]].sum(axis=1)
    players = [{"id": int(r["ID"]), "name": live[r["ID"]]["web_name"], "team": r["Team"], "pos": r["Pos"],
                "price": float(r["Value"]), "xp": round(float(t), 1)} for r, t in zip(projection.to_dict("records"), totals, strict=True)]
    players.sort(key=lambda p: -p["xp"])
    value = {"gws": gws, "horizon": min(PAGE_HORIZON, len(gws)), "projected_from": projected_from, "modes": mode_info(), "default_mode": solve_modes.DEFAULT_MODE,
             "chips": [{"key": c, "label": chip_rules.LABELS[c]} for c in chip_rules.CHIPS], "players": players,
             "last": last_result()}
    _cache.update(at=time.time(), value=value)
    return value


def load_team(request, allow_file=True):
    """{"id": n, "changes": {...}} | {"file": true} -> the squad, a summary for the page, and the chip weeks open.
    changes (optional) is what FPL hides until the deadline: team_source.apply_changes, plus the chip already played,
    which leaves that chip this week only and the others every week but this one.
    allow_file=False (the cloud service) refuses team_data.json, which only exists on the user's PC."""
    fpl = run_optimizer.fetch(f"{run_optimizer.BASE_URL}/bootstrap-static/")
    gws = run_optimizer.plan_weeks(fpl)
    if request.get("id") not in (None, ""):
        if not str(request["id"]).isdigit():
            raise team_source.TeamError("An FPL team ID is a number (the one in your team's points-page URL).")
        team = team_source.team_from_id(int(request["id"]), run_optimizer.fetch)
        source = f"FPL team {int(request['id'])}, rebuilt from public data"
    elif request.get("file") and not allow_file:
        raise team_source.TeamError("team_data.json is only available on the local site; give a team ID.")
    elif request.get("file"):
        team = json.loads(run_optimizer.TEAM_FILE.read_text(encoding="utf-8-sig"))
        run_optimizer.check_team_fresh(run_optimizer.team_saved_utc(), fpl["events"])
        source = f"team_data.json, saved {run_optimizer.team_saved_utc():%Y-%m-%d %H:%M} UTC"
    else:
        raise team_source.TeamError("Give your FPL team ID.")
    changes = request.get("changes") or {}
    if changes:
        team = team_source.apply_changes(team, changes, fpl)
    chip = changes.get("chip")
    chip_weeks = team_source.chip_weeks(team, fpl, gws)
    chips_now = [c for c, weeks in chip_weeks.items() if gws[0] in weeks]
    if chip:
        if chip not in chips_now:
            raise team_source.TeamError(f"The {chip_rules.LABELS[chip]} isn't available in GW{gws[0]}.")
        chip_weeks = {c: [gws[0]] if c == chip else [w for w in weeks if w != gws[0]] for c, weeks in chip_weeks.items()}
    projection = run_optimizer.build_projection(fpl, gws, _projections)
    try:
        run_optimizer.check_team(team, fpl, projection)
    except AssertionError as error:
        raise team_source.TeamError(f"The squad fails a check: {error}") from error
    live = {e["id"]: e for e in fpl["elements"]}
    clubs = {t["id"]: t["short_name"] for t in fpl["teams"]}
    xp = dict(zip(projection["ID"], projection[[f"{w}_Pts" for w in gws]].sum(axis=1), strict=True))
    squad = [{"id": p["element"], "name": live[p["element"]]["web_name"], "team": clubs[live[p["element"]]["team"]],
              "pos": "GDMF"[live[p["element"]]["element_type"] - 1], "sell": p["selling_price"] / 10,
              "now": live[p["element"]]["now_cost"] / 10, "xp": round(float(xp[p["element"]]), 1)} for p in team["picks"]]
    squad.sort(key=lambda p: ("GDMF".index(p["pos"]), -p["xp"]))
    transfers = team["transfers"]
    return {"team": team, "source": source, "squad": squad, "bank": transfers["bank"] / 10,
            "fts": max(0, transfers["limit"] - transfers["made"]), "made": transfers["made"],
            "chip_weeks": chip_weeks, "chips_now": chips_now, "chip": chip, "warnings": team.get("warnings", [])}


INFEASIBLE_MESSAGE = ("No plan satisfies these decisions. Check for a planned move that clashes with a hold, the budget, "
                      "the 3-per-club limit, or a player you don't own in that week.")


def infeasible_message(constraints):
    """Why no plan was found: for a request that asks for another plan, that none is left."""
    return alternatives.none_left(constraints) if constraints.get("previous") else INFEASIBLE_MESSAGE


def error_tail(lines, n=8):
    """A Python error's own message when a step ended with one (e.g. a chip week outside the horizon), else the last
    lines of output."""
    lines = [line for line in lines if line.strip() and not line.startswith(solve_modes.PROGRESS)]
    error = re.match(r"^(?:\w+\.)*(?:ValueError|AssertionError|TeamError): (.*)$", lines[-1]) if lines else None
    return error.group(1) if error else "\n".join(lines[-n:])


def check_request(request):
    """A solve request -> (mode, horizon, team, constraints); raises ValueError with the message the page shows.
    Shared with the cloud service (cloud_service.py, §283)."""
    mode = request.get("mode", solve_modes.DEFAULT_MODE)
    if mode not in solve_modes.MODES:
        raise ValueError(f"Unknown solve mode {mode}.")
    horizon = request.get("horizon", HORIZON)
    if not isinstance(horizon, int) or not 1 <= horizon <= HORIZON:
        raise ValueError(f"Horizon must be 1-{HORIZON}.")
    team = request.get("team")
    if not team:
        raise ValueError("Load a team first.")
    constraints = {"hold": request.get("hold", []), "avoid": request.get("avoid", []),
                   "hold_week": request.get("hold_week", []), "avoid_week": request.get("avoid_week", []),
                   "moves": request.get("moves", []), "chips": request.get("chips", {}),
                   "prices": bool(request.get("prices", False)),
                   "previous": alternatives.check_previous(request.get("previous", []))}
    return mode, horizon, team, constraints


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.state = {"status": "idle"}
        self.partial_html = None   # the newest replayed partial plans.html of the running job
        self._pending = None       # (run token, plan count, folder) waiting to be replayed
        self._replaying = False

    def status(self):
        with self.lock:
            state = dict(self.state)
        if state.get("started"):
            state["elapsed_s"] = round((state.get("finished") or time.time()) - state["started"])
        return state

    def _set(self, **values):
        with self.lock:
            self.state.update(values)

    def _line(self, line):
        with self.lock:
            lines = self.state.setdefault("lines", [])
            lines.append(line)
            del lines[:-KEEP_LINES]
            if line.startswith(solve_modes.PROGRESS):
                self.state["progress"] = line[len(solve_modes.PROGRESS):].strip()
            ready = line.startswith(run_optimizer.PLAN_READY) and self.state.get("plans", 1) > 1
            if ready:
                _, count, folder = line.split(maxsplit=2)
                self._pending = (self.state["started"], int(count), Path(folder))
                start = not self._replaying
                self._replaying = True
        if ready and start:
            threading.Thread(target=self._replay_partials, daemon=True).start()

    def _replay_partials(self):
        """Replay the newest partial folder until none is waiting; publish each that passes."""
        while True:
            with self.lock:
                job = self._pending
                self._pending = None
                if job is None:
                    self._replaying = False
                    return
            token, count, folder = job
            done = subprocess.run([sys.executable, "-W", "ignore", "-X", "utf8", "-m", "fpl_model.optimizer.replay_plans", str(folder)],
                                  cwd=_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            with self.lock:
                current = self.state.get("started") == token and self.state["status"] == "running"
                if current and done.returncode == 0 and count > self.state.get("partial", 0):
                    self.state["partial"] = count
                    self.partial_html = folder / "plans.html"

    def plans_page(self):
        """The plans.html to show: the newest checked partial one while a run is going or after it was stopped, else
        the folder's."""
        with self.lock:
            if self.state["status"] in ("running", "stopped", "failed") and self.partial_html:
                return self.partial_html
        return FOLDER / "plans.html"

    def plan_data(self):
        """The plan.json the Solver page draws (replay_plans.site_plan, §282): beside the plans.html plans_page() picks."""
        return self.plans_page().with_name("plan.json")

    def _keep_partial(self):
        """After a stop: replay the newest partial folder as a finished set (no loading columns); returns the number of
        plans kept, 0 if there are none or they fail the check."""
        for _ in range(600):  # let a partial replay still running finish first; it writes into the same folders
            with self.lock:
                if not self._replaying:
                    break
            time.sleep(0.1)
        folders = sorted((f for f in (FOLDER / "partial").glob("*") if f.name.isdigit() and (f / "solver_summary.json").exists()), key=lambda f: int(f.name))
        if not folders:
            return 0
        folder = folders[-1]
        summary_file = folder / "solver_summary.json"
        run = json.loads(summary_file.read_text(encoding="utf-8"))
        run.pop("plans_expected", None)
        summary_file.write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
        done = subprocess.run([sys.executable, "-W", "ignore", "-X", "utf8", "-m", "fpl_model.optimizer.replay_plans", str(folder)],
                              cwd=_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if done.returncode != 0:
            return 0
        with self.lock:
            self.partial_html = folder / "plans.html"
        return len(run["plans"])

    def _failed(self, message):
        """End a failed run, keeping any plans it had already solved and replay-checked."""
        kept = self._keep_partial()
        return self._set(status="failed", partial=kept, finished=time.time(), message=message + (
            f"\nThe {kept} plan{'' if kept == 1 else 's'} solved before it are shown below." if kept else ""))

    def _stopped(self):
        """End a stopped run, keeping any plans it had already solved."""
        why = self.state["stopped"]
        kept = self._keep_partial()
        if kept:
            return self._set(status="stopped", partial=kept, finished=time.time(),
                             message=f"Stopped ({why}) after {kept} plan{'' if kept == 1 else 's'}.")
        return self._set(status="failed", message=f"Stopped ({why}) before any plan was solved.", finished=time.time())

    def start(self, request):
        """Validate the request and start the run; returns None, or the reason it can't start."""
        try:
            mode, horizon, team, constraints = check_request(request)
        except ValueError as error:
            return str(error)
        with self.lock:
            if self.state["status"] == "running":
                return "A solve is already running."
            self.state = {"status": "running", "mode": mode, "horizon": horizon, "started": time.time(),
                          "limit_s": solve_modes.time_limit(mode), "plans": solve_modes.solver_options(mode)["num_iterations"],
                          "progress": "Getting FPL's data and your squad ready", "lines": [], "partial": 0}
            self.partial_html = None
            self._pending = None
        try:
            source = self._prepare(team, constraints)
        except OSError as error:  # e.g. a file open in Excel; the job must not stay "running" with nothing behind it
            message = f"The solve couldn't start: {error}"
            self._set(status="failed", finished=time.time(), message=message)
            return message
        threading.Thread(target=self._run, args=(mode, horizon, infeasible_message(constraints), source), daemon=True).start()
        return None

    def _prepare(self, team, constraints):
        """Clear the last run's files and write this one's; returns run_optimizer's arguments for edited projections."""
        FOLDER.mkdir(parents=True, exist_ok=True)
        for pattern in RUN_FILES:
            for path in FOLDER.glob(pattern):
                path.unlink()
        shutil.rmtree(FOLDER / "partial", ignore_errors=True)
        shutil.rmtree(FOLDER / "projections", ignore_errors=True)
        source = []
        if _projections:  # a copy, so an edit made during the solve can't change what its plan is checked against
            # Windows can leave the old folder behind, emptied, while another program (OneDrive) has it open.
            shutil.copytree(_projections, FOLDER / "projections", dirs_exist_ok=True)
            source = ["--data", str(FOLDER / "projections")]
        TEAM_FILE.write_text(json.dumps(team, indent=1), encoding="utf-8")
        CONSTRAINTS_FILE.write_text(json.dumps(constraints), encoding="utf-8")
        return source

    def _step(self, args, deadline):
        command = [sys.executable, "-W", "ignore", "-u", "-X", "utf8", *args]
        self.process = subprocess.Popen(command, cwd=_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace")
        if self.state.get("stopped"):  # cancelled before this process existed
            self._kill(self.state["stopped"])
        timer = threading.Timer(max(1.0, deadline - time.time()), self._kill, args=("time limit",))
        timer.start()
        try:
            for line in self.process.stdout:
                self._line(line.rstrip())
            return self.process.wait()
        finally:
            timer.cancel()

    def _run(self, mode, horizon, infeasible=INFEASIBLE_MESSAGE, source=()):
        deadline = time.time() + solve_modes.time_limit(mode)
        try:
            code = self._step(["-m", "fpl_model.optimizer.run_optimizer", "--team", str(TEAM_FILE), "--horizon", str(horizon),
                               "--mode", mode, "--constraints", str(CONSTRAINTS_FILE), "--out", str(FOLDER), "--partial", *source], deadline)
            if self.state.get("stopped"):
                return self._stopped()
            if code == run_optimizer.INFEASIBLE_EXIT:
                return self._set(status="failed", finished=time.time(), message=infeasible)
            if code != 0:
                return self._failed("The solve failed: " + self._tail())
            self._set(progress="Checking the plan")
            code = self._step(["-m", "fpl_model.optimizer.replay_plans", str(FOLDER)], deadline)
            if self.state.get("stopped"):
                return self._stopped()
            if code != 0:
                return self._failed("The plans failed the replay check:\n" + self._tail())
            self._set(status="done", finished=time.time(), progress="done", last=last_result())
            _cache["value"] = None
        except Exception as error:  # noqa: BLE001  (the page must hear about any failure)
            self._set(status="failed", finished=time.time(), message=f"{type(error).__name__}: {error}")
        finally:
            self.process = None

    def _tail(self, n=8):
        with self.lock:
            lines = list(self.state.get("lines", []))
        return error_tail(lines, n)

    def _kill(self, why):
        process = self.process
        if process and process.poll() is None:
            self._set(stopped=why)
            # the whole tree: a process-per-plan mode has children
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)

    def cancel(self):
        with self.lock:
            if self.state["status"] != "running":
                return "No solve is running."
            self.state.update(stopped="cancelled", progress="Stopping")  # _step sees it if no process is up yet
        self._kill("cancelled")
        return None


def last_result():
    """The latest replay-checked run in FOLDER, or None."""
    summary, html = FOLDER / "solver_summary.json", FOLDER / "plan.json"
    if not (summary.exists() and html.exists()) or html.stat().st_mtime < summary.stat().st_mtime:
        return None
    run = json.loads(summary.read_text(encoding="utf-8"))
    projection_weeks = sorted(int(c.split("_")[0]) for c in (FOLDER / "projection.csv").read_text(encoding="utf-8").split("\n", 1)[0].split(",") if c.endswith("_Pts"))
    return {"mode": run.get("mode"), "gws": [projection_weeks[0], projection_weeks[-1]], "plans": len(run["plans"]),
            "solved_utc": datetime.fromtimestamp(html.stat().st_mtime, UTC).strftime("%Y-%m-%d %H:%M")}


JOB = Job()
