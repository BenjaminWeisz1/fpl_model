"""How long a Deep solve takes by horizon, run as the public Solver runs it (§319 addendum, AGENDA "Solver page").

    python -u -X utf8 -m research.optimizer.time_deep_by_horizon [--entries 5] [--horizons 2,4,6,8,10]

The cloud's own log (all solves since 2026-12-11) has Deep with cover at 6 weeks only, and 10 weeks only from before
cover was adopted. This fills the other horizons on the PC under Cloud Run's conditions: one solve at a time, HiGHS
limited to 2 threads (SOLVER_THREADS=2, the cloud image's setting), Deep with cover (the default), no chips, no
forced decisions, no price option. Squads: the first --entries IDs of the cover test's fixed random order
(solver_cover_overnight_20261215/random_order.csv), each rebuilt now from its public pages (team_source), so their
free transfers and bank are today's; the squads themselves don't matter, only that they are ordinary ones.

Writes data/validation/solver_timing_20261221/: teams/<entry>.json, solves/<entry>_h<n>/ (the plan folder and
solve.log), and results.csv, one row per solve as it finishes: entry, horizon, wall seconds, run_optimizer's phase
seconds, status, gap, cover passes, pool size, replay exit. A solve stopped by Deep's own 1,800 s limit is kept with
its status.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import pandas as pd

from fpl_model import paths
from fpl_model.optimizer import team_source
from research.optimizer.draw_cover_squads import OUT as COVER_TEST
from research.optimizer.draw_cover_squads import make_fetch

OUT = paths.VALIDATION / "solver_timing_20261221"
FIELDS = ("entry", "horizon", "wall_s", "prepare_s", "solve_s", "status", "gap", "cover_passes", "pool", "solve_exit",
          "replay_exit")


def run(cmd, log, env):
    with open(log, "a", encoding="utf-8") as f:
        return subprocess.run(cmd, cwd=paths.ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--entries", type=int, default=5)
    parser.add_argument("--horizons", default="2,4,6,8,10")
    args = parser.parse_args()
    horizons = [int(h) for h in args.horizons.split(",")]
    entries = pd.read_csv(COVER_TEST / "random_order.csv").sort_values("order")["entry"].head(args.entries).tolist()
    (OUT / "teams").mkdir(parents=True, exist_ok=True)
    (OUT / "solves").mkdir(parents=True, exist_ok=True)
    results = OUT / "results.csv"
    done = set()
    if results.exists():
        done = {(int(r["entry"]), int(r["horizon"])) for r in csv.DictReader(open(results, encoding="utf-8"))}
    else:
        with open(results, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(FIELDS)
    fetch = make_fetch()
    env = {**os.environ, "SOLVER_THREADS": "2"}
    for entry in entries:
        team_file = OUT / "teams" / f"{entry}.json"
        if not team_file.exists():
            team_file.write_text(json.dumps(team_source.team_from_id(entry, fetch), indent=1), encoding="utf-8")
        for horizon in horizons:
            if (entry, horizon) in done:
                continue
            folder = OUT / "solves" / f"{entry}_h{horizon}"
            folder.mkdir(parents=True, exist_ok=True)
            log = folder / "solve.log"
            start = time.monotonic()
            solve_exit = run([sys.executable, "-u", "-X", "utf8", "-m", "fpl_model.optimizer.run_optimizer", "--mode",
                              "deep", "--team", str(team_file), "--horizon", str(horizon), "--out", str(folder)], log, env)
            replay_exit = run([sys.executable, "-u", "-X", "utf8", "-m", "fpl_model.optimizer.replay_plans", str(folder)],
                              log, env) if solve_exit == 0 else None
            wall = round(time.monotonic() - start, 1)
            summary = json.loads((folder / "solver_summary.json").read_text(encoding="utf-8")) if solve_exit == 0 else {}
            plan = (summary.get("plans") or [{}])[0]
            row = {"entry": entry, "horizon": horizon, "wall_s": wall,
                   "prepare_s": summary.get("seconds", {}).get("prepare"), "solve_s": summary.get("seconds", {}).get("solve"),
                   "status": plan.get("solve_status"), "gap": plan.get("mip_gap"), "cover_passes": summary.get("cover_passes"),
                   "pool": summary.get("pool_size"), "solve_exit": solve_exit, "replay_exit": replay_exit}
            with open(results, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, FIELDS).writerow(row)
            print(row, flush=True)


if __name__ == "__main__":
    main()
