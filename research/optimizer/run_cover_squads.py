"""Runs the overnight cover test's solves (protocol in data/validation/solver_cover_overnight_20261215/protocol.md).

    python -u -X utf8 -m research.optimizer.run_cover_squads <entry> [<entry> ...]

For each entry, in turn: rebuilds the squad from its ID (fresh selling prices) and checks the 15 players and the free
transfers equal the drawn squad (protocol rule 6); then solves both arms at once in Deep (OPTIMIZER_COVER 0 and 1,
`--team`, `--out solves/<entry>/<arm>`), each logged to solves/<entry>/<arm>.log; then replays both plans. Records the
projection's hash and each solve's time in solves/<entry>/run.json. A squad whose solve or replay fails is reported
and the next one starts.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime

import pandas as pd

from fpl_model import paths
from fpl_model.optimizer import team_source
from research.optimizer.draw_cover_squads import OUT, make_fetch

ARMS = {"control": "off", "cover": "deep"}  # OPTIMIZER_COVER values (were 0 / 1 before §297)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def rebuild(entry, folder):
    drawn = json.loads((OUT / "teams" / f"{entry}.json").read_text(encoding="utf-8"))
    fresh = team_source.team_from_id(entry, make_fetch())
    same_players = {p["element"] for p in fresh["picks"]} == {p["element"] for p in drawn["picks"]}
    same_fts = fresh["transfers"]["limit"] == drawn["transfers"]["limit"]
    if not (same_players and same_fts):
        raise SystemExit(f"{entry}: squad changed since the draw (players same: {same_players}, FTs same: {same_fts}); "
                         "replace it by the protocol's rule 6.")
    team_file = folder / "team.json"
    team_file.write_text(json.dumps(fresh, indent=1), encoding="utf-8")
    return team_file


def run_entry(entry):
    folder = OUT / "solves" / str(entry)
    folder.mkdir(parents=True, exist_ok=True)
    team_file = rebuild(entry, folder)
    record = {"entry": entry, "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
              "predicted_points_sha": sha(paths.current_file("predicted_points.csv")),
              "breakdown_sha": sha(paths.current_file("fplreview_minutes_breakdown.csv")), "arms": {}}
    procs = {}
    for arm, flag in ARMS.items():
        env = {**os.environ, "OPTIMIZER_COVER": flag}
        log = open(folder / f"{arm}.log", "w", encoding="utf-8")
        cmd = [sys.executable, "-u", "-X", "utf8", "-m", "fpl_model.optimizer.run_optimizer", "--mode", "deep",
               "--team", str(team_file), "--out", str(folder / arm)]
        procs[arm] = (subprocess.Popen(cmd, cwd=paths.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log, time.time())
    for arm, (proc, log, start) in procs.items():
        code = proc.wait()
        log.close()
        record["arms"][arm] = {"exit": code, "minutes": round((time.time() - start) / 60, 1)}
    for arm in ARMS:
        if record["arms"][arm]["exit"] != 0:
            continue
        with open(folder / f"{arm}_replay.log", "w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, "-X", "utf8", "-m", "fpl_model.optimizer.replay_plans", str(folder / arm)],
                                  cwd=paths.ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        record["arms"][arm]["replay_exit"] = code
    record["finished_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    (folder / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record), flush=True)


def main():
    """Entries as arguments; `--order-file F` appends F's `entry` column; `--hours H` starts no squad after H hours."""
    args, entries, hours = sys.argv[1:], [], None
    while args:
        a = args.pop(0)
        if a == "--order-file":
            entries += [int(e) for e in pd.read_csv(args.pop(0))["entry"]]
        elif a == "--hours":
            hours = float(args.pop(0))
        else:
            entries.append(int(a))
    start = time.time()
    for entry in entries:
        if (OUT / "solves" / str(entry) / "run.json").exists():
            continue
        if hours is not None and time.time() - start > hours * 3600:
            print(f"Stopped by the clock after {hours} h; next would have been {entry}.", flush=True)
            break
        try:
            run_entry(entry)
        except SystemExit as stop:
            print(stop, flush=True)


if __name__ == "__main__":
    main()
