"""Times Deep solves on the public Solver (Cloud Run) for squads the PC timing also solves (time_deep_by_horizon.py).

    python -u -X utf8 -m research.optimizer.time_deep_cloud <entry>:<horizon> [...]

One solve at a time, so one of the service's two solve slots stays free for visitors. Each squad is rebuilt from its
public pages, sent as the page sends it (Deep, no chips, no forced decisions), and the stream read to its end.
Appends to data/validation/solver_timing_20261221/cloud_results.csv: entry, horizon, the service's elapsed seconds,
outcome, whether the plan was proven best and its gap.
"""
import csv
import json
import sys
import urllib.request

from fpl_model import paths
from fpl_model.optimizer import team_source
from research.optimizer.draw_cover_squads import make_fetch
from research.optimizer.time_deep_by_horizon import OUT

FIELDS = ("entry", "horizon", "elapsed_s", "outcome", "proven", "gap", "message")


def solve(url, team, horizon):
    body = json.dumps({"team": team, "horizon": horizon, "mode": "deep", "chips": {}, "hold": [], "avoid": [],
                       "moves": []}).encode()
    request = urllib.request.Request(f"{url}/api/solver/solve", data=body, headers={"Content-Type": "application/json"})
    last = {}
    with urllib.request.urlopen(request, timeout=3700) as response:
        for line in response:
            if line.strip():
                last = json.loads(line)
    return last


def main():
    url = json.loads((paths.CLOUD / "solver_api.json").read_text(encoding="utf-8"))["solve"]
    fetch = make_fetch()
    out = OUT / "cloud_results.csv"
    new = not out.exists()
    for item in sys.argv[1:]:
        entry, horizon = (int(x) for x in item.split(":"))
        last = solve(url, team_source.team_from_id(entry, fetch), horizon)
        plan = last.get("plan") or {}
        row = {"entry": entry, "horizon": horizon, "elapsed_s": last.get("elapsed_s"), "outcome": last.get("event"),
               "proven": plan.get("proven"), "gap": plan.get("gap"), "message": last.get("message")}
        with open(out, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            if new:
                writer.writeheader()
                new = False
            writer.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()
