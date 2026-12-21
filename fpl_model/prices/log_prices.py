"""Save an hourly copy of every player's price and transfer figures, the history the price-change model is fitted on.

    python -u -X utf8 -m fpl_model.prices.log_prices [--out DIR]

Each run fetches FPL's bootstrap-static once and writes one gzipped CSV, <out>/<season>/<UTC time>.csv.gz, one row per
player: price and this gameweek's and the season's changes, ownership, net transfers this gameweek and in total,
status and chance of playing, FPL's own price-change progress (percent, hourly rate, lock, calibrating) and its
projected progress and likelihood at the next three price-change deadlines (midnight UTC), plus the run's time, FPL's
total managers, the current gameweek, the deadlines and when FPL last updated progress (about every 15 minutes). Files are never
rewritten, so a local log and the cloud log can be merged by file name.

Run hourly by two schedulers (PRICES.md): Cloud Scheduler starting the Cloud Run job fpl-price-logger, which writes to
a Cloud Storage bucket mounted at /mnt/prices (tools/deploy_price_logger.py), and a Windows scheduled task on the
user's PC writing to data/raw/fpl_prices/. The cloud image holds only this module, so it imports nothing else from
the package except paths, and the season comes from bootstrap-static (the calendar year of GW1's deadline, as
league_rates.current_season) rather than from data/current.

A failed fetch (FPL answers "The game is being updated" while prices change) exits non-zero; the next hour tries
again. Every run appends one line to <out>/runs.log.
"""
import argparse
import csv
import gzip
import io
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import requests

from fpl_model import paths

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
DEFAULT_OUT = paths.FPL_PRICES
PLAYER_FIELDS = (
    "id", "web_name", "team", "element_type", "status", "chance_of_playing_next_round",
    "now_cost", "cost_change_event", "cost_change_event_fall", "cost_change_start",
    "selected_by_percent", "transfers_in", "transfers_out", "transfers_in_event", "transfers_out_event",
    "price_change_percent", "price_change_hourly_rate", "price_change_locked_until", "price_change_calibrating",
)
PROJECTIONS = 3  # FPL projects progress at its next three price-change deadlines (offsets 0-2)
PROJECTION_FIELDS = tuple(f"proj{k}_{f}" for k in range(PROJECTIONS) for f in ("percent", "likelihood"))
RUN_FIELDS = ("fetched_utc", "season", "current_event", "total_players", "price_change_last_updated",
              *(f"deadline{k}" for k in range(PROJECTIONS)))
MIN_PLAYERS = 400  # a full game lists 600-850; fewer means a broken answer


def season_of(fpl):
    """The calendar year of GW1's deadline: 2026 for 2026/27 (the convention of league_rates.current_season)."""
    first = min(fpl["events"], key=lambda e: e["id"])
    return int(first["deadline_time"][:4])


def current_event(fpl):
    """The gameweek whose deadline has passed most recently, or 0 before GW1."""
    return next((e["id"] for e in fpl["events"] if e["is_current"]), 0)


def snapshot_rows(fpl, fetched):
    """One row per player: the run's fields, then PLAYER_FIELDS as FPL gives them."""
    if len(fpl.get("elements", [])) < MIN_PLAYERS:
        raise ValueError(f"bootstrap-static listed {len(fpl.get('elements', []))} players, expected at least {MIN_PLAYERS}")
    config = fpl.get("game_config", {})
    deadlines = config.get("settings", {}).get("price_change_deadlines", [])
    run = {"fetched_utc": fetched.strftime("%Y-%m-%dT%H:%M:%SZ"), "season": season_of(fpl),
           "current_event": current_event(fpl), "total_players": fpl["total_players"],
           "price_change_last_updated": config.get("status", {}).get("price_change_last_updated"),
           **{f"deadline{k}": deadlines[k] if k < len(deadlines) else None for k in range(PROJECTIONS)}}
    return [{**run, **{f: e.get(f) for f in PLAYER_FIELDS}, **projection_columns(e)} for e in fpl["elements"]]


def projection_columns(element):
    """FPL's projected progress and likelihood (-5 to 5) at each of the next deadlines, by offset."""
    by_offset = {p["offset"]: p for p in element.get("price_change_projections") or []}
    return {f"proj{k}_{f}": by_offset.get(k, {}).get("projected_percent" if f == "percent" else f)
            for k in range(PROJECTIONS) for f in ("percent", "likelihood")}


def to_csv_gz(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=[*RUN_FIELDS, *PLAYER_FIELDS, *PROJECTION_FIELDS], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(text.getvalue().encode("utf-8"), mtime=0)


def write_snapshot(out, fpl, fetched):
    """Write <out>/<season>/<time>.csv.gz through a temporary name; an existing file is never replaced."""
    target = Path(out) / str(season_of(fpl)) / f"{fetched:%Y%m%dT%H%M%SZ}.csv.gz"
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(to_csv_gz(snapshot_rows(fpl, fetched)))
    os.replace(tmp, target)
    return target


def log_line(out, text):
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "runs.log", "a", encoding="utf-8") as f:
        f.write(text + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="folder to write to (default data/raw/fpl_prices)")
    args = parser.parse_args(argv)
    fetched = datetime.now(UTC)
    try:
        response = requests.get(BOOTSTRAP_URL, timeout=60)
        response.raise_for_status()
        target = write_snapshot(args.out, response.json(), fetched)
    except Exception as error:  # noqa: BLE001  (logged, then the run fails so the scheduler records it)
        log_line(args.out, f"{fetched:%Y-%m-%dT%H:%M:%SZ} FAILED {type(error).__name__}: {error}")
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    log_line(args.out, f"{fetched:%Y-%m-%dT%H:%M:%SZ} ok {target.name}")
    print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
