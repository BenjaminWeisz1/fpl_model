"""Draws and selects the squads for the overnight cover test (protocol in
data/validation/solver_cover_overnight_20261215/protocol.md, pre-registered 2026-12-15).

    python -u -X utf8 -m research.optimizer.draw_cover_squads draw     # ~300 entries from FPL, resumable
    python -u -X utf8 -m research.optimizer.draw_cover_squads select   # the 12, offline

`draw` samples ranks of the overall league, rebuilds each entry's squad with team_source.team_from_id and writes one
row per rank to pool.csv (entry ID, rank, filters, features; never names) and the squad JSON to teams/<id>.json.
`select` applies the protocol's selection rule and writes selected.csv.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import requests

from fpl_model import paths
from fpl_model.atomic_write import to_csv_atomic as write_csv
from fpl_model.optimizer import availability, team_source

OUT = paths.ROOT / "data" / "validation" / "solver_cover_overnight_20261215"
BASE = team_source.BASE_URL
POOL_SIZE, POOL_SEED, SELECT_SEED = 300, 20261215, 20261216
MAX_RANK, PER_PAGE = 1_000_000, 50
PICK = 12
MIN_VALUE = 1010  # £101.0m in tenths
LAST_GW, NEXT_GW = 15, 16
ACTIVE_FROM, CHIP_FROM = 10, 12
BENCH_GWS, DOUBT_GWS = range(16, 20), (16, 17)
REGULAR_MINUTES, DOUBT_P0 = 55, 0.15
DEEP_FILLER, N_DEEP, N_CHIP = 50, 3, 3  # amendment 2
PAUSE = 1.2
FEATURES = ("bench_filler", "many_fts", "doubtful")


def make_fetch():
    """Throttled GET with retries; bootstrap-static is fetched once. Nothing is written to disk here."""
    cache, session = {}, requests.Session()

    def fetch(url):
        if url in cache:
            return cache[url]
        for attempt in range(5):
            time.sleep(PAUSE * (1 + 2 * attempt))
            r = session.get(url, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                continue
            r.raise_for_status()
            data = r.json()
            if url.endswith("/bootstrap-static/"):
                cache[url] = data
            return data
        r.raise_for_status()
        raise RuntimeError(f"{url}: status {r.status_code} after retries")
    return fetch


def capture_tables():
    b = pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv"), encoding="utf-8-sig")
    xmins = b.groupby(["ID", "Gameweek"])["xMins"].sum()
    p0 = b.groupby(["ID", "Gameweek"])["P_Unused"].prod()
    profiles = availability.current_profiles()
    return xmins, p0, profiles


def features(entry, team, history, fetch, tables):
    xmins, p0, profiles = tables
    chips = {(c["name"], c["event"]) for c in history["chips"]}
    bench_gw = LAST_GW if ("freehit", LAST_GW) not in chips else LAST_GW - 1
    picks = fetch(f"{BASE}/entry/{entry}/event/{bench_gw}/picks/")["picks"]
    bench = [p["element"] for p in picks if p["position"] >= 12 and p["element_type"] != 1]
    bench_x = float(np.mean([np.mean([xmins.get((e, w), 0.0) for w in BENCH_GWS]) for e in bench]))
    squad = [p["element"] for p in team["picks"]]
    doubtful_ids = [e for e in squad if profiles.get(e, 0) >= REGULAR_MINUTES
                    and max(p0.get((e, w), 1.0) for w in DOUBT_GWS) >= DOUBT_P0]
    row = next(h for h in history["current"] if h["event"] == LAST_GW)
    left = [f"{c['name']}{c['start_event']}" for c in team["chips"] if c["status_for_entry"] == "available"]
    return {"value": row["value"], "bank": row["bank"], "fts": team["transfers"]["limit"],
            "bench_xmins": round(bench_x, 2), "doubtful_n": len(doubtful_ids),
            "doubtful_ids": " ".join(map(str, doubtful_ids)),
            "recent_chip": int(any(n in ("wildcard", "bboost") and CHIP_FROM <= e <= LAST_GW for n, e in chips)),
            "chips_left": " ".join(left)}


def draw():
    (OUT / "teams").mkdir(parents=True, exist_ok=True)
    pool_file = OUT / "pool.csv"
    done = pd.read_csv(pool_file) if pool_file.exists() else pd.DataFrame(columns=["rank"])
    ranks = np.random.default_rng(POOL_SEED).choice(np.arange(1, MAX_RANK + 1), size=POOL_SIZE, replace=False)
    fetch, tables = make_fetch(), capture_tables()
    static = fetch(f"{BASE}/bootstrap-static/")
    nxt = next(e["id"] for e in static["events"] if e["is_next"])
    if nxt != NEXT_GW:
        sys.exit(f"FPL's next gameweek is GW{nxt}, not GW{NEXT_GW}: the protocol's draw window has passed.")
    rows = done.to_dict("records")
    for i, rank in enumerate(int(r) for r in ranks):
        if rank in set(done["rank"]):
            continue
        page, slot = (rank - 1) // PER_PAGE + 1, (rank - 1) % PER_PAGE
        out = {"rank": rank, "entry": None, "status": ""}
        try:
            results = fetch(f"{BASE}/leagues-classic/314/standings/?page_standings={page}")["standings"]["results"]
            entry = results[slot]["entry"] if slot < len(results) else None
            out["entry"] = entry
            if entry is None:
                out["status"] = "no entry at rank"
            else:
                history = fetch(f"{BASE}/entry/{entry}/history/")
                row = next((h for h in history["current"] if h["event"] == LAST_GW), None)
                active = any(h["event_transfers"] > 0 for h in history["current"] if ACTIVE_FROM <= h["event"] <= LAST_GW) \
                    or any(c["name"] in ("wildcard", "freehit") and ACTIVE_FROM <= c["event"] <= LAST_GW for c in history["chips"])
                if row is None or row["value"] < MIN_VALUE:
                    out["status"] = "value below 101.0"
                elif not active:
                    out["status"] = "inactive GW10-15"
                else:
                    team = team_source.team_from_id(entry, fetch)
                    out.update(features(entry, team, history, fetch, tables))
                    (OUT / "teams" / f"{entry}.json").write_text(json.dumps(team, indent=1), encoding="utf-8")
                    out["status"] = "ok"
        except team_source.TeamError as error:
            out["status"] = f"rebuild rejected: {str(error)[:80]}"
        except Exception as error:  # a network failure leaves the rank to a rerun
            print(f"rank {rank}: {error}", flush=True)
            continue
        rows.append(out)
        write_csv(pd.DataFrame(rows), pool_file, index=False)
        print(f"{i + 1}/{POOL_SIZE} rank {rank}: {out['status']}", flush=True)


def squad_doubt(entry, p0, profiles):
    """Summed chance of 0 minutes over the doubt weeks of the squad's regulars (protocol amendment 1)."""
    team = json.loads((OUT / "teams" / f"{entry}.json").read_text(encoding="utf-8"))
    ids = [p["element"] for p in team["picks"] if profiles.get(p["element"], 0) >= REGULAR_MINUTES]
    return float(sum(p0.get((i, w), 1.0) for i in ids for w in DOUBT_GWS))


def select():
    """Protocol amendment 1: stratified by the eight (bench_filler, many_fts, doubtful) cells, recent chips first."""
    pool = pd.read_csv(OUT / "pool.csv")
    ok = pool[pool.status == "ok"].copy().reset_index(drop=True)
    _, p0, profiles = capture_tables()
    ok["doubt_sum"] = [round(squad_doubt(e, p0, profiles), 3) for e in ok.entry]
    medians = {"bench_xmins": float(ok.bench_xmins.median()), "doubt_sum": float(ok.doubt_sum.median())}
    ok["bench_filler"] = (ok.bench_xmins < medians["bench_xmins"]).astype(int)
    ok["many_fts"] = (ok.fts >= 3).astype(int)
    ok["doubtful"] = (ok.doubt_sum >= medians["doubt_sum"]).astype(int)
    ok["cell"] = list(zip(*(ok[f] for f in FEATURES), strict=True))
    order = np.random.default_rng(SELECT_SEED).permutation(len(ok))
    chosen, per_cell = [], {}

    def take(i):
        chosen.append(i)
        per_cell[ok.cell[i]] = per_cell.get(ok.cell[i], 0) + 1

    for i in order:  # pass 1: three recent-chip squads, distinct cells where possible
        if len(chosen) == N_CHIP:
            break
        if ok.recent_chip[i] and ok.cell[i] not in per_cell:
            take(i)
    for i in order:
        if len(chosen) == N_CHIP:
            break
        if ok.recent_chip[i] and i not in chosen:
            take(i)
    ok["deep_filler"] = (ok.bench_xmins < DEEP_FILLER).astype(int)
    deep_cells = set()
    for distinct in (True, False):  # amendment 2: N_DEEP squads with benches under DEEP_FILLER minutes
        for i in order:
            if int(ok.deep_filler[chosen].sum()) >= N_DEEP:
                break
            if ok.deep_filler[i] and i not in chosen and not (distinct and ok.cell[i] in deep_cells):
                take(i)
                deep_cells.add(ok.cell[i])
    for i in order:  # pass 2: every empty cell
        if ok.cell[i] not in per_cell:
            take(i)
    for i in order:  # pass 3: fill to PICK, at most 2 a cell
        if len(chosen) == PICK:
            break
        if i not in chosen and per_cell.get(ok.cell[i], 0) < 2:
            take(i)
    sel = ok.loc[chosen]
    write_csv(sel.drop(columns="cell"), OUT / "selected.csv", index=False)
    pool_cells = {str(k): int(v) for k, v in ok.groupby(list(FEATURES)).size().items()}
    summary = {"pool_ranks": len(pool), "usable": len(ok), "status": pool.status.str.split(":").str[0].value_counts().to_dict(),
               "medians": medians, "pool_cells": pool_cells, "pool_recent_chip": int(ok.recent_chip.sum()), "pool_deep_filler": int(ok.deep_filler.sum()),
               "selected": sel[["entry", "rank", *FEATURES, "deep_filler", "recent_chip", "fts", "bench_xmins", "doubt_sum", "value"]].to_dict("records")}
    (OUT / "selection.json").write_text(json.dumps(summary, indent=1, default=int), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "selected"}, indent=1, default=int))
    print(sel[["entry", "rank", *FEATURES, "deep_filler", "recent_chip", "fts", "bench_xmins", "doubt_sum", "value"]].to_string(index=False))


if __name__ == "__main__":
    {"draw": draw, "select": select}[sys.argv[1]]()
