"""Download StatsBomb's open 2015/16 league events and keep one compact table per match (StatsBomb open data licence:
research use, credit StatsBomb).

    python -u -X utf8 -m research.team_alignment.fetch_statsbomb_open
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from fpl_model import paths

ROOT = paths.RAW / "statsbomb_open_2015"
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"
LEAGUES = {"premier_league": 2, "laliga": 11, "bundesliga": 9, "serie_a": 12, "ligue_1": 7}
SEASON = 27
KEEP = {"Pass", "Carry", "Shot", "Ball Receipt*", "Substitution", "Starting XI", "Dribble", "Player Off", "Half End"}


def get(url):
    """GET JSON, retrying dropped connections."""
    for wait in (5, 20, 60, 120, 0):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout):
            if not wait:
                raise
            time.sleep(wait)
    return None


def one(job):
    """Save one match's useful events."""
    league, mid = job
    out = ROOT / league / f"{mid}.parquet"
    if out.exists():
        return 0
    rows = []
    for e in get(f"{BASE}events/{mid}.json"):
        k = e["type"]["name"]
        if k not in KEEP:
            continue
        pa, sh, ca = e.get("pass") or {}, e.get("shot") or {}, e.get("carry") or {}
        loc, end = e.get("location") or [None, None], pa.get("end_location") or ca.get("end_location") or [None, None]
        base = {"i": e["index"], "period": e["period"], "minute": e["minute"], "second": e["second"], "type": k, "team": e["team"]["name"],
                "player": (e.get("player") or {}).get("id"), "x": loc[0], "y": loc[1], "ex": end[0], "ey": end[1],
                "to": (pa.get("recipient") or {}).get("id") or ((e.get("substitution") or {}).get("replacement") or {}).get("id"),
                "ok": "outcome" not in pa, "sub": (pa.get("type") or sh.get("type") or {}).get("name"), "cross": bool(pa.get("cross")),
                "xg": sh.get("statsbomb_xg"), "assist_shot": pa.get("assisted_shot_id"), "id": e["id"], "pos": (e.get("position") or {}).get("name")}
        if k == "Starting XI":
            rows += [{**base, "player": p["player"]["id"], "pos": p["position"]["name"]} for p in e["tactics"]["lineup"]]
        else:
            rows.append(base)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out)
    return 1


def main():
    jobs = []
    ROOT.mkdir(exist_ok=True)
    for lg, cid in LEAGUES.items():
        ms = pd.DataFrame([{"league": lg, "match": m["match_id"], "date": m["match_date"], "home": m["home_team"]["home_team_name"],
                            "away": m["away_team"]["away_team_name"]} for m in get(f"{BASE}matches/{cid}/{SEASON}.json")])
        ms.to_csv(ROOT / f"matches_{lg}.csv", index=False, encoding="utf-8")
        jobs += [(lg, m) for m in ms.match]
    print(len(jobs), "matches", flush=True)
    with ThreadPoolExecutor(5) as pool:
        for n, _ in enumerate(pool.map(one, jobs), 1):
            if n % 100 == 0:
                print(n, time.strftime("%H:%M:%S"), flush=True)
    print("complete")


if __name__ == "__main__":
    main()
