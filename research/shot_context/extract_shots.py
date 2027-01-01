"""Extract every shot, with location, foot and xG on target, from the frozen FotMob match pages.

The production shot table keeps only xG, situation and event; a check of xG by type of shot needs the rest. Writes
data/validation/shot_calibration_20261230/shots.csv.gz. Run it before the other scripts in this folder.

    python -X utf8 -m research.shot_context.extract_shots
"""
import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from fpl_model import paths

OUT = paths.VALIDATION / "shot_calibration_20261230"
FIELDS = ["id", "teamId", "playerId", "playerName", "x", "y", "min", "minAdded", "period", "expectedGoals",
          "expectedGoalsOnTarget", "shotType", "situation", "eventType", "isOwnGoal", "isBlocked"]
NEXT_DATA = re.compile(r'id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


def shot_events(node):
    """Yield every shot dictionary found anywhere in a match page's data."""
    if isinstance(node, dict):
        if "expectedGoals" in node and "situation" in node:
            yield node
            return
        for value in node.values():
            yield from shot_events(value)
    elif isinstance(node, list):
        for value in node:
            yield from shot_events(value)


def read_match(job):
    """Return one match page's shots, once each, tagged with league, season and match."""
    path, league, season = job
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            page = json.load(handle)
    else:
        found = NEXT_DATA.search(path.read_text(encoding="utf-8"))
        if found is None:
            return []
        page = json.loads(found.group(1))
    match_id = path.name.split(".")[0]
    shots = {s["id"]: s for s in shot_events(page)}
    return [{"league": league, "season": season, "match_id": match_id, **{f: s.get(f) for f in FIELDS}}
            for s in shots.values()]


def jobs():
    """List the match pages: complete league seasons from the history, and the current Premier League season."""
    fotmob = paths.RAW / "fotmob"
    found = []
    for folder in sorted((fotmob / "history").glob("*/*")):
        pages = [p for p in folder.glob("*.json.gz") if p.name[0].isdigit()]
        if len(pages) > 200:
            found += [(p, folder.parent.name, int(folder.name)) for p in pages]
    return found + [(p, "premier_league", 2026) for p in (fotmob / "matches" / "2026").glob("*.html")]


def main():
    with ProcessPoolExecutor(10) as pool:
        rows = [shot for match in pool.map(read_match, jobs(), chunksize=40) for shot in match]
    shots = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    shots.to_csv(OUT / "shots.csv.gz", index=False)
    print(shots.groupby(["league", "season"]).agg(matches=("match_id", "nunique"), shots=("id", "size")).to_string())


if __name__ == "__main__":
    main()
