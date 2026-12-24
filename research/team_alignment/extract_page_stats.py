"""Per-player involvement stats (box touches, final-third passes, shots on target xG, ...) from the frozen FotMob pages.

The match table (research/fotmob_history/build_match_table.py) keeps goals, xG and xA only. This adds the stats that
might say more about a player's future npxG or xA. An absent key is 0 when the player has a stats panel.
Writes <overnight folder>/page_stats.parquet. Rerun after new pages arrive.

    python -u -X utf8 -m research.team_alignment.extract_page_stats
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_history import FIRST_SEASON, LEAGUES, ROOT, read_saved
from research.fotmob_history.build_match_table import flat_stats

OUT = paths.VALIDATION / "overnight_20261223"
KEYS = {"touches_opp_box": "touches_box", "touches": "touches", "passes_into_final_third": "final_third_passes",
        "expected_goals_on_target_variant": "xgot", "dribbles_succeeded": "dribbles",
        "big_chance_missed_title": "big_missed", "big_chance_created_team_title": "big_created",
        "line_breaking_passes": "line_breaking", "accurate_crosses": "crosses", "corners": "corners",
        "accurate_passes": "passes", "was_fouled": "fouled", "headed_clearance": "headed_clear"}


def number(value):
    """Return a stat's number; text such as '12/15' or None counts its leading number, or 0."""
    try:
        return float(value)
    except (TypeError, ValueError):
        head = str(value or "0").split("/")[0].split(" ")[0]
        return float(head) if head.replace(".", "", 1).isdigit() else 0.0


def page(job):
    """Return one saved page's player rows."""
    league, season, path = job
    props = read_saved(path)
    out = []
    for pid, p in ((props.get("content") or {}).get("playerStats") or {}).items():
        st = flat_stats(p)
        if st.get("minutes_played"):
            out.append({"league": league, "season": season, "match_id": int(path.name.split(".")[0]),
                        "player_id": int(pid), **{new: number(st.get(old)) for old, new in KEYS.items()}})
    return out


def main():
    """Extract every saved history page and write the table."""
    jobs = [(lg, int(d.name), f) for lg in LEAGUES for d in sorted((ROOT / lg).iterdir())
            if d.is_dir() and int(d.name) >= FIRST_SEASON for f in sorted(d.glob("[0-9]*.json.gz"))]
    with ProcessPoolExecutor(5) as pool:
        rows = [r for part in pool.map(page, jobs, chunksize=50) for r in part]
    df = pd.DataFrame(rows)
    assert not df.duplicated(["match_id", "player_id"]).any()
    df.to_parquet(OUT / "page_stats.parquet")
    print(len(jobs), "pages", len(df), "rows")
    print(df.groupby(["league", "season"])[list(KEYS.values())].mean().round(3).to_string())


if __name__ == "__main__":
    main()
