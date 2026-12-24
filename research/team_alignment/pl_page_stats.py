"""Attach FotMob's box touches, shots, crosses, corners, key passes and final-third passes to Premier League rows.

Pages: history 2024 and 2025, and the weekly 2026 pages. Players are matched by name within a team-match, best score first,
each used once; minutes must agree within 12. Writes <overnight folder>/pl_page_stats.parquet.

    python -u -X utf8 -m research.team_alignment.pl_page_stats
"""
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_history import ROOT, next_data, page_props, read_saved
from fpl_model.fetch.fetch_fotmob_matches import norm, team_name
from research.fotmob_history.build_match_table import flat_stats
from research.team_alignment import alignment as al
from research.team_alignment.extract_page_stats import number

KEYS = {"touches_opp_box": "touches_box", "total_shots": "shots", "accurate_crosses": "crosses", "corners": "corners",
        "chances_created": "kp", "passes_into_final_third": "final_third_passes"}


def page(job):
    """Rows of one page: season, team, opponent, venue, player, minutes and the stats."""
    season, path = job
    props = read_saved(path) if path.suffix == ".gz" else page_props(next_data(path.read_text(encoding="utf-8")))
    g = props["general"]
    side = {g["homeTeam"]["id"]: ("Home", g["homeTeam"]["name"], g["awayTeam"]["name"]), g["awayTeam"]["id"]: ("Away", g["awayTeam"]["name"], g["homeTeam"]["name"])}
    out = []
    for p in ((props.get("content") or {}).get("playerStats") or {}).values():
        s = flat_stats(p)
        if s.get("minutes_played"):
            v, a, b = side[p["teamId"]]
            out.append({"Season": season, "Team": team_name(a), "Opponent": team_name(b), "Venue": v, "fm": p["name"], "mins": s["minutes_played"], **{n: number(s.get(k)) for k, n in KEYS.items()}})
    return out


def main():
    jobs = [(s, f) for s in (2024, 2025) for f in sorted((ROOT / "premier_league" / str(s)).glob("[0-9]*.json.gz"))]
    jobs += [(2026, f) for f in sorted((paths.RAW / "fotmob" / "matches" / "2026").iterdir()) if re.match(r"\d+\.html", f.name)]
    with ProcessPoolExecutor(4) as pool:
        d = pd.DataFrame([r for part in pool.map(page, jobs, chunksize=10) for r in part])
    f = pd.read_parquet(al.ROOT / "frame.parquet")
    f = f[f.league.eq("premier_league") & f.Season.ge(2024)][["Season", "Team", "Opponent", "Venue", "Player", "Minutes", "order"]]
    key = ["Season", "Team", "Opponent", "Venue"]
    got, matched_tm = [], 0
    fm = dict(list(d.groupby(key)))
    for k, a in f.groupby(key):
        b = fm.get(k)
        if b is None:
            continue
        matched_tm += 1
        nb = {j: set(norm(n)) for j, n in b.fm.items()}
        pairs = []
        for r in a.itertuples():
            n = set(norm(r.Player.replace("(old)", "")))
            for j, m in b.mins.items():
                if abs(m - r.Minutes) <= 12:
                    s = len(n & nb[j]) / max(1, min(len(n), len(nb[j])))
                    if s:
                        pairs.append((-s, abs(m - r.Minutes), r.order, j))
        ua, ub = set(), set()
        for _, _, o, j in sorted(pairs):
            if o not in ua and j not in ub:
                ua.add(o)
                ub.add(j)
                got.append((o, *b.loc[j, list(KEYS.values())]))
    g = pd.DataFrame(got, columns=["order", *KEYS.values()])
    g.to_parquet(al.ROOT / "pl_page_stats.parquet")
    h = f.merge(g, on="order", how="left")
    print("pages", len(jobs), "team-matches", matched_tm)
    print(h.groupby("Season").agg(rows=("order", "size"), matched=("crosses", "count"), corners=("corners", "mean"), box=("touches_box", "mean")).to_string())
    miss = h[h.crosses.isna() & h.set_index(key).index.isin(fm.keys())]
    print("unmatched rows on held pages", len(miss), miss.Player.value_counts().head(25).to_dict())


if __name__ == "__main__":
    main()
