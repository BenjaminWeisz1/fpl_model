"""Crosses, corners, key passes and final-third passes per player-match, from the FotMob match pages already cached.

The team-linked ratings (fpl_model/player_ratings/team_linked_ratings.py) read them for expected assists. Part-1 stage,
after fetch_fotmob_matches.py, no network. Seasons before FIRST_WEEKLY_SEASON come from a frozen file made once from the
history pages, where players were matched by name within each team-match; later seasons are re-read from the weekly
pages each run, so FotMob's corrections are taken in, with the identities fetch_fotmob_matches.py resolved.

    python -m fpl_model.fetch.build_fotmob_player_stats            # weekly
    python -m fpl_model.fetch.build_fotmob_player_stats --freeze   # once: write the history file (refuses to overwrite)
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from fpl_model import paths
from fpl_model.atomic_write import to_csv_atomic
from fpl_model.fetch.fetch_fotmob_history import ROOT as HISTORY_PAGES
from fpl_model.fetch.fetch_fotmob_history import read_saved
from fpl_model.fetch.fetch_fotmob_matches import POSITIONS_OUT, norm, page_props, season_dir, team_name

FROZEN = paths.RAW / "fotmob" / "player_stats_2024_2025.csv"
OUT = paths.current_file("fotmob_player_stats.csv")
FIRST_WEEKLY_SEASON = 2026
KEY = ["Season", "Team", "Opponent", "Venue", "Player"]
STATS = {"accurate_crosses": "Crosses", "corners": "Corners", "chances_created": "Key_Passes",
         "passes_into_final_third": "Final_Third_Passes"}
MAX_MINUTES_APART = 12      # FPL's and FotMob's minutes for the same man, when matching by name


def read_stats(player):
    """Return {FotMob stat key: value} for one player of a page's playerStats."""
    return {s["key"]: s.get("stat", {}).get("value") for block in player.get("stats") or []
            for s in (block.get("stats") or {}).values() if s.get("key")}


def count(value):
    """A stat as a number; one FotMob leaves out was not recorded for him, which means none."""
    return 0.0 if value is None else float(value)


def page_rows(props):
    """Return one row per player who played: FotMob id and name, team, opponent, venue, minutes and the stats."""
    g = props["general"]
    home, away = g["homeTeam"], g["awayTeam"]
    side = {home["id"]: ("Home", home["name"], away["name"]), away["id"]: ("Away", away["name"], home["name"])}
    rows = []
    for pid, p in ((props.get("content") or {}).get("playerStats") or {}).items():
        s = read_stats(p)
        if not s.get("minutes_played"):
            continue
        venue, team, opponent = side[p["teamId"]]
        rows.append({"Player_ID_FotMob": int(pid), "Name": p["name"], "Team": team_name(team), "Opponent": team_name(opponent),
                     "Venue": venue, "Minutes": s["minutes_played"], **{n: count(s.get(k)) for k, n in STATS.items()}})
    return rows


def weekly_page(path):
    """page_rows of one cached weekly page."""
    return page_rows(page_props(path.read_text(encoding="utf-8")))


def match_names(ours, theirs):
    """Pair one team-match's players by shared name words, closest first, each used once. Return {our index: their index}."""
    words = {j: set(norm(n)) for j, n in theirs.Name.items()}
    pairs = []
    for i, r in ours.iterrows():
        mine = set(norm(r.Player.replace("(old)", "")))
        for j, m in theirs.Minutes.items():
            shared = len(mine & words[j]) / max(1, min(len(mine), len(words[j])))
            if shared and abs(m - r.Minutes) <= MAX_MINUTES_APART:
                pairs.append((-shared, abs(m - r.Minutes), i, j))
    out = {}
    for _, _, i, j in sorted(pairs):
        if i not in out and j not in out.values():
            out[i] = j
    return out


def freeze():
    """Write the history file from the 2024 and 2025 pages."""
    if FROZEN.exists():
        sys.exit(f"{FROZEN} exists; it is frozen.")
    rows = []
    for season in (2024, 2025):
        for f in sorted((HISTORY_PAGES / "premier_league" / str(season)).glob("[0-9]*.json.gz")):
            rows += [{"Season": season, **r} for r in page_rows(read_saved(f))]
    theirs = dict(list(pd.DataFrame(rows).groupby(KEY[:4])))
    ours = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    ours = ours[ours.Season.isin([2024, 2025]) & ours.Minutes.gt(0)]
    out = []
    for key, a in ours.groupby(KEY[:4]):
        b = theirs[key]
        for i, j in match_names(a, b).items():
            out.append([*key, a.at[i, "Player"], *b.loc[j, list(STATS.values())]])
    d = pd.DataFrame(out, columns=[*KEY, *STATS.values()]).sort_values(KEY)
    to_csv_atomic(d, FROZEN, index=False, encoding="utf-8-sig")
    print(f"{FROZEN}: {len(d)} of {len(ours)} player-matches")


def main():
    """Rebuild fotmob_player_stats.csv."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--freeze", action="store_true")
    if p.parse_args().freeze:
        freeze()
        return
    if not FROZEN.exists():
        sys.exit(f"missing {FROZEN}; run with --freeze once.")
    who = pd.read_csv(POSITIONS_OUT, encoding="utf-8-sig", low_memory=False)
    parts = [pd.read_csv(FROZEN, encoding="utf-8-sig")]
    matches = list(who[who.Season.ge(FIRST_WEEKLY_SEASON)].groupby(["Season", "MatchID_FotMob"]))
    with ProcessPoolExecutor(4) as pool:                # about 0.4 s a page
        pages = list(pool.map(weekly_page, [season_dir(season) / f"{match}.html" for (season, match), _ in matches], chunksize=8))
    for (_, ids), rows in zip(matches, pages, strict=True):
        d = pd.DataFrame(rows).drop(columns=["Team", "Opponent", "Venue"])
        parts.append(ids[[*KEY, "Player_ID_FotMob"]].merge(d, on="Player_ID_FotMob", validate="one_to_one")[[*KEY, *STATS.values()]])
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(KEY).any():
        sys.exit(f"duplicate player-matches: {out[out.duplicated(KEY)][KEY].head().to_dict('records')}")
    to_csv_atomic(out, OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(out)} rows to {OUT.name}: {out.groupby('Season').size().to_dict()}")


if __name__ == "__main__":
    main()
