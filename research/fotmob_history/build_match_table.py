"""
One row per player per match from the frozen FotMob history pages (fpl_model/fetch/fetch_fotmob_history.py), with
checks, for goal/assist research on more leagues (AGENDA "More match data").

Per player who played: minutes, starter, FotMob positionId and the team's formation, goals, assists, penalty attempts and goals, npxG (the
xG of his shots that are not penalties or own goals), xA (FotMob's `expected_assists`, 0 where the key is absent: the
check below shows absent keys go with no chances created) and chances created. Shots go to a second table.

Checks (printed and written to checks.csv; the run fails on a hard one):
  * hard: every page parses; 11 starters a side; each side's goals + the opponent's own goals = its score; every
    shooter is a player row; no duplicate (match, player).
    With --accept-gaps the tables are still written when under GAP_LIMIT of matches fail (listed in hard_failures.csv).
  * reported: team minutes per match; shots without xG; players with no xA key but chances created.

Run:
    python -m research.fotmob_history.build_match_table [--league bundesliga] [--league premier_league]
"""
import argparse
import sys
from collections import Counter

import pandas as pd

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_history import FIRST_SEASON, LEAGUES, ROOT, read_saved

# Checked by hand (2026-12-16); their hard failures are expected and listed in checks.csv instead.
KNOWN = {
    4534664: "Union Berlin v Bochum 2024/25: played 1-1, awarded 0-2 to Bochum; the rows are the match as played",
    4534671: "Werder Bremen v Union Berlin 2024/25: Union's keeper Ronnow is missing from FotMob's playerStats",
    3428775: "Verona v Roma 2020/21: played 0-0, awarded 3-0 to Verona (Roma fielded an ineligible player)",
}
# Up to this share of matches may fail a hard check with --accept-gaps (2026-12-17, before the step-5 test): on the four
# leagues every such failure inspected was a player missing from FotMob's playerStats (his shots carry playerId -1 or
# an id with no row), so the match keeps its other players and the gap is listed in hard_failures.csv.
GAP_LIMIT = 0.01
OUT = paths.VALIDATION / "fotmob_history_20261216"


def flat_stats(player):
    """FotMob groups a player's stats by panel; key -> value across panels."""
    out = {}
    for group in player.get("stats") or []:
        for item in (group.get("stats") or {}).values():
            if item.get("key"):
                out.setdefault(item["key"], (item.get("stat") or {}).get("value"))
    return out


def parse(props, league, season):
    g, c = props["general"], props["content"]
    match_id = int(g["matchId"])
    teams = {g["homeTeam"]["id"]: ("Home", g["homeTeam"]["name"], g["awayTeam"]["name"]),
             g["awayTeam"]["id"]: ("Away", g["awayTeam"]["name"], g["homeTeam"]["name"])}
    score = {props["header"]["teams"][i]["id"]: props["header"]["teams"][i]["score"] for i in (0, 1)}
    starters, formation = {}, {}
    for side in ("homeTeam", "awayTeam"):
        formation[c["lineup"][side]["id"]] = c["lineup"][side].get("formation") or ""
        for pl in (c["lineup"][side].get("starters") or []):
            starters[int(pl["id"])] = pl.get("positionId")
    shots = []
    for s in c["shotmap"]["shots"]:
        shots.append({"league": league, "season": season, "match_id": match_id, "team_id": s["teamId"],
                      "player_id": s.get("playerId"), "minute": s.get("min"), "xG": s.get("expectedGoals"),
                      "situation": s.get("situation"), "event": s.get("eventType"),
                      "own_goal": bool(s.get("isOwnGoal"))})
    by_player = {}
    for s in shots:
        if s["own_goal"]:
            continue
        d = by_player.setdefault(s["player_id"], Counter())
        pen = s["situation"] == "Penalty"
        d["shots"] += 1
        d["pk_att"] += pen
        d["pk_goals"] += pen and s["event"] == "Goal"
        d["npxG"] += 0.0 if pen else (s["xG"] or 0.0)
        d["shots_no_xG"] += s["xG"] is None
    rows = []
    for pid, p in c["playerStats"].items():
        st = flat_stats(p)
        minutes = st.get("minutes_played") or 0
        if not minutes:
            continue
        pid = int(pid)
        venue, team, opp = teams[p["teamId"]]
        sh = by_player.get(pid, Counter())
        rows.append({"league": league, "season": season, "match_id": match_id, "date": g["matchTimeUTCDate"][:10],
                     "team": team, "opponent": opp, "venue": venue, "team_id": p["teamId"],
                     "player_id": pid, "opta_id": p.get("optaId"), "player": p["name"],
                     "usual_position": p.get("usualPosition"), "starter": pid in starters,
                     "formation": formation.get(p["teamId"], ""),
                     "position_id": starters.get(pid), "minutes": minutes,
                     "goals": st.get("goals") or 0, "assists": st.get("assists") or 0,
                     "pk_att": sh["pk_att"], "pk_goals": sh["pk_goals"], "shots": sh["shots"],
                     "npxG": round(sh["npxG"], 4), "xA": st.get("expected_assists") or 0.0,
                     "xA_key": "expected_assists" in st, "chances_created": st.get("chances_created") or 0,
                     "shots_no_xG": sh["shots_no_xG"]})
    return rows, shots, score, teams


def build(leagues):
    players, shots, hard, team_minutes, skipped = [], [], [], [], []
    for league in leagues:
        for sdir in sorted((ROOT / league).iterdir()):
            if not sdir.is_dir() or int(sdir.name) < FIRST_SEASON:
                continue
            season = int(sdir.name)
            for f in sorted(sdir.glob("[0-9]*.json.gz")):
                mid = int(f.name.split(".")[0])
                try:
                    rows, sh, score, teams = parse(read_saved(f), league, season)
                except Exception as e:  # noqa: BLE001 -- every failure is reported, then the run stops
                    hard.append((league, season, mid, f"parse: {e!r}"))
                    continue
                if not rows:
                    skipped.append((league, season, mid))  # FotMob has no playerStats (listed in problems.csv)
                    continue
                df = pd.DataFrame(rows)
                for tid, (_, team, _) in teams.items():
                    mine = df[df.team_id == tid]
                    n_start = int(mine.starter.sum())
                    if n_start != 11:
                        hard.append((league, season, mid, f"{team}: {n_start} starters"))
                    own_for = sum(1 for s in sh if s["own_goal"] and s["team_id"] != tid)  # filed under the scorer's team
                    if int(mine.goals.sum()) + own_for != score[tid]:
                        hard.append((league, season, mid,
                                     f"{team}: goals {int(mine.goals.sum())} + own goals {own_for} != {score[tid]}"))
                    team_minutes.append(int(mine.minutes.sum()))
                shooters = {s["player_id"] for s in sh if not s["own_goal"]}
                missing = shooters - set(df.player_id)
                if missing:
                    hard.append((league, season, mid, f"shooters with no player row: {sorted(missing)}"))
                players += rows
                shots += sh
    known = [h for h in hard if h[2] in KNOWN]
    hard = [h for h in hard if h[2] not in KNOWN]
    pm = pd.DataFrame(players)
    dup = pm.duplicated(["match_id", "player_id"]).sum()
    if dup:
        hard.append(("all", "", "", f"{dup} duplicate (match, player) rows"))
    return pm, pd.DataFrame(shots), hard, known, pd.Series(team_minutes), skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", action="append", choices=list(LEAGUES))
    ap.add_argument("--accept-gaps", action="store_true", help="write the tables if under GAP_LIMIT of matches fail")
    args = ap.parse_args()
    leagues = args.league or [k for k in LEAGUES if (ROOT / k).exists()]
    pm, shots, hard, known, team_minutes, skipped = build(leagues)
    OUT.mkdir(parents=True, exist_ok=True)
    no_key = pm[~pm.xA_key]
    checks = [
        ("player rows", len(pm)),
        ("matches", pm.match_id.nunique()),
        ("hard failures", f"{len(hard)} in {len({h[2] for h in hard})} matches"),
        ("pages without playerStats, skipped", f"{len(skipped)}: " + ", ".join(f"{lg} {se} {m}" for lg, se, m in skipped)),
        *[(f"known exception {h[2]}", f"{h[3]} ({KNOWN[h[2]]})") for h in known],
        ("team minutes per match: min / median / max",
         f"{team_minutes.min()} / {team_minutes.median():.0f} / {team_minutes.max()}"),
        ("shots without xG", f"{int(shots.xG.isna().sum())} of {len(shots)}"),
        ("rows with no xA key", f"{len(no_key)} of {len(pm)}"),
        ("  of those with chances created > 0", int((no_key.chances_created > 0).sum())),
        ("rows with chances created = 0 but an xA key", int(((pm.chances_created == 0) & pm.xA_key).sum())),
    ]
    for league, g in pm.groupby("league"):
        for season, s in g.groupby("season"):
            checks.append((f"{league} {season}", f"{s.match_id.nunique()} matches, {len(s)} rows, "
                           f"npxG/match {s.npxG.sum() / s.match_id.nunique():.2f}, "
                           f"xA/match {s.xA.sum() / s.match_id.nunique():.2f}, "
                           f"goals/match {s.goals.sum() / s.match_id.nunique():.2f}"))
    pd.DataFrame(checks, columns=["check", "value"]).to_csv(OUT / "checks.csv", index=False)
    for k, v in checks:
        print(f"{k:50s} {v}")
    for h in hard[:30]:
        print("HARD:", *h)
    if hard:
        pd.DataFrame(hard, columns=["league", "season", "match", "problem"]).to_csv(OUT / "hard_failures.csv",
                                                                                  index=False)
        if not (args.accept_gaps and len({h[2] for h in hard}) < GAP_LIMIT * pm.match_id.nunique()):
            sys.exit(1)
        print(f"accepted as data gaps: {len({h[2] for h in hard})} matches (--accept-gaps)")
    pm.to_csv(OUT / "player_matches.csv", index=False)
    shots.to_csv(OUT / "shots.csv", index=False)
    print("written", OUT)


if __name__ == "__main__":
    main()
