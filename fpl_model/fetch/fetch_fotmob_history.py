"""
Frozen FotMob match pages for the Premier League and the other big leagues, past seasons (AGENDA "More match data").

Why: goal/assist tests on the Premier League alone (2017 on, about 600 displaced starts a season for a question like
role moves) can't see effects of 0.5% in match MSE. The same questions asked of five leagues' match data, through a
simplified rating loop, have several times the rows. Understat is gone (and its xG model is weaker); FotMob's
match pages carry Opta data: per-player minutes, position, xA, and every shot with its xG and situation.

Source rules (robots.txt disallows /api/* for generic agents; league and match pages are allowed, §115, §197):
  * league fixtures -- https://www.fotmob.com/leagues/<id>/fixtures/<slug>?season=<YYYY/YYYY>; its __NEXT_DATA__
    lists the season's matches with FotMob ids. Saved once per league-season.
  * match page      -- https://www.fotmob.com/match/<id> only, never the /matches/<slug> link (§197).
  * at least MIN_GAP s between requests plus jitter; a 403 or 429 stops the run at once (no retries, no workarounds);
    personal, non-commercial use.

Storage (frozen, never rewritten; data/raw/fotmob/history/<league>/<season>/): the page's __NEXT_DATA__ JSON,
gzipped (about 60 KB a match against 1 MB of HTML; the HTML around it holds nothing we read): fixtures.json.gz and
<match id>.json.gz. Each saved match page is checked first: matchId = the id requested, leagueId = the league,
finished, playerStats present. A page that fails is logged to problems.csv and not saved. Every request goes to
requests_log.csv (UTC, status, bytes, url). Reruns skip saved files, so a stopped run resumes where it ended.
Season = the year it starts (2019 = 2019/20), as everywhere in the project.

    python -m fpl_model.fetch.fetch_fotmob_history probe                      # ~40 requests (~6 min): coverage of 2020/21 and 2021/22
    python -m fpl_model.fetch.fetch_fotmob_history fetch --plan pilot          # Bundesliga, the pilot
    python -m fpl_model.fetch.fetch_fotmob_history fetch --league premier_league --season 2023 --season 2024 --limit 10
    python -m fpl_model.fetch.fetch_fotmob_history fetch --plan full [--hours 10]
    python -m fpl_model.fetch.fetch_fotmob_history fetch --league bundesliga --season 2019
    python -m fpl_model.fetch.fetch_fotmob_history status                      # pages saved and expected, offline
"""
import argparse
import csv
import gzip
import json
import random
import re
import sys
import time
from datetime import UTC, datetime

import requests

from fpl_model import paths

ROOT = paths.RAW / "fotmob" / "history"
LOG = ROOT / "requests_log.csv"
PROBLEMS = ROOT / "problems.csv"
PROBE_OUT = paths.VALIDATION / "fotmob_history_probe_20261216"
MIN_GAP = 7.0
JITTER = 2.0
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36")
FIXTURES_URL = "https://www.fotmob.com/leagues/{id}/fixtures/{slug}?season={season}"
MATCH_URL = "https://www.fotmob.com/match/{id}"

# key -> (FotMob league id, page slug). The probe confirms each id against the page's own details.
LEAGUES = {
    "premier_league": (47, "premier-league"),
    "bundesliga": (54, "bundesliga"),
    "laliga": (87, "laliga"),
    "serie_a": (55, "serie"),
    "ligue_1": (53, "ligue-1"),
}
LAST_SEASON = 2025          # last completed season; the current Premier League season is fetched weekly elsewhere
# Probe of 2026-12-16 (data/validation/fotmob_history_probe_20261216/): match pages before 2020/21 carry no xG or xA
# in any of the five leagues (coverageLevel "ratings"/"lower": no shot map, no expected_* stats; 2014/15 has no player
# stats at all). Season lists start at 2020/21 too (§115).
FIRST_SEASON = 2020
FIRST_WITH_XA = {}          # optional, from the probe (league -> first season with xA); the fetch's own gate also stops at it
# The Premier League is in no plan: our own match table (fbref/FPL, both Opta) covers it from 2017. Fetch only a sample
# with --league premier_league --limit N, to check FotMob against our rows and whether its xA has the 2025 break.
PLANS = {
    "pilot": ["bundesliga"],
    "full": ["bundesliga", "laliga", "serie_a", "ligue_1"],
}


# Waits after a dropped connection, a timeout or a server error (5xx) before trying the same URL again: about an
# hour in all. A 403 or 429 is never retried.
BACKOFF_S = [30, 60, 120, 300, 600, 900, 1800]


class Blocked(Exception):
    pass


class Offline(Exception):
    """The network or the site stayed down through every retry; the run stops and a rerun resumes."""


def season_label(season):
    return f"{season}/{season + 1}"


def next_data(html):
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise ValueError("no __NEXT_DATA__ block")
    return m.group(1)


def page_props(raw_json):
    return json.loads(raw_json)["props"]["pageProps"]


def read_saved(path):
    return page_props(gzip.decompress(path.read_bytes()).decode("utf-8"))


def write_saved(path, raw_json):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(raw_json.encode("utf-8")))
    tmp.replace(path)


class Fetcher:
    """Polite GET: one request at a time, MIN_GAP + jitter apart, every request logged, 403/429 stop the run."""

    def __init__(self, deadline=None):
        self.last = 0.0
        self.n = 0
        self.deadline = deadline
        ROOT.mkdir(parents=True, exist_ok=True)

    def get(self, url):
        """Page text, or None for a 404 and other definite answers. Network failures and 5xx are retried."""
        assert "fotmob.com/api" not in url, url
        for attempt in range(len(BACKOFF_S) + 1):
            status, text = self._once(url)
            if status in (403, 429):
                raise Blocked(f"{status} on {url}")
            if status is not None and status < 500:
                return text if status == 200 else None
            if attempt == len(BACKOFF_S):
                break
            pause = BACKOFF_S[attempt]
            print(f"  {'no connection' if status is None else status}; retrying in {pause} s "
                  f"({attempt + 1}/{len(BACKOFF_S)})", flush=True)
            if self.deadline and time.time() + pause > self.deadline:
                raise TimeoutError("time limit reached while waiting to retry")
            time.sleep(pause)
        raise Offline(f"no answer from {url} after {len(BACKOFF_S)} retries")

    def _once(self, url):
        if self.deadline and time.time() > self.deadline:
            raise TimeoutError("time limit reached")
        wait = self.last + MIN_GAP + random.uniform(0, JITTER) - time.time()
        if wait > 0:
            time.sleep(wait)
        status, text, error = None, "", ""
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en-GB,en;q=0.9"}, timeout=40)
            status, text = r.status_code, r.text
        except requests.RequestException as exc:      # dropped wifi, DNS failure, timeout, reset
            error = type(exc).__name__
        finally:
            self.last = time.time()
            self.n += 1
            new = not LOG.exists()
            with LOG.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["utc", "status", "bytes", "url"])
                w.writerow([datetime.now(UTC).isoformat(timespec="seconds"), status or error, len(text), url])
        print(f"[{self.n}] {status or error} {len(text) // 1024} KB {url}", flush=True)
        return status, text


def problem(league, season, match_id, reason):
    new = not PROBLEMS.exists()
    with PROBLEMS.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc", "league", "season", "match_id", "reason"])
        w.writerow([datetime.now(UTC).isoformat(timespec="seconds"), league, season, match_id, reason])
    print(f"  problem {league} {season} {match_id}: {reason}", flush=True)


def fixtures(fetcher, league, season):
    """The league-season's matches [(id, finished)], from the saved page or a fresh one (saved on first fetch)."""
    fid, slug = LEAGUES[league]
    path = ROOT / league / str(season) / "fixtures.json.gz"
    if path.exists():
        props = read_saved(path)
    else:
        html = fetcher.get(FIXTURES_URL.format(id=fid, slug=slug, season=season_label(season)))
        if html is None:
            return None
        raw = next_data(html)
        props = page_props(raw)
        d = props.get("details") or {}
        if int(d.get("id") or 0) != fid or d.get("selectedSeason") != season_label(season):
            raise ValueError(f"{league} {season}: page is league {d.get('id')} season {d.get('selectedSeason')!r}")
        write_saved(path, raw)
    return [(str(m["id"]), bool((m.get("status") or {}).get("finished")))
            for m in (props.get("fixtures") or {}).get("allMatches") or []]


def check_match(props, match_id, league_id):
    g = props.get("general") or {}
    if str(g.get("matchId")) != str(match_id):
        raise ValueError(f"page is match {g.get('matchId')}")
    if int(g.get("leagueId") or 0) != league_id and int(g.get("parentLeagueId") or 0) != league_id:
        raise ValueError(f"page is league {g.get('leagueId')}")
    if not g.get("finished"):
        raise ValueError("not finished")
    if not (props.get("content") or {}).get("playerStats"):
        raise ValueError("no playerStats")


def coverage(props):
    """What a match page holds for the goal/assist loop: players with minutes, with an xA value, shots with xG."""
    c = props["content"]
    played = with_xa = with_pos = 0
    for v in c["playerStats"].values():
        top = {}
        for sec in v.get("stats") or []:
            top.update({s.get("key"): s.get("stat", {}).get("value") for s in (sec.get("stats") or {}).values()})
        if (top.get("minutes_played") or 0) > 0:
            played += 1
            with_xa += top.get("expected_assists") is not None
    for side in ("homeTeam", "awayTeam"):
        with_pos += sum(1 for p in (c.get("lineup") or {}).get(side, {}).get("starters") or [] if p.get("positionId"))
    shots = (c.get("shotmap") or {}).get("shots") or []
    g = props["general"]
    return {"match_id": g.get("matchId"), "date": (g.get("matchTimeUTCDate") or "")[:10],
            "coverage_level": g.get("coverageLevel"), "players_played": played, "players_with_xA": with_xa,
            "starters_with_position": with_pos, "shots": len(shots),
            "shots_with_xG": sum(1 for s in shots if s.get("expectedGoals") is not None),
            "penalty_shots": sum(1 for s in shots if s.get("situation") == "Penalty")}


NO_DATA = "no player stats"   # fetch_match's answer for a page that arrived but has no player data


def fetch_match(fetcher, league, season, match_id):
    """Saved or fresh page props; NO_DATA for a page without player stats; None when it couldn't be fetched."""
    path = ROOT / league / str(season) / f"{match_id}.json.gz"
    if path.exists():
        return read_saved(path)
    html = fetcher.get(MATCH_URL.format(id=match_id))
    if html is None:
        problem(league, season, match_id, "no page")
        return None
    try:
        raw = next_data(html)
        props = page_props(raw)
        check_match(props, match_id, LEAGUES[league][0])
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        problem(league, season, match_id, str(exc))
        return NO_DATA if "playerStats" in str(exc) else None
    write_saved(path, raw)
    return props


def probe(args):
    """Fixtures page + three spread-out matches per league for a few seasons: where per-player xA and shot xG start."""
    f = Fetcher()
    rows = []
    for league in args.league or list(LEAGUES):
        for season in args.season or [2020, 2021]:
            try:
                fx = fixtures(f, league, season)
            except ValueError as exc:
                rows.append({"league": league, "season": season, "note": str(exc)})
                continue
            if not fx:
                rows.append({"league": league, "season": season, "note": "no fixtures page or no matches"})
                continue
            done = [m for m, fin in fx if fin]
            for m in [done[0], done[len(done) // 2], done[-1]] if done else []:
                props = fetch_match(f, league, season, m)
                rows.append({"league": league, "season": season, "matches_listed": len(fx), "finished": len(done),
                             **(coverage(props) if isinstance(props, dict) else {"match_id": m, "note": str(props)})})
    PROBE_OUT.mkdir(parents=True, exist_ok=True)
    out = PROBE_OUT / "coverage.csv"
    if out.exists():                  # earlier probes' rows are kept; a re-probed match replaces its old row
        with out.open(newline="", encoding="utf-8") as fh:
            seen = {(r["league"], r["season"], r.get("match_id")) for r in rows}
            rows = [r for r in csv.DictReader(fh) if (r["league"], r["season"], r.get("match_id")) not in seen] + rows
    rows.sort(key=lambda r: (r["league"], int(r["season"])))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("league", "season"), k))
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{f.n} requests; coverage in {out}")


def fetch(args):
    leagues = args.league or PLANS[args.plan]
    seasons = args.season
    deadline = time.time() + args.hours * 3600 if args.hours else None
    f = Fetcher(deadline)
    no_data = set()
    try:
        for season in sorted(seasons or range(FIRST_SEASON, LAST_SEASON + 1), reverse=True):
            for league in leagues:
                if not seasons and season < FIRST_WITH_XA.get(league, FIRST_SEASON):
                    continue
                fx = fixtures(f, league, season)
                if fx is None:
                    print(f"{league} {season}: no fixtures page", flush=True)
                    continue
                if league in no_data:
                    continue
                done = [m for m, fin in fx if fin]
                todo = [m for m in done if not (ROOT / league / str(season) / f"{m}.json.gz").exists()]
                print(f"{league} {season}: {len(fx)} listed, {len(todo)} to fetch", flush=True)
                # Coverage gate: the season's first three pages must carry xA and shot xG, else this season and every
                # older one of the league are skipped (seasons run newest first).
                # A page that arrived without player stats counts as "no data"; one that failed to download doesn't.
                first = [p for p in (fetch_match(f, league, season, m) for m in done[:3]) if p is not None]
                if first and not any(isinstance(p, dict) and coverage(p)["players_with_xA"] and coverage(p)["shots_with_xG"]
                                     for p in first):
                    print(f"{league} {season}: no xA/xG on its first pages; skipping it and older seasons", flush=True)
                    no_data.add(league)
                    continue
                if args.limit is not None:      # a sample: the season's pages spread evenly, at most `limit` new ones
                    step = max(1, len(done) // args.limit)
                    todo = [m for m in done[::step] if m in set(todo)][:args.limit]
                for m in todo:
                    fetch_match(f, league, season, m)
    except Blocked as exc:
        print(f"STOPPED: {exc}. Don't retry today; check the site by hand first.", flush=True)
        sys.exit(2)
    except Offline as exc:
        print(f"STOPPED: {exc}. Rerun the same command when the connection is back; it resumes.", flush=True)
        sys.exit(3)
    except TimeoutError:
        print("Time limit reached; rerun the same command to resume.", flush=True)
    print(f"{f.n} requests this run")


def status(_args):
    total = 0
    for league in LEAGUES:
        for d in sorted((ROOT / league).glob("*")) if (ROOT / league).exists() else []:
            fx = d / "fixtures.json.gz"
            listed = len([m for m in (read_saved(fx).get("fixtures") or {}).get("allMatches") or []
                          if (m.get("status") or {}).get("finished")]) if fx.exists() else 0
            saved = len(list(d.glob("[0-9]*.json.gz")))
            total += saved
            print(f"{league:15s} {d.name}: {saved}/{listed}")
    print(f"{total} match pages saved")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--league", action="append", choices=list(LEAGUES))
    p.add_argument("--season", type=int, action="append")
    p.set_defaults(func=probe)
    p = sub.add_parser("fetch")
    p.add_argument("--plan", choices=list(PLANS), default="pilot")
    p.add_argument("--league", action="append", choices=list(LEAGUES))
    p.add_argument("--season", type=int, action="append")
    p.add_argument("--hours", type=float, help="stop cleanly after this long (resume by rerunning)")
    p.add_argument("--limit", type=int, help="a sample: at most this many new pages per league-season, spread evenly")
    p.set_defaults(func=fetch)
    p = sub.add_parser("status")
    p.set_defaults(func=status)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
