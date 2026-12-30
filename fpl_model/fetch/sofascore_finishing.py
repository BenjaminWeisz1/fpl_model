"""Outfield players' career finishing from Sofascore player pages (offline; never makes HTTP requests).

Same pages as the keepers' (`sofascore_keepers.py`): `/player/{id}/statistics/seasons` and one statistics page per
competition and season, frozen under data/raw/sofascore/players/<id>/ by `sofascore_weekly.py import`. Tracked
players: the top TOP_N midfielders and forwards by predicted points (predicted_points.csv Total), plus the top
TOP_DEFENDERS defenders by non-penalty goal rating (player_ratings.csv NPG) among those with more than MIN_NEXT_XMINS
FPL Review xMins over the next NEXT_GAMEWEEKS gameweeks (user decision, 2026-11-19).

This season's Premier League figures are added up from the cached match line-ups and shot maps
(`premier_league_rows`), which the weekly round collection saves anyway, so `plan` never lists that page. They run to
the last collected round.

`build` writes data/current/sourced/sofascore_player_finishing_seasons.csv, one row per player, competition and
season, with NPG = goals - penaltyGoals and NPxG = expectedGoals - penaltiesTaken x the mean xG of a penalty in the
cached match shot maps (the season pages' xG includes penalties; checked against 2026/27 shot maps, §259).

Run locally:
    python -m fpl_model.fetch.sofascore_finishing plan | build
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from fpl_model import paths
from fpl_model.atomic_write import to_csv_atomic
from fpl_model.fetch import fetch_sofascore as f
from fpl_model.fetch import sofascore_keepers as pages

TOP_N = 100
POSITIONS = ('M', 'F')  # user decision: midfielders and forwards only
TOP_FORWARDS = 20  # user request: the forwards chart's players, collected even when outside the top TOP_N
TOP_DEFENDERS = 10  # user decision: plus the best defenders by NPG rating who are expected to play
MIN_NEXT_XMINS = 100
NEXT_GAMEWEEKS = pages.NEXT_GAMEWEEKS
OUT_FILE = 'sofascore_player_finishing_seasons.csv'
STAT_FIELDS = ['appearances', 'minutesPlayed', 'goals', 'penaltyGoals', 'penaltiesTaken', 'expectedGoals',
               'totalShots']


def next_xmins(data=f.DATA):
    """(Web_Name, Team_Short) -> FPL Review xMins over the next NEXT_GAMEWEEKS gameweeks (minutes.csv names are raw)."""
    minutes = pd.read_csv(paths.current_file('minutes.csv', root=data), encoding='utf-8-sig')
    cols = sorted((c for c in minutes.columns if c.endswith('_xMins')), key=lambda c: int(c.split('_')[0]))
    total = minutes[cols[:NEXT_GAMEWEEKS]].sum(axis=1)
    players = pd.read_csv(paths.current_file('players_current.csv', root=data), encoding='utf-8-sig')
    web = {(r.Raw_Web_Name, r.Team_Short): r.Web_Name for r in players.itertuples()}
    return {(web.get((n, t), n), t): x for n, t, x in zip(minutes['Name'], minutes['Team'], total, strict=True)}


def top_defenders(data=f.DATA, n=TOP_DEFENDERS):
    """Web_Name/Team rows of the top *n* defenders by NPG rating with over MIN_NEXT_XMINS predicted minutes."""
    ratings = pd.read_csv(paths.current_file('player_ratings.csv', root=data), encoding='utf-8-sig')
    xmins = next_xmins(data)
    d = ratings[ratings['Pos'] == 'D']
    d = d[[xmins.get((p, t), 0.0) > MIN_NEXT_XMINS for p, t in zip(d['Player'], d['Team'], strict=True)]]
    return d.sort_values('NPG', ascending=False).head(n)


def top_outfield(data=f.DATA, n=TOP_N, defenders=TOP_DEFENDERS, positions=POSITIONS):
    """[(team, full name, Sofascore id)]: the top *n* midfielders and forwards by predicted points, then the
    top *defenders* defenders (`top_defenders`)."""
    pp = pd.read_csv(paths.current_file('predicted_points.csv', root=data), encoding='utf-8-sig')
    top = pp[pp['Pos'].isin(positions)].sort_values('Total', ascending=False).head(n)
    if defenders:
        top = pd.concat([top[['Player', 'Team']], top_defenders(data, defenders)[['Player', 'Team']]])
    players = pd.read_csv(paths.current_file('players_current.csv', root=data), encoding='utf-8-sig')
    top = top.merge(players[['Web_Name', 'Team_Short', 'Player']].rename(columns={'Player': 'Full_Name'}),
                    left_on=['Player', 'Team'], right_on=['Web_Name', 'Team_Short'], how='left')
    return pages.link_ids(top, data, name='Full_Name')


def top_forwards(data=f.DATA):
    """[(team, full name, Sofascore id)]: the TOP_FORWARDS forwards with the most predicted points."""
    return top_outfield(data, TOP_FORWARDS, defenders=0, positions=('F',))


def plan(raw=f.RAW, data=f.DATA):
    tracked = list(dict.fromkeys(top_outfield(data) + top_forwards(data)))
    return pages.plan_pages(raw, tracked, 'expectedGoals', pages.last_break_end(data),
                            skip_premier_league=True)


def premier_league_rows(raw, data=f.DATA):
    """This season's Premier League row for every player with cached pages, summed from the cached matches: the same
    totals as his season page.

    Raises:
        ValueError: a cached match has no shot map, so its penalties are unknown.
    """
    raw = Path(raw)
    totals, season = defaultdict(Counter), {}
    for path in sorted((raw / 'matches' / str(f.CURRENT_SEASON)).glob('*.json')):
        shotmap = raw / 'shotmap' / str(f.CURRENT_SEASON) / path.name
        if not shotmap.exists():
            raise ValueError(f'No shot map for match {path.stem}: collect it (sofascore_weekly plan)')
        env = json.loads(path.read_text(encoding='utf-8'))
        season = env['event']['season']
        for side in ('home', 'away'):
            for player in env['payload'][side]['players']:
                stats = player.get('statistics') or {}
                if not stats.get('minutesPlayed'):
                    continue
                total = totals[player['player']['id']]
                total['appearances'] += 1
                for field in ('minutesPlayed', 'goals', 'expectedGoals', 'totalShots'):
                    total[field] += stats.get(field) or 0
        for shot in pages.load(shotmap)['shotmap']:
            if shot.get('situation') == 'penalty':
                totals[shot['player']['id']]['penaltiesTaken'] += 1
                totals[shot['player']['id']]['penaltyGoals'] += shot.get('shotType') == 'goal'
    names = pages.player_names(data)
    tracked = {int(p.parent.name) for p in (raw / 'players').glob('*/seasons.json')}
    return pd.DataFrame([
        {'Player_ID_Sofascore': pid, 'Player_Sofascore': names['Player_Sofascore'].get(pid, ''),
         'Local_Player': names['Local_Player'].get(pid, ''), 'Tournament_ID': pages.PREMIER_LEAGUE,
         'Tournament': 'Premier League', 'Season_ID': season['id'], 'Season_Label': season['year'],
         'Season_Start': f.CURRENT_SEASON, **{field: total[field] for field in STAT_FIELDS}}
        for pid, total in sorted(totals.items()) if pid in tracked])


def penalty_xg(raw):
    """Mean Sofascore xG of a penalty in the cached match shot maps."""
    xg = [s['xg'] for p in (Path(raw) / 'shotmap').glob('*/*.json') for s in pages.load(p)['shotmap']
          if s.get('situation') == 'penalty' and s.get('xg') is not None]
    if not xg:
        raise ValueError('No cached penalty shots to measure penalty xG from')
    return sum(xg) / len(xg)


def build(raw=f.RAW, data=f.DATA):
    pen_xg = penalty_xg(raw)
    out = pages.season_rows(raw, data, STAT_FIELDS, keep=None)
    league = premier_league_rows(raw, data)
    if not league.empty:
        if not out.empty:  # cached pages for this season are older than the matches
            out = out[(out['Tournament_ID'] != pages.PREMIER_LEAGUE) | (out['Season_Start'] != f.CURRENT_SEASON)]
        out = pd.concat([out, league], ignore_index=True)
    out = out[~out['Player_ID_Sofascore'].isin(pages.goalkeeper_ids(data))] if not out.empty else out
    if out.empty:
        return {'rows': 0}
    out = out.assign(NPG=out['goals'] - out['penaltyGoals'].fillna(0),
                     NPxG=out['expectedGoals'] - out['penaltiesTaken'].fillna(0) * pen_xg,
                     Penalty_xG=pen_xg)
    to_csv_atomic(out.sort_values(['Player_ID_Sofascore', 'Season_Start', 'Tournament_ID']),
                  paths.current_file(OUT_FILE, root=data), index=False, encoding='utf-8-sig')
    return {'rows': len(out), 'players': int(out['Player_ID_Sofascore'].nunique()),
            'with_xg': int(out['expectedGoals'].notna().sum()), 'penalty_xg': round(pen_xg, 3)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['plan', 'build'])
    a = p.parse_args(argv)
    print(json.dumps(plan() if a.action == 'plan' else build(), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
