"""Goal and assist ratings (NPG/90, Assists/90) for every current player.

Replays every player-match in player_match_stats.csv from 2017, starting each player from a rating built from
transfers.csv and new_player_priors.csv, and writes data/current/state/player_goal_assist_ratings.csv. Part-1 stage,
after the team ratings, new-player priors and red-card player factors. The rating learns npxG and xAG; NPG/90 is the
npxG rating times the player's shrunk career finishing (finishing_ratios).

The loop's ratings are then tied to the team forecasts (team_linked_ratings.py; GOAL_MODEL_TEAM_LINK=0 skips it). The
loop's own go to player_goal_assist_ratings_loop.csv every run, to compare the two on each gameweek.

Six steps, one function each: load_inputs, prepare_player_stats, build_initial_ratings, smooth_ratings,
build_rating_rows and link_to_team. Importing the module reads no file; settings are the GOAL_MODEL_* entries in fpl_model/config.py.
With GOAL_MODEL_PREMATCH_LOG set, nothing is written to production.

    python -m fpl_model.player_ratings.build_player_ratings
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from fpl_model import config, paths
from fpl_model.league_rates import current_season
from fpl_model.match_order import chrono_order
from fpl_model.player_ratings.rating_core import (
    filter_drift,
    filter_gain,
    learning_rate,
    predict_per90,
    update_rating,
    venue_coefficient,
)
from fpl_model.player_ratings.team_linked_ratings import build_match_rows, team_linked_ratings
from fpl_model.player_ratings.xag_source_scale import CANON
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE

_DATA = paths.CURRENT

# Starting-rating constants. All four were set by hand and tuned by trial when the model was built; none has been
# fitted. A fitted youth multiplier was tested in place of YOUTH_COEFFICIENT and lost out of time (§113).
POSITION_PRIOR_MINUTES = 500
LEAGUE_COEFFICIENT_MULTIPLIER = 0.7   # discount on output from a league other than the Premier League
YOUTH_COEFFICIENT = 0.75              # share of the position prior a youth player starts at
TEAM_FACTOR_EXPONENT = 0.15           # applied to the new team's attack rating / AVG_NPG_CONCEDED
# Reference non-penalty goals per team-match that team ratings are divided by. Kept typed because the frozen
# new-player prior fits are scaled to it; in the opponent factor it cancels. Dividing the new team's attack by each
# season's mean rating instead tied out of time (§181, §279).
AVG_NPG_CONCEDED = 1.32023
SHRINKAGE_PRIOR = 30                  # pseudo-goals in the finishing ratio with GOAL_MODEL_FINISHING=one, and for keepers
# Pseudo-goals in the live finishing ratio. Chosen: on five leagues the forecasts did best at 55, and anything from
# 50 to 100 did about as well. To refit, run research/player_ratings/finishing_constant.py (§346).
FINISHING_PRIOR = 55

# Settings, declared with their defaults and evidence in fpl_model/config.py.
ALPHA = config.get("GOAL_MODEL_ALPHA")                # learning-rate floor: the lowest weight the most recent match can be given
ALPHA_NPG = config.get("GOAL_MODEL_ALPHA_NPG")        # the same for npxG
ALPHA_NPG_CB = config.get("GOAL_MODEL_ALPHA_NPG_CB")  # the same for centre-backs' npxG
RETURN_H = config.get("GOAL_MODEL_RETURN_H")          # minutes of old rating discounted per season away
PRIOR_K = config.get("GOAL_MODEL_PRIOR_K")            # matches of evidence the starting rating counts as
PRIOR_K_YOUTH = config.get("GOAL_MODEL_PRIOR_K_YOUTH")
OPP_BETA_NPG = config.get("GOAL_MODEL_OPP_BETA_NPG")  # exponent dampening the opponent factor
OPP_BETA_AST = config.get("GOAL_MODEL_OPP_BETA_AST")
XAG_CALIBRATION = config.get("GOAL_MODEL_XAG_CALIBRATION")
PREMATCH_LOG = config.get("GOAL_MODEL_PREMATCH_LOG")
FINISHING = config.get("GOAL_MODEL_FINISHING")        # "cb": centre-backs' finishing shrinks to their own average; "one"
TEAM_LINK = config.get("GOAL_MODEL_TEAM_LINK")        # tie the loop's ratings to the team forecasts
SMOOTHING = config.get("GOAL_MODEL_SMOOTHING")         # "npxg": the filter for npxG, the rule for xAG; "filter"; "rule"
FILTER_NPXG, FILTER_XAG = SMOOTHING in ("filter", "npxg"), SMOOTHING == "filter"
# The filter's drift per match in units of a full match's reading noise (q / r), from §234's one-rate fit on Premier
# League 2018-2023 (steady full-match gains 0.033 npxG, 0.029 xAG): rerun with
# `python -m research.player_ratings.validate_kalman_smoothing fit` (fits.json, K1 q / r). Centre-backs' npxG drifts at
# their floor's steady gain (§235, §306). Frozen fit (§308).
FILTER_DRIFT = {"npxG": 0.0011239092918288597, "xAG": 0.0008427911798677328}
# Entrant position update: a new player's starting rating comes from his listed position in transfers.csv. During his
# first two seasons his rating is pulled towards the rates of the slots he actually plays, less as his own matches
# outweigh the starting rating. The formula is where it is applied, in smooth_ratings.
POS_UPDATE = config.get("GOAL_MODEL_POS_UPDATE")      # whether the entrant position update is on or off
POS_UPDATE_C = (config.get("GOAL_MODEL_POS_UPDATE_C_NPG"), config.get("GOAL_MODEL_POS_UPDATE_C_AST"))  # its strength
POS_UPDATE_KPOS = 1.0                 # weight of the listed position, in 90-minute matches; chosen from 1-32 (§247)
# Match slot -> the position whose rate the position update uses; keepers and unknown slots give no evidence.
_POSITION_UPDATE_SLOTS = {k: v for k, v in CANON.items() if v != "GK"}

# A substitute's per-90 output differs from a starter's, so his prediction carries a fitted uplift for his minutes
# band and the rating stays on the starter scale. Frozen fits (§100, §101).
SUB_UPLIFT = {"npxG": [(15, 1.663), (30, 1.277), (45, 1.170), (999, 0.868)],
              "xAG": [(15, 1.685), (30, 1.276), (45, 1.113), (999, 1.045)]}

# Position groups for the centre-back floor (§235).
_MATCH_GROUP = {"CB": "CB", "LB": "FB", "RB": "FB", "WB": "FB", "DM": "CM", "CM": "CM",
                "AM": "AW", "LM": "AW", "RM": "AW", "LW": "AW", "RW": "AW", "FW": "FW"}
_LISTED_POSITION_GROUP = {"CB": "CB", "FB": "FB", "WB": "FB", "DM": "CM", "CM": "CM", "AM": "AW", "W": "AW", "WM": "AW",
                   "FW": "FW"}

_RATING_COLS = ['Player', 'Season', 'Initial_NPG_Rating', 'Initial_Assist_Rating', 'Team_Attack_Rating']


def position_prior(pos, position_rates):
    """Return the NPG/90 and Assists/90 prior for the set of positions that a new player to the league had played in the past

    A multi-position entry such as "W,AM,FW" is the weighted average of its single positions, each counting twice the
    next (2:1, 4:2:1, ...) (§77).

    Args:
        pos: A single position or a comma-separated list.
        position_rates: position_combinations.csv indexed by Pos.

    Returns:
        ({'NPG/90', 'Assists/90'}, []) or, when a listed position is unknown, (None, the unknown positions).
    """
    parts = [p.strip() for p in str(pos).split(',')]
    unknown = [p for p in parts if p not in position_rates.index]
    if unknown:
        return None, unknown
    weights = [2.0 ** (len(parts) - 1 - i) for i in range(len(parts))]
    return {c: float(np.average(position_rates.loc[parts, c], weights=weights)) for c in ['NPG/90', 'Assists/90']}, []


def build_position_priors(position_rates_df, used):
    """Return the prior of every single position and every combination transfers.csv uses."""
    position_rates = position_rates_df.set_index('Pos')
    rows, bad = [], {}
    for pos in sorted(set(used) | set(position_rates.index)):
        prior, unknown = position_prior(pos, position_rates)
        if unknown:
            bad[pos] = unknown
        else:
            rows.append({'Pos': pos, **prior})
    if bad:
        # Stop here: a blank prior gives a NaN starting rating that then sticks to the player for good.
        raise ValueError(f"transfers.csv uses positions not in position_combinations.csv: {bad}")
    return pd.DataFrame(rows)


@dataclass
class Inputs:
    transfers: pd.DataFrame
    position_rates: pd.DataFrame        # position_combinations.csv: one row per single position
    positions: pd.DataFrame             # single positions and every combination transfers.csv uses
    leagues: pd.DataFrame
    matchlogs: pd.DataFrame             # team_ratings_history.csv
    team_ratings_now: pd.DataFrame      # this season's preseason team ratings
    players_current: pd.DataFrame
    player_stats: pd.DataFrame          # player_match_stats.csv, as read


def load_inputs(data: Path = _DATA) -> Inputs:
    """Read every data file the stage uses, converting transfers.csv's numeric columns to numbers (unreadable cells
    become NaN)."""
    transfers = pd.read_csv(paths.current_file('transfers.csv', root=data))
    for col in ['Prior_Minutes', 'Seasons_Missed', 'Team_Attack_Rating', 'Min_Old', 'npxG_Old', 'xAG_Old', 'NPG_Old',
                'Assists_Old']:
        if col in transfers.columns:
            transfers[col] = pd.to_numeric(transfers[col], errors='coerce')
    position_rates = pd.read_csv(paths.current_file('position_combinations.csv', root=data))
    if position_rates['Pos'].str.contains(',').any():
        raise ValueError("position_combinations.csv must hold single positions only; "
                         "combinations are computed (CHANGELOG §77)")
    positions = build_position_priors(position_rates, transfers['Pos'].dropna())
    return Inputs(
        transfers=transfers, position_rates=position_rates, positions=positions,
        leagues=pd.read_csv(paths.current_file('league_coefficients.csv', root=data)),
        matchlogs=pd.read_csv(paths.current_file('team_ratings_history.csv', root=data)),
        team_ratings_now=pd.read_csv(paths.current_file(f'team_ratings_preseason_{current_season()}.csv', root=data)),
        players_current=pd.read_csv(paths.current_file('players_current.csv', root=data), encoding='utf-8-sig'),
        player_stats=pd.read_csv(paths.current_file('player_match_stats.csv', root=data), encoding='utf-8-sig', low_memory=False),
    )


def prepare_player_stats(playerstats: pd.DataFrame, matchlogs: pd.DataFrame, data: Path = _DATA) -> pd.DataFrame:
    """Return the match rows the loop learns from, in chronological order.

    Adds the red-card adjustment, start flags and match slots, the xAG calibration, the season key and the team's
    attack rating to player_match_stats.csv's rows.
    """
    # Each player's npxG and xAG in a match with a red card become their 11 v 11 equivalent (§136). The factors are
    # keyed on the native Season, so this runs before Season is rewritten below; the data files stay unadjusted.
    red_card_file = paths.current_file('red_card_player_factors.csv', root=data)
    if red_card_file.exists():
        rc = pd.read_csv(red_card_file, encoding='utf-8-sig')
        key = ['Season', 'Player', 'Team', 'Opponent', 'Venue']
        f = playerstats[key].merge(rc[key + ['Factor_npxG', 'Factor_xAG']], on=key, how='left')
        assert len(f) == len(playerstats)
        playerstats['npxG'] = playerstats['npxG'] * f['Factor_npxG'].fillna(1.0).to_numpy()
        playerstats['xAG'] = playerstats['xAG'] * f['Factor_xAG'].fillna(1.0).to_numpy()
        print(f"[§136] red-card factors applied to {int(f['Factor_npxG'].notna().sum())} player-match rows")

    starts = pd.read_csv(paths.current_file('player_match_positions.csv', root=data), encoding='utf-8-sig', low_memory=False,
                         usecols=['Season', 'Team', 'Opponent', 'Venue', 'Player', 'Is_Starter', 'Position_Resolved'])
    starts = starts.drop_duplicates(['Season', 'Team', 'Opponent', 'Venue', 'Player'])
    n_before = len(playerstats)
    playerstats['_PosSeason'] = playerstats['Season']   # native season, the key of the position file
    playerstats = playerstats.merge(starts.rename(columns={'Season': '_StartSeason', 'Is_Starter': '_IsStarter',
                                                           'Position_Resolved': '_MatchPos'}),
                                    left_on=['Season', 'Team', 'Opponent', 'Venue', 'Player'],
                                    right_on=['_StartSeason', 'Team', 'Opponent', 'Venue', 'Player'], how='left')
    assert len(playerstats) == n_before
    playerstats = playerstats.drop(columns='_StartSeason')
    is_sub = playerstats['_IsStarter'].astype(str).str.lower().eq('false')
    print(f"[§101] start flag on {playerstats['_IsStarter'].notna().mean():.1%} of rows; "
          f"substitute rows {int(is_sub.sum())}")

    if XAG_CALIBRATION != "off":
        playerstats['xAG'] = _calibrate_xag(playerstats, data)

    playerstats['_LogSeason'] = playerstats['Season']       # the pre-match rows carry the season as recorded

    # fbref rows take their season from MatchID (380 matches a season from 2017); FPL-era rows keep their own. Never
    # force FPL-era rows to one season: an arrival whose transfers.csv row is a later season would then find no
    # starting rating and his matches would be skipped (§74, §76).
    playerstats['Season'] = np.where(
        playerstats['Data_Source'] == 'fbref',
        2017 + playerstats['MatchID'] // 380,
        playerstats['Season'],
    )

    # The team's attack rating at each match, from team_ratings_history.csv; the club-change adjustment in
    # build_output_table reads it. Season must be in the key, or a fixture takes its first season's rating (§85).
    home_atk = matchlogs[['Season', 'Home', 'Away', 'Home_Attack_Rating']].rename(
        columns={'Home': 'Team', 'Away': 'Opponent', 'Home_Attack_Rating': 'Team_Attack_Rating'})
    home_atk['Venue'] = 'Home'
    away_atk = matchlogs[['Season', 'Away', 'Home', 'Away_Attack_Rating']].rename(
        columns={'Away': 'Team', 'Home': 'Opponent', 'Away_Attack_Rating': 'Team_Attack_Rating'})
    away_atk['Venue'] = 'Away'
    team_atk_lookup = pd.concat([home_atk, away_atk], ignore_index=True).drop_duplicates(
        subset=['Season', 'Team', 'Opponent', 'Venue'])
    atk_fill = playerstats[['Season', 'Team', 'Opponent', 'Venue']].merge(
        team_atk_lookup, on=['Season', 'Team', 'Opponent', 'Venue'], how='left')
    playerstats['Team_Attack_Rating'] = atk_fill['Team_Attack_Rating']
    missing_atk = playerstats['Team_Attack_Rating'].isna().sum()
    if missing_atk > 0:
        print(f"WARNING: {missing_atk} of {len(playerstats)} rows still have no "
              f"Team_Attack_Rating after the lookup -- check Team/Opponent/Venue spelling "
              f"consistency against team_ratings_history.csv")

    return playerstats.assign(_Chrono=chrono_order(playerstats, data)).sort_values('_Chrono').reset_index(drop=True)


def _calibrate_xag(playerstats: pd.DataFrame, data: Path) -> np.ndarray:
    """Return xAG with FPL-era forward and centre-back rows scaled by their slot's assists per expected assist (§243).

    A row without a slot takes the player's most common slot.
    """
    from fpl_model.player_ratings.xag_source_scale import compute_assist_factors
    fpl = playerstats['Data_Source'].eq('FPL_API').to_numpy()
    slot = playerstats['_MatchPos'].map(CANON)
    modal = (playerstats.assign(_s=slot).dropna(subset=['_s'])
             .groupby('Player')['_s'].agg(lambda s: s.value_counts().index[0]))
    slot = slot.fillna(playerstats['Player'].map(modal))
    opta = compute_assist_factors(data, "opta")
    factor = slot.map(opta).where(slot.isin(["FW", "CB"]), 1.0).to_numpy()
    print(f"[§243] xAG calibrated to assists for forwards ({opta['FW']:.3f}) and centre-backs ({opta['CB']:.3f})")
    return np.where(fpl, playerstats['xAG'] * factor, playerstats['xAG'])


def sub_uplift(kind, is_starter, minutes):
    """Return the substitute uplift for a row's minutes band; 1 for a starter or an unknown start flag."""
    if str(is_starter).lower() != 'false':
        return 1.0
    return next(u for upper, u in SUB_UPLIFT[kind] if minutes <= upper)


def build_concede_lookup(matchlogs):
    """Return the goals each opponent is expected to concede, keyed on (Season, Team, Opponent, Venue).

    The value is the opponent's pre-match Defense_Rating scaled so the season's mean is AVG_NPG_CONCEDED: the same
    multiplier the forecast applies in build_simulation_features.py. Never key this on MatchID: FPL-era MatchIDs are
    per-row IDs, not match IDs. Never use the team's own predicted goals instead: they also divide out the player's own
    team's attack (§110).
    """
    concede = {}
    season_mean = pd.concat([
        matchlogs[["Season", "Home_Defense_Rating"]].rename(columns={"Home_Defense_Rating": "Def"}),
        matchlogs[["Season", "Away_Defense_Rating"]].rename(columns={"Away_Defense_Rating": "Def"}),
    ]).groupby("Season")["Def"].mean()
    for _, row in matchlogs.iterrows():
        season, home_team, away_team = row["Season"], row["Home"], row["Away"]
        scale = AVG_NPG_CONCEDED / season_mean[season]
        concede[(season, home_team, away_team, "Home")] = row["Away_Defense_Rating"] * scale
        concede[(season, away_team, home_team, "Away")] = row["Home_Defense_Rating"] * scale
    return concede


class InitialRatings(NamedTuple):
    initial: pd.DataFrame          # every branch: the loop's starting ratings
    first_season: pd.DataFrame     # every branch but 'second season': the fallback for players with no match
    second_season: pd.DataFrame    # returners' new-league priors, blended in at their first match back
    youth: pd.DataFrame            # youth rows, which take PRIOR_K_YOUTH


def build_initial_ratings(transfers_df, positions_df, leagues_df, data: Path = _DATA) -> InitialRatings:
    """Return the starting ratings of every transfers.csv row.

    Six branches by row type (keepers, 2016 baselines, arrivals since 2017, missed seasons, youth, second seasons),
    then the new team's attack factor, then the fitted new-player priors from new_player_priors.csv, which replace the
    rows they cover (§103).
    """
    transfers_df = transfers_df.copy()
    rates = positions_df[['Pos', 'NPG/90', 'Assists/90']]
    coefficients = leagues_df[['League', 'Coefficient']]

    gk_df = transfers_df[(transfers_df['Pos'] == 'GK') & (transfers_df['Notes'] != 'second season')]
    gk_df = gk_df.merge(rates, on='Pos', how='left')
    gk_df['Initial_NPG_Rating'] = gk_df['NPG/90']
    gk_df['Initial_Assist_Rating'] = gk_df['Assists/90']

    # 2016 rows hold Premier League output from before the match data starts.
    transfers_2016_df = transfers_df[(transfers_df['Season'] == 2016) & (transfers_df['Pos'] != 'GK')]
    transfers_2016_df = transfers_2016_df.merge(rates, on='Pos', how='left')
    transfers_2016_df['Initial_NPG_Rating'] = (
        (transfers_2016_df['NPG_Old'] + transfers_2016_df['NPG/90'] * POSITION_PRIOR_MINUTES / 90) /
        ((transfers_2016_df['Min_Old'] / 90) + POSITION_PRIOR_MINUTES / 90)
    )
    transfers_2016_df['Initial_Assist_Rating'] = (
        (transfers_2016_df['Assists_Old'] + transfers_2016_df['Assists/90'] * POSITION_PRIOR_MINUTES / 90) /
        ((transfers_2016_df['Min_Old'] / 90) + POSITION_PRIOR_MINUTES / 90)
    )

    transfers_df['npxG_Old'] = transfers_df['npxG_Old'].fillna(transfers_df['NPG_Old'])
    transfers_df['xAG_Old'] = transfers_df['xAG_Old'].fillna(transfers_df['Assists_Old'])

    epl_coefficient = leagues_df.loc[leagues_df['League'] == 'Premier League', 'Coefficient'].values[0]

    since_2017 = transfers_df[
        (transfers_df['Season'] > 2016) & (transfers_df['Notes'] != 'youth') &
        (transfers_df['Notes'] != 'second season') & (transfers_df['Notes'] != 'missed season') &
        (transfers_df['Pos'] != 'GK')
    ]
    since_2017 = since_2017.merge(coefficients, on='League', how='left')
    since_2017 = since_2017.merge(rates, on='Pos', how='left')
    since_2017['Initial_NPG_Rating'] = (
        (LEAGUE_COEFFICIENT_MULTIPLIER * since_2017['Coefficient'] / epl_coefficient) *
        (since_2017['npxG_Old'] + since_2017['NPG/90'] * POSITION_PRIOR_MINUTES / 90) /
        ((since_2017['Min_Old'] / 90) + POSITION_PRIOR_MINUTES / 90)
    )
    since_2017['Initial_Assist_Rating'] = (
        (LEAGUE_COEFFICIENT_MULTIPLIER * since_2017['Coefficient'] / epl_coefficient) *
        (since_2017['xAG_Old'] + since_2017['Assists/90'] * POSITION_PRIOR_MINUTES / 90) /
        ((since_2017['Min_Old'] / 90) + POSITION_PRIOR_MINUTES / 90)
    )

    missed = transfers_df[(transfers_df['Notes'] == 'missed season') & (transfers_df['Pos'] != 'GK')]
    missed = missed.merge(coefficients, on='League', how='left')
    missed = missed.merge(rates, on='Pos', how='left')
    half = POSITION_PRIOR_MINUTES / 2
    missed['Initial_NPG_Rating'] = np.where(
        missed['League'] == 'Premier League',
        ((missed['NPG_Old'] + missed['NPG/90'] * half / 90) / ((missed['Min_Old'] / 90) + half / 90)),
        (LEAGUE_COEFFICIENT_MULTIPLIER * missed['Coefficient'] / epl_coefficient) *
        (missed['npxG_Old'] + missed['NPG/90'] * half / 90) / ((missed['Min_Old'] / 90) + half / 90)
    )
    missed['Initial_Assist_Rating'] = np.where(
        missed['League'] == 'Premier League',
        ((missed['Assists_Old'] + missed['Assists/90'] * half / 90) / ((missed['Min_Old'] / 90) + half / 90)),
        (LEAGUE_COEFFICIENT_MULTIPLIER * missed['Coefficient'] / epl_coefficient) *
        (missed['xAG_Old'] + missed['Assists/90'] * half / 90) / ((missed['Min_Old'] / 90) + half / 90)
    )

    # Youth players have no senior output to start from.
    youth_df = transfers_df[(transfers_df['Notes'] == 'youth') & (transfers_df['Pos'] != 'GK')]
    youth_df = youth_df.merge(rates, on='Pos', how='left')
    youth_df['Initial_NPG_Rating'] = np.where(youth_df['Pos'] != 'FW', YOUTH_COEFFICIENT * youth_df['NPG/90'],
                                              0.7 * youth_df['NPG/90'])
    youth_df['Initial_Assist_Rating'] = YOUTH_COEFFICIENT * youth_df['Assists/90']

    # Returners' output in the league they come back from; smooth_ratings blends it with their old rating.
    second = transfers_df[(transfers_df['Notes'] == 'second season') & (transfers_df['Pos'] != 'GK')]
    second = second.merge(coefficients, on='League', how='left')
    second = second.merge(rates, on='Pos', how='left')
    second['Initial_NPG_Rating'] = (
        (LEAGUE_COEFFICIENT_MULTIPLIER * second['Coefficient'] / epl_coefficient) *
        (second['npxG_Old'] + second['NPG/90'] * POSITION_PRIOR_MINUTES / 90) /
        ((second['Min_Old'] / 90) + POSITION_PRIOR_MINUTES / 90)
    )
    second['Initial_Assist_Rating'] = (
        (LEAGUE_COEFFICIENT_MULTIPLIER * second['Coefficient'] / epl_coefficient) *
        (second['xAG_Old'] + second['Assists/90'] * POSITION_PRIOR_MINUTES / 90) /
        ((second['Min_Old'] / 90) + POSITION_PRIOR_MINUTES / 90)
    )

    first_season_df = pd.concat([d[_RATING_COLS] for d in (gk_df, transfers_2016_df, since_2017, missed, youth_df)])
    initial_ratings_df = pd.concat([d[_RATING_COLS]
                                    for d in (gk_df, transfers_2016_df, since_2017, missed, youth_df, second)])
    for d in (initial_ratings_df, first_season_df):
        team_factor = (d['Team_Attack_Rating'] / AVG_NPG_CONCEDED) ** TEAM_FACTOR_EXPONENT
        d['Initial_NPG_Rating'] = d['Initial_NPG_Rating'] * team_factor
        d['Initial_Assist_Rating'] = d['Initial_Assist_Rating'] * team_factor

    # Stop on a blank blend input: it turns the player's rating NaN at his first match back, for good (§185).
    blend_inputs = ['Initial_NPG_Rating', 'Initial_Assist_Rating', 'Prior_Minutes', 'Seasons_Missed']
    bad_blend = second[second[blend_inputs].isna().any(axis=1)]
    if len(bad_blend):
        raise SystemExit("transfers.csv 'second season' rows with a NaN blend input (fill Min_Old, NPG_Old, "
                         "Assists_Old, Prior_Minutes, Seasons_Missed; check League and Pos):\n"
                         f"{bad_blend[['Player', 'Season', 'League'] + blend_inputs].to_string(index=False)}")

    # Arrivals in the league groups whose fitted prior passed the out-of-time test take it from
    # new_player_priors.csv (§103, §104). It carries its own fitted new-team factor, so it replaces the rating after
    # the team factor above rather than before.
    new_priors_file = config.get("GOAL_MODEL_NEW_PRIORS_FILE") or paths.current_file('new_player_priors.csv', root=data)
    if new_priors_file.exists():
        npr = pd.read_csv(new_priors_file, encoding='utf-8-sig')
        npr = npr[npr['Adopted'].astype(str).str.lower() == 'true']
        assert not npr.duplicated(['Player', 'Season']).any(), "new_player_priors.csv repeats a Player/Season"
        npr = npr.set_index(['Player', 'Season'])[['Initial_NPG_Rating', 'Initial_Assist_Rating']]
        n_hit = 0
        for d in (initial_ratings_df, first_season_df):
            key = pd.MultiIndex.from_arrays([d['Player'], d['Season']])
            hit = np.asarray(key.isin(npr.index))
            d.loc[hit, ['Initial_NPG_Rating', 'Initial_Assist_Rating']] = npr.loc[key[hit]].to_numpy()
            n_hit = max(n_hit, int(hit.sum()))
        print(f"[§103] new-player priors from {new_priors_file.name}: {n_hit} transfers.csv rows")
    else:
        print(f"WARNING: {new_priors_file.name} missing -- new arrivals use the old transfers.csv priors "
              f"(run build_new_player_priors.py)")
    return InitialRatings(initial_ratings_df, first_season_df, second, youth_df)


def _classify_entrant(notes, season, league, pos):
    """Return a transfers.csv row's entry type for the position update, or None if it is not an entrant."""
    notes = notes if isinstance(notes, str) else ""
    if not isinstance(pos, str) or "GK" in pos:
        return None
    if notes in ("second season", "youth", "missed season"):
        return notes
    if season > 2016 and league != "Premier League":
        return "arrival"
    return None


def index_entrants(transfers_df) -> dict:
    """Return {(Player, Season): (entry type or None, listed Pos)} for the entrant position update."""
    rows = {}
    for second in (False, True):   # a 'second season' row wins a (player, season) tie, as in initial_ratings_df
        for r in transfers_df.itertuples(index=False):
            if (r.Notes == 'second season') == second:
                rows[(r.Player, r.Season)] = (_classify_entrant(r.Notes, r.Season, r.League, r.Pos), r.Pos)
    return rows


def build_listed_group_lookup(transfers_df) -> dict:
    """Return {Player: (seasons, group of each row's first listed position)} for the centre-back floor."""
    tg = transfers_df[['Player', 'Season', 'Pos']].dropna().copy()
    tg['g'] = tg['Pos'].str.split(',').str[0].str.strip().map(_LISTED_POSITION_GROUP)
    tg = tg.sort_values('Season', kind='stable')
    return {p: (g['Season'].to_numpy(), g['g'].to_numpy()) for p, g in tg.groupby('Player')}


def _find_listed_group(groups, player, season):
    """Return the player's group from his latest transfers.csv row up to `season`, or None."""
    v = groups.get(player)
    if v is None:
        return None
    i = np.searchsorted(v[0], season, side='right') - 1
    return v[1][i] if i >= 0 and isinstance(v[1][i], str) else None


@dataclass
class LoopContext:
    """The lookups smooth_ratings needs besides the match rows."""
    priors: InitialRatings
    position_rates: pd.DataFrame        # indexed by Pos
    entrants: dict                      # index_entrants()
    listed_groups: dict                        # build_listed_group_lookup()
    record: bool = False                # keep every row's pre-match rating in `prematch`
    prematch: pd.DataFrame | None = None


def smooth_ratings(player_stats, concede_lu, ctx: LoopContext):
    """Run the rating loop over every match row in order and return the final ratings.

    Before each match the player's rating predicts his npxG and xAG per 90 (venue, opponent and substitute factors
    applied); after it, the rating moves towards the actual by a learning rate that starts at 1 / (matches + K) and
    never falls below its floor, scaled by minutes / 90. The starting rating counts as K matches of evidence: with K =
    16, a player's first full match moves his rating 1/16 of the way towards the actual, and the floor takes over
    after 24 matches for xAG, 13 for npxG and 40 for centre-backs' npxG, at the default floors. With
    GOAL_MODEL_SMOOTHING=npxg (the default) the npxG rating's rate comes from the filter instead (filter_gain; §308, §309).

    Every run replays the whole history rather than adding the new gameweek to last week's ratings, because past
    inputs change between runs: the new-player priors and red-card factors are rebuilt just before this stage, part
    1 re-derives past matches' goals, penalties and red-card npxG and re-pulls gameweeks FPL hasn't checked yet
    (§266), and transfers.csv is edited by hand. Updating only the new matches would mix old and new versions of
    those inputs. It would also need the loop's state (match counts, career totals) saved between runs, which the
    output doesn't hold. A full replay takes about 30 seconds, and its output depends only on the input files.

    Args:
        player_stats: prepare_player_stats' rows.
        concede_lu: build_concede_lookup's table.
        ctx: Starting ratings and lookups.

    Returns:
        ({player: (npxG rating, xAG rating)}, squared error per row for npxG, the same for xAG).
    """
    second_season_df, initial_ratings_df = ctx.priors.second_season, ctx.priors.initial
    position_rates = ctx.position_rates

    def listed_rates(pos):
        prior, _ = position_prior(pos, position_rates)
        return (prior['NPG/90'], prior['Assists/90'])

    ratings = {}
    total_npxg_sq = 0.0
    total_xag_sq = 0.0
    n_rows = 0
    player_stats["PriorMatches"] = player_stats.groupby("Player").cumcount()

    youth_keys = set(zip(ctx.priors.youth["Player"], ctx.priors.youth["Season"]))
    youth_start = set()                 # players whose rating started from a youth row
    prematch_rows = []
    last_group = {}                     # player -> group of his last match with a slot
    filter_var = {}                     # player -> [npxG, xAG] rating variance (the filter only)
    drift_npxg_cb = filter_drift(ALPHA_NPG_CB)
    entrant_states = {}                 # player -> entrant position-update state
    n_shifted = 0
    # Lookups built once: scanning the tables on every row took most of the run.
    second_season_keys = set(zip(second_season_df["Player"], second_season_df["Season"]))
    firsts = player_stats.drop_duplicates(["Player", "Season"])
    first_match_id = dict(zip(zip(firsts["Player"], firsts["Season"]), firsts["MatchID"]))

    for row in player_stats.to_dict("records"):
        minutes = row.get("Minutes", 0)
        if minutes <= 0:
            continue
        entrant_start = None                 # (entry type, Pos) when an entrant's segment starts at this row
        reblended = False
        player = row["Player"]
        venue = row["Venue"]
        opp = row["Opponent"]
        m_id = row["MatchID"]
        npxg90 = (row.get("npxG", 0.0) or 0.0) * 90.0 / minutes
        xag90 = (row.get("xAG", 0.0) or 0.0) * 90.0 / minutes
        season = row["Season"]

        if (player, season) in second_season_keys:
            # A returner with no earlier rating (his first-stint transfers.csv row is missing) starts from his
            # 'second season' row alone.
            if m_id == first_match_id[(player, season)] and player not in ratings:
                print(f"WARNING: {player} ({season}) is a 'second season' row without an earlier rating; "
                      f"its prior is used as his starting rating")
            elif m_id == first_match_id[(player, season)]:
                prev_npxg_rating, prev_xag_rating = ratings[player]
                initial_row = second_season_df[(second_season_df["Player"] == player)
                                               & (second_season_df["Season"] == season)]
                if not initial_row.empty:
                    initial_npxg = initial_row["Initial_NPG_Rating"].values[0]
                    initial_xag = initial_row["Initial_Assist_Rating"].values[0]
                    prior_min = initial_row["Prior_Minutes"].values[0]
                    seasons_out = initial_row["Seasons_Missed"].values[0]
                    # RETURN_H minutes of discount per season away (§114); inf = the new-league prior only
                    w = 0.0 if np.isinf(RETURN_H) else prior_min / (prior_min + RETURN_H * seasons_out)
                    blended_npxg = w * prev_npxg_rating + (1 - w) * initial_npxg
                    blended_xag = w * prev_xag_rating + (1 - w) * initial_xag
                    ratings[player] = (blended_npxg, blended_xag)
                    reblended = True
                    entrant_start = ("second season", initial_row["Pos"].values[0])

        venue_coef = venue_coefficient(venue, HOME_ADVANTAGE)
        opp_concede = concede_lu.get((season, row["Team"], opp, venue), AVG_NPG_CONCEDED)
        opp_ratio = opp_concede / AVG_NPG_CONCEDED

        starting = player not in ratings
        if not starting:
            npxg_rating, xag_rating = ratings[player]
        else:
            # First match: start from his latest transfers.csv row up to this season. Not an exact-season match: a
            # row's season and the player's first match in the data don't always coincide.
            candidates = initial_ratings_df[
                (initial_ratings_df['Player'] == player) & (initial_ratings_df['Season'] <= season)
            ].sort_values('Season')
            if candidates.empty:
                continue    # no transfers.csv row yet: the player isn't rated
            npxg_rating = candidates['Initial_NPG_Rating'].values[-1]
            entrant_start = ctx.entrants.get((player, candidates['Season'].values[-1]), (None, None))
            xag_rating = candidates['Initial_Assist_Rating'].values[-1]
            if (player, candidates['Season'].values[-1]) in youth_keys:
                youth_start.add(player)

        prior_matches = row["PriorMatches"]
        k_prior = PRIOR_K_YOUTH if player in youth_start else PRIOR_K
        alpha_xag = learning_rate(prior_matches, k_prior, ALPHA, minutes)

        # The row's position group decides the npxG floor (or the filter's npxG drift).
        grp = _MATCH_GROUP.get(row["_MatchPos"]) if isinstance(row["_MatchPos"], str) else None
        if grp is None:
            grp = last_group.get(player, _find_listed_group(ctx.listed_groups, player, row["_PosSeason"]))
        if grp is not None:
            last_group[player] = grp
        if FILTER_NPXG:
            # The filter (§234, §308): a rating starts, or restarts at a returner's blend, with variance 1 / K (the
            # starting rating worth K full matches); before each later match it grows by the drift, so the rating
            # keeps learning; each match's weight is filter_gain, which a cameo barely uses up.
            if starting or reblended:
                filter_var[player] = [1.0 / k_prior, 1.0 / k_prior]
            else:
                filter_var[player][0] += drift_npxg_cb if grp == "CB" else FILTER_DRIFT["npxG"]
                filter_var[player][1] += FILTER_DRIFT["xAG"]
            if FILTER_XAG:
                alpha_xag = filter_gain(filter_var[player][1], minutes)

        state = None
        if POS_UPDATE:
            # Start a new entrant segment, or end the update when a non-entrant row starts here.
            if entrant_start is not None:
                if entrant_start[0] is not None:
                    # s0: first season; pl: listed position's (npxG, xAG) rates; s: share of the starting rating
                    # still in each rating; d: the shift applied so far; sw, swr: minutes / 90 played in known slots,
                    # and those minutes times each slot's rates.
                    entrant_states[player] = {"s0": int(row["_PosSeason"]), "pl": listed_rates(entrant_start[1]),
                                              "s": [1.0, 1.0], "d": [0.0, 0.0], "sw": 0.0, "swr": [0.0, 0.0]}
                else:
                    entrant_states.pop(player, None)
            state = entrant_states.get(player)
            if state is not None and int(row["_PosSeason"]) > state["s0"] + 1:
                del entrant_states[player]   # past his first two seasons: the shift stays, it stops moving
                state = None
            if state is not None:
                # Entrant position update (§247, §249): for a player in his first two seasons, the shift is
                # c x s x (p - listed rate), where s is the share of the starting rating still in the rating and p
                # blends the listed rate (weight POS_UPDATE_KPOS) with the rates of the slots he has played (minutes /
                # 90 each). The rating moves by the change in the shift since his last match.
                d = [(POS_UPDATE_KPOS * state["pl"][k] + state["swr"][k]) / (POS_UPDATE_KPOS + state["sw"]) - state["pl"][k]
                     for k in (0, 1)]
                npxg_rating += POS_UPDATE_C[0] * state["s"][0] * (d[0] - state["d"][0])
                xag_rating += POS_UPDATE_C[1] * state["s"][1] * (d[1] - state["d"][1])
                n_shifted += d != state["d"]
                state["d"] = d

        # Per-90 predictions, compared with the per-90 actuals: the rating is a per-90 rate, as the forecast uses it.
        # Never scale the prediction by minutes again here: the loop would learn per-appearance rates and under-rate
        # part-time players (§86, §87). Keep each product in this order; regrouping changes the floating-point result.
        uplift_npxg, uplift_xag = sub_uplift("npxG", row["_IsStarter"], minutes), sub_uplift("xAG", row["_IsStarter"], minutes)
        pred_npxg_90 = predict_per90(npxg_rating, venue_coef, opp_ratio, OPP_BETA_NPG, uplift_npxg)
        pred_xag_90 = predict_per90(xag_rating, venue_coef, opp_ratio, OPP_BETA_AST, uplift_xag)
        weight = minutes / 90.0

        total_npxg_sq += ((npxg90 - pred_npxg_90) * weight) ** 2
        total_xag_sq += ((xag90 - pred_xag_90) * weight) ** 2
        n_rows += 1

        if PREMATCH_LOG or ctx.record:
            prematch_rows.append((player, row["Team"], opp, venue, int(m_id), row["Data_Source"],
                                  int(row["_LogSeason"]), float(npxg_rating), float(xag_rating),
                                  float(npxg90), float(pred_npxg_90), float(xag90),
                                  float(pred_xag_90), float(weight),
                                  float(opp_ratio), str(row["_IsStarter"])))

        if FILTER_NPXG:
            alpha_npxg = filter_gain(filter_var[player][0], minutes)
        else:
            alpha_npxg = learning_rate(prior_matches, k_prior, ALPHA_NPG_CB if grp == "CB" else ALPHA_NPG, minutes)
        updated_npxg, updated_xag = pred_npxg_90 > 0, pred_xag_90 > 0
        npxg_rating = update_rating(npxg_rating, npxg90, pred_npxg_90, alpha_npxg)
        xag_rating = update_rating(xag_rating, xag90, pred_xag_90, alpha_xag)
        if state is not None:
            # A shift can take a rating to 0 or below (an entrant listed far above the slots he plays), where the
            # update above can't move it. Apply the same update in its additive form, r + alpha x (actual /
            # multiplier - r), so the rating keeps learning, as in the replay the position update was tested on (§247).
            mult_npxg = venue_coef * opp_ratio ** OPP_BETA_NPG * uplift_npxg
            mult_xag = venue_coef * opp_ratio ** OPP_BETA_AST * uplift_xag
            if not updated_npxg and npxg_rating <= 0 and mult_npxg > 0:
                npxg_rating += alpha_npxg * (npxg90 / mult_npxg - npxg_rating)
                updated_npxg = True
            if not updated_xag and xag_rating <= 0 and mult_xag > 0:
                xag_rating += alpha_xag * (xag90 / mult_xag - xag_rating)
                updated_xag = True
            # The starting rating's share decays with each update; the played slots add to the position evidence.
            state["s"][0] *= 1 - (alpha_npxg if updated_npxg else 0.0)
            state["s"][1] *= 1 - (alpha_xag if updated_xag else 0.0)
            slot = _POSITION_UPDATE_SLOTS.get(row["_MatchPos"]) if isinstance(row["_MatchPos"], str) else None
            if slot is not None:
                state["sw"] += weight
                state["swr"][0] += weight * position_rates.at[slot, 'NPG/90']
                state["swr"][1] += weight * position_rates.at[slot, 'Assists/90']
        if FILTER_NPXG:
            filter_var[player][0] *= 1 - (alpha_npxg if updated_npxg else 0.0)
            filter_var[player][1] *= 1 - (alpha_xag if updated_xag else 0.0)
        if not (np.isfinite(npxg_rating) and np.isfinite(xag_rating)):
            raise SystemExit(f"NaN rating for {player} ({season} v {opp}): NPG {npxg_rating}, assists {xag_rating}; "
                             f"check his transfers.csv rows (§185)")
        ratings[player] = (npxg_rating, xag_rating)

    mse_npxg = total_npxg_sq / n_rows if n_rows else 0.0
    mse_xag = total_xag_sq / n_rows if n_rows else 0.0
    print(f"Squared error per player-match, all seasons: npxG {mse_npxg:.5f}  xAG {mse_xag:.5f} "
          f"(held-out figures: tools/accuracy_report.py)")
    if POS_UPDATE:
        print(f"[§249] entrant position update on (c npxG {POS_UPDATE_C[0]}, xAG {POS_UPDATE_C[1]}, Kpos "
              f"{POS_UPDATE_KPOS:g}): {n_shifted} rows shifted")
    if PREMATCH_LOG or ctx.record:
        ctx.prematch = pd.DataFrame(prematch_rows, columns=[
            "Player", "Team", "Opponent", "Venue", "MatchID", "Data_Source", "Season",
            "NPG_Rating_Pre", "Assist_Rating_Pre", "npxg90", "pred_goals_90", "xag90",
            "pred_ast_90", "weight", "Opp_Factor", "Is_Starter"])
    if PREMATCH_LOG:
        ctx.prematch.to_csv(PREMATCH_LOG, index=False, encoding="utf-8-sig")
        print(f"Wrote {len(prematch_rows)} pre-match rating rows to {PREMATCH_LOG}")
    return ratings, mse_npxg, mse_xag


def finishing_ratios(playerstats, players_current, listed_groups) -> dict:
    """Return {player: career finishing, goals per npxG, shrunk}, which turns an npxG rating into goals.

    With GOAL_MODEL_FINISHING=cb the ratio is (goals + 55 m) / (npxG + 55). m is 1, moved towards centre-backs' own
    goals per npxG by the share of his minutes a player has spent there: they score about 15% fewer goals than their
    npxG, and a ratio shrunk towards 1 left that in their forecasts (§346). A player with no match by position uses
    his transfers.csv position. Goalkeepers, and everyone with GOAL_MODEL_FINISHING=one, keep (goals + 30) / (npxG + 30).
    """
    goals = playerstats['Goals'].fillna(0) - playerstats['PK'].fillna(0)
    rows = pd.DataFrame({'Player': playerstats['Player'], 'goals': goals, 'npxG': playerstats['npxG'].fillna(0),
                         'minutes': playerstats['Minutes'].fillna(0),
                         'group': playerstats['_MatchPos'].map(_MATCH_GROUP)})
    career = rows.groupby('Player')[['goals', 'npxG']].sum()
    ratios = ((career.goals + SHRINKAGE_PRIOR) / (career.npxG + SHRINKAGE_PRIOR)).to_dict()
    if FINISHING == "one":
        return ratios

    at_cb = rows.group.eq('CB')
    cb_average = ((rows.goals[at_cb].sum() + SHRINKAGE_PRIOR) / (rows.npxG[at_cb].sum() + SHRINKAGE_PRIOR))
    known = rows[rows.group.notna()]
    minutes = known.groupby('Player').minutes.sum()
    cb_minutes = known[known.group.eq('CB')].groupby('Player').minutes.sum()
    cb_share = (cb_minutes.reindex(minutes.index).fillna(0) / minutes[minutes > 0]).dropna().to_dict()
    print(f"[§346] finishing shrunk with {FINISHING_PRIOR} pseudo-goals; centre-backs' average {cb_average:.3f}")
    for player, position in zip(players_current['Player'], players_current['Pos'], strict=True):
        if position == 'G':
            continue
        share = cb_share.get(player)
        if share is None:
            share = float(_find_listed_group(listed_groups, player, current_season()) == 'CB')
        centre = 1 + share * (cb_average - 1)
        own = career.loc[player] if player in career.index else {'goals': 0.0, 'npxG': 0.0}
        ratios[player] = (own['goals'] + FINISHING_PRIOR * centre) / (own['npxG'] + FINISHING_PRIOR)
    return ratios


def build_rating_rows(final_ratings, inp: Inputs, playerstats, priors: InitialRatings) -> pd.DataFrame:
    """Return current players' NPG/90 and Assists/90 by full name, with the finishing ratio used (Conversion).

    Clamps negative ratings, gives players with no match their starting rating, adjusts players who have changed club
    since their last match, and turns the npxG rating into NPG/90 with the player's shrunk finishing.
    """
    players_current = inp.players_current
    # A position-update shift can leave a rating below 0 mid-segment; a forecast rate never is.
    neg = [p for p, (g, a) in final_ratings.items() if g < 0 or a < 0]
    if neg:
        print(f"[§249] {len(neg)} final ratings below 0 set to 0: {', '.join(sorted(neg)[:10])}")
        final_ratings = {p: (max(g, 0.0), max(a, 0.0)) for p, (g, a) in final_ratings.items()}

    initial_ratings_dict = priors.first_season.set_index(["Player", "Season"])[
        ["Initial_NPG_Rating", "Initial_Assist_Rating"]].to_dict("index")
    current_player_names = set(players_current['Player'])
    for player in current_player_names:
        if player not in final_ratings:
            matches = [k for k in initial_ratings_dict if k[0] == player]
            if matches:
                latest_key = max(matches, key=lambda k: k[1])
                init = initial_ratings_dict[latest_key]
                final_ratings[player] = (init["Initial_NPG_Rating"], init["Initial_Assist_Rating"])

    # A player who has changed club since his last match moves with the difference in team attack until his first
    # match for the new club updates the rating directly. The coefficients are the original hand-set values: refitted
    # multiplicative factors and an own-team term found no out-of-time gain on movers (§280, §281). A rating pushed to
    # 0 or below is halved instead. Returners with a 'second season' row are included: that prior enters only at
    # their first match back.
    team_ratings_now = inp.team_ratings_now
    for player, (npxg_rating, xag_rating) in list(final_ratings.items()):
        if player not in current_player_names:
            continue
        data = playerstats[playerstats['Player'] == player]
        if len(data) == 0:
            continue
        prev_team = data.tail(1).Team.values[0]
        curr_team_row = players_current[players_current['Player'] == player]
        if curr_team_row.empty:
            continue
        curr_team = curr_team_row['Team'].values[0]
        if prev_team != curr_team:
            prev_team_atk_rating = data.tail(1).Team_Attack_Rating.values[0]
            curr_team_row_rating = team_ratings_now[team_ratings_now['Team'] == curr_team]
            if curr_team_row_rating.empty:
                continue
            curr_team_atk_rating = curr_team_row_rating['Attack_Rating'].values[0]
            new_npxg_rating = npxg_rating + 0.031 * (curr_team_atk_rating - prev_team_atk_rating) + 0.001
            new_xag_rating = xag_rating + 0.026 * (curr_team_atk_rating - prev_team_atk_rating) + 0.002
            if new_npxg_rating <= 0:
                new_npxg_rating = npxg_rating / 2
            if new_xag_rating <= 0:
                new_xag_rating = xag_rating / 2
            final_ratings[player] = (new_npxg_rating, new_xag_rating)

    filtered_final_ratings = {p: r for p, r in final_ratings.items() if p in current_player_names}

    conversion_lookup = finishing_ratios(playerstats, players_current, build_listed_group_lookup(inp.transfers))

    # fill_transfer_team_ratings.py fills these.
    missing_atk = inp.transfers[inp.transfers['Team_Attack_Rating'].isna()]
    if len(missing_atk) > 0:
        print(f"\nWARNING: {len(missing_atk)} rows in transfers.csv have a BLANK Team_Attack_Rating:")
        print(missing_atk[['Player', 'Season', 'Notes']].to_string(index=False))
        print()

    out_rows = []
    for p, (g, a) in filtered_final_ratings.items():
        conversion = conversion_lookup.get(p, 1.0)
        out_rows.append({'Player': p, 'NPG/90': g * conversion, 'Assists/90': a, 'Conversion': conversion})

    return pd.DataFrame(out_rows).merge(players_current[['Player', 'Web_Name', 'Pos', 'Team', 'Price']], on='Player', how='left')


def build_output_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Return build_rating_rows' table in the output's form, keyed on Web_Name; stop on a blank rating."""
    out_df = rows.copy()
    out_df['Player'] = out_df['Web_Name']
    out_df = out_df[['Player', 'Pos', 'Team', 'Price', 'NPG/90', 'Assists/90']]
    out_df = out_df.sort_values('NPG/90', ascending=False)
    still_null = out_df[out_df[['NPG/90', 'Assists/90']].isna().any(axis=1)]
    if len(still_null):
        raise SystemExit(f"NaN ratings, nothing written (§185):\n"
                         f"{still_null[['Player', 'Team']].to_string(index=False)}")
    return out_df


def link_to_team(rows: pd.DataFrame, inp: Inputs, ctx: LoopContext, data: Path = _DATA) -> pd.DataFrame:
    """Return the live ratings: the loop's, tied to the team forecasts (team_linked_ratings.py)."""
    def read(name):
        path = paths.current_file(name, root=data)
        if not path.exists():
            raise SystemExit(f"missing {name}; run fpl_model.fetch.build_fotmob_player_stats (GOAL_MODEL_TEAM_LINK=0 uses the loop alone)")
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    history = read("team_ratings_history.csv")
    matches = build_match_rows(ctx.prematch, read("player_match_stats.csv"), read("player_match_positions.csv"), history,
                               read("fotmob_player_stats.csv"), _MATCH_GROUP)
    latest = matches[matches.Season.eq(matches.Season.max())]
    covered = latest.groupby(["Team", "Opponent", "Venue"]).Crosses.count().gt(0).mean()
    print(f"[§328] team-linked ratings from {len(matches)} player-matches; FotMob passing stats for {covered:.0%} of this season's team-matches")
    return team_linked_ratings(rows, matches, inp.team_ratings_now, history, {"n": OPP_BETA_NPG, "x": OPP_BETA_AST},
                               lambda p: _find_listed_group(ctx.listed_groups, p, current_season()))


def write_ratings(out_df: pd.DataFrame, data: Path = _DATA, name: str = 'player_goal_assist_ratings.csv') -> None:
    """Write the table to production, or beside the pre-match log when GOAL_MODEL_PREMATCH_LOG is set."""
    if PREMATCH_LOG:
        out_df.to_csv(PREMATCH_LOG + ".ratings.csv", index=False, encoding='utf-8-sig')
        print(f"\nGOAL_MODEL_PREMATCH_LOG set: ratings written to {PREMATCH_LOG}.ratings.csv, "
              f"not {name}")
    else:
        out_df.to_csv(paths.current_file(name, root=data), index=False, encoding='utf-8-sig')
        print(f"\nWrote {len(out_df)} players to {name}")


def main() -> None:
    inp = load_inputs()
    playerstats = prepare_player_stats(inp.player_stats, inp.matchlogs)
    concede_lookup = build_concede_lookup(inp.matchlogs)
    priors = build_initial_ratings(inp.transfers, inp.positions, inp.leagues)
    ctx = LoopContext(priors=priors, position_rates=inp.position_rates.set_index('Pos'),
                      entrants=index_entrants(inp.transfers), listed_groups=build_listed_group_lookup(inp.transfers),
                      record=TEAM_LINK)
    final_ratings, _, _ = smooth_ratings(playerstats, concede_lookup, ctx)
    rows = build_rating_rows(final_ratings, inp, playerstats, priors)
    loop_table = build_output_table(rows)
    if PREMATCH_LOG:                    # research and the accuracy report score the loop's log
        write_ratings(loop_table)
        return
    live = build_output_table(link_to_team(rows, inp, ctx)) if TEAM_LINK else loop_table
    write_ratings(loop_table, name='player_goal_assist_ratings_loop.csv')   # the previous model, kept for comparison
    write_ratings(live)


if __name__ == "__main__":
    main()
