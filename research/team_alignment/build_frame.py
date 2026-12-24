"""One row per player-match for five leagues: the player forecast, the team forecast and what happened.

Premier League rows come from a GOAL_MODEL_PREMATCH_LOG run of the production loop and team_ratings_history.csv. The
other leagues replay the simplified loop with production's update (filter for npxG, rule for xA) on FotMob rows, and
the team-ratings loop with data-built entry priors. Everything on a row except its outcomes is known before the match,
bar the minutes. Writes <overnight folder>/frame.parquet.

    python -u -X utf8 -m research.team_alignment.build_frame
"""
import inspect
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE, alpha, beta, money_weight
from research.fotmob_history import simple_loop as sl
from research.fotmob_history import single_rate_filter as srf
from research.fotmob_history.adapter import label_positions, loop_rows
from research.fotmob_history.build_match_table import OUT as TABLE_DIR
from research.team_ratings import ratings_fast
from research.team_ratings.ratings_fast import fast_run
from research.team_ratings.validate_kalman_other_leagues import signal_prior_map

OUT = paths.VALIDATION / "overnight_20261223"
KEY = ["Season", "Team", "Opponent", "Venue"]
# Spezia v Verona, a relegation play-off (2023-06-11); Montpellier v Clermont, abandoned and replayed (2023-10-08).
NOT_LEAGUE_MATCHES = [4185671, 4219326]
STATS = ["touches_box", "touches", "final_third_passes", "xgot", "dribbles", "big_missed", "big_created",
         "line_breaking", "crosses", "corners", "headed_clear"]


def recording_run():
    """Return the verified team loop (ratings_fast.fast_run) with each match's pre-match ratings recorded as well."""
    src = inspect.getsource(ratings_fast.fast_run)
    for old, new in (("        ph[i] = xh\n", "        ph[i] = xh\n        _rec.append((h_atk, h_def, a_atk, a_def))\n"),
                     ("    eps = _EPS\n", "    eps = _EPS\n    _rec = []\n"),
                     ("    return ph, pa, snaps\n", "    return ph, pa, snaps, _rec\n")):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    space = dict(vars(ratings_fast))
    exec(src, space)  # noqa: S102 -- our own source, one line added
    return space["fast_run"]


def team_forecasts(rows):
    """Return the pre-match attack, defence and forecast per team-match, checked against the team model's own loop."""
    tm = rows.groupby(KEY + ["Date", "match_id"], as_index=False).agg(npxG=("npxG", "sum"), npg=("npg", "sum"))
    m = tm[tm.Venue == "Home"].merge(tm[tm.Venue == "Away"], on=["Season", "match_id", "Date"], suffixes=("_h", "_a"),
                                     validate="one_to_one").sort_values(["Date", "match_id"], kind="stable")
    df = pd.DataFrame({"Season": m.Season, "Home": m.Team_h, "Away": m.Team_a, "Home_NPG": m.npg_h, "Away_NPG": m.npg_a,
                       "Home_NPxG_Adj": m.npxG_h, "Away_NPxG_Adj": m.npxG_a}).reset_index(drop=True)
    first = df[df.Season == df.Season.min()]      # level constants from the burn-in season only
    ave = float(pd.concat([first.Home_NPG, first.Away_NPG]).mean())
    prior, _ = signal_prior_map(df)
    ph, pa, _, rec = recording_run()(df, ave, {"alpha": alpha, "beta": beta, "home_advantage": HOME_ADVANTAGE,
                                               "money_weight": money_weight}, prior)
    check_h, check_a, _ = fast_run(df, ave, {"alpha": alpha, "beta": beta, "home_advantage": HOME_ADVANTAGE,
                                             "money_weight": money_weight}, prior)
    assert (ph == check_h).all() and (pa == check_a).all()
    out = []
    for i, r in enumerate(df.itertuples(index=False)):
        ha, hd, aa, ad = rec[i]
        assert abs(ha * ad / ave * HOME_ADVANTAGE - ph[i]) < 1e-9
        out += [(r.Season, r.Home, r.Away, "Home", ha, ad, ph[i]), (r.Season, r.Away, r.Home, "Away", aa, hd, pa[i])]
    return pd.DataFrame(out, columns=KEY + ["attack", "opp_def", "T"])


def other_league(league):
    """Return one FotMob league's rows."""
    pm = pd.read_csv(TABLE_DIR / "player_matches.csv", encoding="utf-8-sig", low_memory=False)
    pm = pm[(pm.league == league) & ~pm.match_id.isin(NOT_LEAGUE_MATCHES)].reset_index(drop=True)
    name = pm.drop_duplicates("team_id", keep="last").set_index("team_id").team      # one name per club
    own = pm.team.copy()
    pm["team"] = pm.team_id.map(name)
    pm["opponent"] = pm.opponent.map(dict(zip(own, pm.team, strict=True)))
    assert pm.opponent.notna().all()
    pm = label_positions(pm)
    pm["npg"] = pm.goals - pm.pk_goals
    pm = pm.sort_values(["date", "match_id", "venue"], ascending=[True, True, False], kind="stable").reset_index(drop=True)
    rows = loop_rows(pm)
    rows["npg"], rows["position"], rows["pid"] = pm.npg, pm.position, pm.player_id
    rows["assists"], rows["shots"] = pm.assists, pm.shots
    rows["name"] = pm.player
    tf = team_forecasts(rows)
    opp = {tuple(r[:4]): r[5] for r in tf.itertuples(index=False, name=None)}
    mean = tf.groupby("Season").opp_def.mean()
    opp = {k: v / mean[k[0]] for k, v in opp.items()}      # production's opponent factor: the team model's defence
    priors = sl.group_priors(rows)
    lam = srf.pl_lambdas()
    use = rows[~rows.keeper].reset_index(drop=True)
    n = srf.run_filter_loop(use, lam["npxG"], lam["xA"], lam_n_cb=srf.lambda_for_gain(srf.CB_GAIN), opp=opp, priors=priors)
    x = sl.run_loop(use, 0.035, 0.025, opp=opp, priors=priors)
    assert (n["_order"].to_numpy() == x["_order"].to_numpy()).all()
    n["pred_ast_90"], n["Assist_Rating_Pre"] = x.pred_ast_90.to_numpy(), x.Assist_Rating_Pre.to_numpy()
    st = pd.read_parquet(OUT / "page_stats.parquet").rename(columns={"player_id": "pid"})
    n = n.merge(st.drop(columns=["league", "season"]), on=["match_id", "pid"], how="left", validate="one_to_one")
    n = n.merge(tf, on=KEY, how="left", validate="many_to_one")
    n["Opp_Factor"] = [opp[k] for k in zip(*(n[c] for c in KEY), strict=True)]
    n["league"], n["order"], n["group"] = league, n["_order"], n.Group_Used
    return n


def premier_league():
    """Return the production loop's Premier League rows, with the team model's forecasts."""
    log = pd.read_csv(OUT / "pl_prematch.csv", encoding="utf-8-sig", low_memory=False)
    k = KEY + ["Player"]
    log["dup"] = log.groupby(k).cumcount()
    log["order"] = np.arange(len(log))
    s = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    s["dup"] = s.groupby(k).cumcount()
    p = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    p = p.drop_duplicates(k)[k + ["Position_Resolved"]]
    d = log.merge(s[k + ["dup", "Minutes", "NPG", "Assists", "Sh", "Touches_ITB", "Position"]], on=k + ["dup"], how="left",
                  validate="one_to_one").merge(p, on=k, how="left", validate="many_to_one")
    assert d.Minutes.notna().all()
    h = pd.read_csv(paths.current_file("team_ratings_history.csv"), encoding="utf-8-sig")
    home = h.rename(columns={"Home": "Team", "Away": "Opponent", "Home_Attack_Rating": "attack",
                             "Away_Defense_Rating": "opp_def", "Home_Prediction": "T"}).assign(Venue="Home")
    away = h.rename(columns={"Away": "Team", "Home": "Opponent", "Away_Attack_Rating": "attack",
                             "Home_Defense_Rating": "opp_def", "Away_Prediction": "T"}).assign(Venue="Away")
    tf = pd.concat([home, away])[KEY + ["attack", "opp_def", "T"]]
    d = d.merge(tf, on=KEY, how="left", validate="many_to_one")
    print("PL rows", len(d), "without a team forecast", int(d["T"].isna().sum()))
    keeper = d.Position.astype(str).eq("GK") | (d.groupby("Player").Assist_Rating_Pre.transform("median") < 0.012)
    d["position"] = d.Position_Resolved
    from fpl_model.player_ratings.build_player_ratings import _MATCH_GROUP
    g = d.position.map(_MATCH_GROUP)
    g = g.fillna(g.groupby(d.Player).ffill())
    modal = g.groupby(d.Player).agg(lambda v: v.value_counts().index[0] if v.notna().any() else None)
    d["group"] = g.fillna(d.Player.map(modal))
    d["league"], d["Starter"], d["name"] = "premier_league", d.Is_Starter.astype(str).eq("True"), d.Player
    d = d.rename(columns={"NPG": "npg", "Assists": "assists", "Sh": "shots", "Touches_ITB": "touches_box"})
    d["match_id"] = d.groupby(["Season", d[["Team", "Opponent"]].min(axis=1), d[["Team", "Opponent"]].max(axis=1),
                               np.where(d.Venue.eq("Home"), d.Team, d.Opponent)]).ngroup()
    n_teams = d.groupby("match_id").Team.nunique()
    assert (n_teams == 2).all(), n_teams[n_teams != 2]
    return d[~keeper & d.group.notna() & d["T"].notna()]


def main():
    """Build and save the frame."""
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(other_league, srf.LEAGUES)) + [premier_league()]
    cols = ["league", *KEY, "match_id", "order", "Player", "name", "group", "position", "Starter", "Minutes", "weight",
            "npxg90", "xag90", "pred_goals_90", "pred_ast_90", "NPG_Rating_Pre", "Assist_Rating_Pre", "Opp_Factor", "attack",
            "opp_def", "T", "npg", "assists", "shots", *STATS]
    f = pd.concat([p.reindex(columns=cols) for p in parts], ignore_index=True)
    f["y_n"], f["y_x"] = f.npxg90 * f.weight, f.xag90 * f.weight
    f["p_n"], f["p_x"] = f.pred_goals_90 * f.weight, f.pred_ast_90 * f.weight
    f["n_prior"] = f.groupby(["league", "Player"]).cumcount()
    for c in ("attack", "opp_def", "T"):      # relative to the league's mean over the previous 380 matches
        f[c + "_raw"] = f[c]
    f["match_id"] = f.match_id.astype(str)
    f["Starter"] = f.Starter.astype(bool)
    f.to_parquet(OUT / "frame.parquet")
    print(f.groupby(["league", "Season"]).agg(rows=("T", "size"), T=("T", "mean"), y=("y_n", "mean"), p=("p_n", "mean"),
                                              yx=("y_x", "mean"), px=("p_x", "mean")).round(4).to_string())
    print(f.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
