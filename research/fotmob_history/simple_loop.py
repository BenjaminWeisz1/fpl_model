"""
A simplified goal/assist rating loop that needs nothing league-specific, for replaying other leagues' FotMob matches,
and its check against known Premier League results (protocol: data/validation/fotmob_simple_loop_20261216/protocol.md).

The loop: a start at the player's position group's per-90 rate from earlier seasons (K = 16 matches), an opponent
factor from the opponent's smoothed npxG conceded, and production's venue factor, substitute uplift, learning rate and
update (fpl_model/player_ratings/rating_core.py). No transfers.csv, returner blend or entrant position update.

Rows passed to `run_loop` need: Player, Season (the loop's season), Team, Opponent, Venue, Minutes, Starter (True, False
or unknown), Group (CB/FB/CM/AW/FW or blank), npxG, xA, in chronological order; other columns pass into the log.

Run (the Premier League check; reads production's prepared rows, writes only to the validation folder):
    python -m research.fotmob_history.simple_loop
"""
import json
import sys

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings import build_player_ratings as bpr
from fpl_model.player_ratings.rating_core import learning_rate, predict_per90, update_rating, venue_coefficient
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE

OUT = paths.VALIDATION / "fotmob_simple_loop_20261216"
PRODUCTION_LOG = OUT / "production_prematch_log.csv"
K = 16.0
OPP_WEIGHT = 0.05
OPP_PULL = 1 / 3
BETA_NPXG, BETA_XA = 0.7, 0.8
NPXG_FLOORS = [0.025, 0.03, 0.035, 0.04, 0.045, 0.05]
XA_FLOORS = [0.015, 0.02, 0.025, 0.03, 0.035, 0.04]
FIRST_SCORED = 2018
GROUPS = ["CB", "FB", "CM", "AW", "FW"]
DRAWS, SEED = 2000, 20261216
KEY = ["Season", "Team", "Opponent", "Venue"]


def opponent_ratios(rows):
    """Return {(Season, Team, Opponent, Venue): the opponent's npxG conceded before the match ÷ the season's mean}.

    Each team's conceded value is kept relative to its season's mean npxG per team-match, smoothed with OPP_WEIGHT per
    match and pulled OPP_PULL of the way back to 1 at each new season.
    """
    tm = rows.groupby(KEY, sort=False).agg(npxG=("npxG", "sum"), order=("_order", "min")).reset_index()
    season_mean = tm.groupby("Season")["npxG"].mean()
    tm = tm.sort_values("order", kind="stable")
    level, last_season, out = {}, {}, {}
    for r in tm.itertuples(index=False):
        opp = r.Opponent
        d = level.get(opp, 1.0)
        if opp in last_season and last_season[opp] != r.Season:
            d += OPP_PULL * (1.0 - d)
        last_season[opp] = r.Season
        out[(r.Season, r.Team, r.Opponent, r.Venue)] = d
        level[opp] = (1 - OPP_WEIGHT) * d + OPP_WEIGHT * r.npxG / season_mean[r.Season]
    return out


def group_priors(rows):
    """Return {season: {group: (npxG per 90, xA per 90)}} from all earlier seasons (the first season uses itself)."""
    g = rows[rows.Group.isin(GROUPS)].groupby(["Season", "Group"])[["npxG", "xA", "Minutes"]].sum()
    out, seasons = {}, sorted(rows.Season.unique())
    for s in seasons:
        past = g[g.index.get_level_values("Season") < s] if s != seasons[0] else g.loc[[s]]
        tot = past.groupby("Group").sum()
        out[s] = {grp: (90 * tot.at[grp, "npxG"] / tot.at[grp, "Minutes"], 90 * tot.at[grp, "xA"] / tot.at[grp, "Minutes"])
                  for grp in tot.index}
    return out


def run_loop(rows, npxg_floor, xa_floor, npxg_floor_cb=None, opp=None, priors=None, npxg_multipliers=None):
    """Replay the rows and return the pre-match log (one row per row with minutes > 0).

    npxg_multipliers: {row `_order`: factor} applied to the player's npxG rating just before that row's prediction
    (a candidate's one-off rating change, e.g. at a role move).
    """
    npxg_multipliers = npxg_multipliers or {}
    opp = opponent_ratios(rows) if opp is None else opp
    priors = group_priors(rows) if priors is None else priors
    modal = rows[rows.Group.isin(GROUPS)].groupby("Player")["Group"].agg(lambda s: s.value_counts().index[0])
    ratings, n_seen, last_group, log = {}, {}, {}, []
    cols = list(rows.columns)
    for vals in rows.itertuples(index=False, name=None):
        r = dict(zip(cols, vals, strict=True))
        minutes = r["Minutes"]
        if not minutes or minutes <= 0:
            continue
        player = r["Player"]
        grp = r["Group"] if r["Group"] in GROUPS else last_group.get(player, modal.get(player))
        if grp is None:
            continue
        last_group[player] = grp
        if player not in ratings:
            ratings[player] = priors[r["Season"]][grp]
            n_seen[player] = 0
        rn, rx = ratings[player]
        if r["_order"] in npxg_multipliers:
            rn *= npxg_multipliers[r["_order"]]
        vc = venue_coefficient(r["Venue"], HOME_ADVANTAGE)
        ratio = opp.get((r["Season"], r["Team"], r["Opponent"], r["Venue"]), 1.0)
        pred_n = predict_per90(rn, vc, ratio, BETA_NPXG, bpr.sub_uplift("npxG", r["Starter"], minutes))
        pred_x = predict_per90(rx, vc, ratio, BETA_XA, bpr.sub_uplift("xAG", r["Starter"], minutes))
        act_n = (r["npxG"] or 0.0) * 90.0 / minutes
        act_x = (r["xA"] or 0.0) * 90.0 / minutes
        log.append({**r, "Group_Used": grp, "NPG_Rating_Pre": rn, "Assist_Rating_Pre": rx, "npxg90": act_n,
                    "pred_goals_90": pred_n, "xag90": act_x, "pred_ast_90": pred_x, "weight": minutes / 90.0,
                    "Opp_Factor": ratio})
        floor_n = npxg_floor_cb if (npxg_floor_cb is not None and grp == "CB") else npxg_floor
        rn = update_rating(rn, act_n, pred_n, learning_rate(n_seen[player], K, floor_n, minutes))
        rx = update_rating(rx, act_x, pred_x, learning_rate(n_seen[player], K, xa_floor, minutes))
        ratings[player] = (rn, rx)
        n_seen[player] += 1
    return pd.DataFrame(log)


def sq_errors(log):
    return (((log.npxg90 - log.pred_goals_90) * log.weight) ** 2, ((log.xag90 - log.pred_ast_90) * log.weight) ** 2)


def cluster_change(a, b, players, draws=DRAWS, seed=SEED):
    """Percentage change of mean b over mean a (row-aligned), with a player-cluster bootstrap interval."""
    df = pd.DataFrame({"a": a.to_numpy(), "b": b.to_numpy(), "p": players.to_numpy()}).groupby("p")[["a", "b"]].sum()
    A, B = df.a.to_numpy(), df.b.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(df), (draws, len(df)))
    boot = 100 * (B[idx].sum(1) / A[idx].sum(1) - 1)
    return round(100 * (B.sum() / A.sum() - 1), 3), [round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5])]


def premier_league_rows():
    """Production's prepared Premier League rows, in the loop's column names."""
    inp = bpr.load_inputs()
    ps = bpr.prepare_player_stats(inp.player_stats, inp.matchlogs)
    ps = ps[ps.Minutes > 0].reset_index(drop=True)
    grp = ps["_MatchPos"].map(bpr._MATCH_GROUP)
    rows = pd.DataFrame({"Player": ps.Player, "Season": ps.Season, "Team": ps.Team, "Opponent": ps.Opponent,
                         "Venue": ps.Venue, "Minutes": ps.Minutes, "Starter": ps["_IsStarter"],
                         "Group": grp.where(grp.notna(), None), "npxG": ps.npxG.fillna(0.0), "xA": ps.xAG.fillna(0.0),
                         "NativeSeason": ps["_PosSeason"], "Data_Source": ps.Data_Source})
    rows["_order"] = np.arange(len(rows))
    return rows


def check_premier_league():
    OUT.mkdir(parents=True, exist_ok=True)
    if not PRODUCTION_LOG.exists():
        sys.exit(f"missing {PRODUCTION_LOG}: write it with GOAL_MODEL_PREMATCH_LOG=<it> PYTHONHASHSEED=0 "
                 "python -m fpl_model.player_ratings.build_player_ratings")
    rows = premier_league_rows()
    opp, priors = opponent_ratios(rows), group_priors(rows)
    print(f"rows {len(rows)}; group on {rows.Group.notna().mean():.1%}; priors 2018 "
          f"{ {g: tuple(round(x, 3) for x in v) for g, v in priors[2018].items()} }")
    logs = {}
    for fn, fx in zip(NPXG_FLOORS, XA_FLOORS, strict=True):
        logs[fn] = run_loop(rows, fn, fx, opp=opp, priors=priors)
        print(f"floor npxG {fn} / xA {fx}: {len(logs[fn])} log rows")
    results = {}

    # V1: level against production on common rows.
    base = logs[0.035]
    simple = base.rename(columns={"Season": "LoopSeason"}).rename(columns={"NativeSeason": "Season"})
    simple = simple[simple.Season >= FIRST_SCORED].drop_duplicates(KEY + ["Player"], keep=False)
    prod = pd.read_csv(PRODUCTION_LOG, encoding="utf-8-sig", low_memory=False)
    prod = prod[prod.Season >= FIRST_SCORED].drop_duplicates(KEY + ["Player"], keep=False)
    j = simple.merge(prod, on=KEY + ["Player"], suffixes=("_s", "_p"))
    v1 = {"common_rows": len(j), "simple_rows": len(simple), "production_rows": len(prod)}
    for stat, act, pred in [("npxG", "npxg90", "pred_goals_90"), ("xAG", "xag90", "pred_ast_90")]:
        se_p = ((j[f"{act}_p"] - j[f"{pred}_p"]) * j.weight_p) ** 2
        se_s = ((j[f"{act}_p"] - j[f"{pred}_s"]) * j.weight_p) ** 2   # production's actual for both
        v1[stat] = dict(zip(["change_pct", "ci"], cluster_change(se_p, se_s, j.Player), strict=True))
        v1[stat]["actual_equal_share"] = float(np.isclose(j[f"{act}_p"], j[f"{act}_s"], atol=1e-9).mean())
    v1["pass"] = bool(all(v1[s]["change_pct"] < 10 for s in ("npxG", "xAG")))
    results["V1"] = v1
    print("V1", json.dumps(v1))

    # V2: floor curves, outfield rows from FIRST_SCORED.
    scored = {f: lg[lg.Season >= FIRST_SCORED].reset_index(drop=True) for f, lg in logs.items()}
    ref = scored[0.025]
    curve_n, curve_x, by_group = {}, {}, {}
    for (fn, fx), lg in zip(zip(NPXG_FLOORS, XA_FLOORS, strict=True), scored.values(), strict=True):
        assert (lg.Player.values == ref.Player.values).all()
        se_n, se_x = sq_errors(lg)
        ref_n, ref_x = sq_errors(scored[0.025])
        curve_n[fn] = round(100 * (se_n.mean() / ref_n.mean() - 1), 3)
        curve_x[fx] = round(100 * (se_x.mean() / ref_x.mean() - 1), 3)
        by_group[fn] = {g: round(100 * (se_n[lg.Group_Used == g].mean() / ref_n[lg.Group_Used == g].mean() - 1), 3)
                        for g in GROUPS}
    best_n = min(curve_n, key=curve_n.get)
    g05 = by_group[0.05]
    v2 = {"npxG_change_v_0.025_pct": curve_n, "xA_change_v_0.015_pct": curve_x, "npxG_by_group_pct": by_group,
          "best_npxG_floor": best_n, "best_xA_floor": min(curve_x, key=curve_x.get),
          "a_best_in_0.03_0.045": bool(0.03 <= best_n <= 0.045),
          "b_CB_worse_CM_AW_better_at_0.05": bool(g05["CB"] > 0 and g05["CM"] < 0 and g05["AW"] < 0)}
    se_025, _ = sq_errors(scored[0.025])
    se_035, _ = sq_errors(scored[0.035])
    v2["npxG_0.035_v_0.025"] = dict(zip(["change_pct", "ci"], cluster_change(se_025, se_035, scored[0.025].Player),
                                        strict=True))
    v2["pass"] = v2["a_best_in_0.03_0.045"] and v2["b_CB_worse_CM_AW_better_at_0.05"]
    results["V2"] = v2
    print("V2", json.dumps(v2))

    # V3: §169's role-move miss, its own functions on this loop's log.
    log_path = OUT / "simple_prematch_log.csv"
    out_log = base.rename(columns={"Season": "LoopSeason", "NativeSeason": "Season", "Starter": "Is_Starter"})
    out_log.to_csv(log_path, index=False, encoding="utf-8-sig")
    import research.player_ratings.validate_role_move_error as rm
    rm.LOG = log_path
    s = rm.starts_table()
    moves, all_moves = rm.find_moves(s)
    rows_by_win, excl = rm.tag_rows(s, all_moves, moves)
    d, _ = rm.add_expected(s, excl)
    big = rm.score(d, moves, rows_by_win["primary"], moves.big)
    v3 = {"big_gap_primary": big, "all_pairs_primary": rm.score(d, moves, rows_by_win["primary"],
                                                                pd.Series(True, index=moves.index)),
          "big_gap_falsification": rm.score(d, moves, rows_by_win["falsification"], moves.big)}
    v3["pass"] = bool(big["npxG"]["exp_D"] >= 1.15 and big["npxG"]["exp_D_ci"][0] > 1)
    results["V3"] = v3
    print("V3", json.dumps(v3["big_gap_primary"]))

    results["pass"] = bool(v1["pass"] and v2["pass"] and v3["pass"])
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("\nPASS" if results["pass"] else "\nFAIL", {k: results[k]["pass"] for k in ("V1", "V2", "V3")})


def main():
    check_premier_league()


if __name__ == "__main__":
    main()
