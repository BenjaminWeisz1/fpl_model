"""Test the shape of team penalty attempts on the Premier League and four other leagues, out of time.

Against attempts in proportion to the goal forecast (P), tests, level-matched within each league-season, whether
attempts should grow less than in proportion to forecast goals (E), carry a home effect beyond the goal forecast (H),
both (EH), and whether a team's box touches per npxG add anything (T). Protocol, predictions and decision rule:
data/validation/penalty_shape_five_leagues_20261220/protocol.json (frozen 2026-12-20); writes results.json,
calibration.csv and params_by_season.csv there. None passed (§314).

    python -u -X utf8 -m research.minutes_penalties_cs.penalty_shape_five_leagues
"""
import hashlib
import json

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_history import ROOT, read_saved
from fpl_model.match_order import chrono_order
from fpl_model.team_ratings.update_team_ratings import alpha, beta, money_weight
from research.fotmob_history.build_match_table import flat_stats
from research.minutes_penalties_cs.penalty_rate_oot import load_rows
from research.team_ratings.ratings_fast import fast_run
from research.team_ratings.validate_kalman_other_leagues import signal_prior_map

OUT = paths.VALIDATION / "penalty_shape_five_leagues_20261220"
PROTOCOL_SHA256 = "75e39433f7ac68114fd3b7d7d25114d4aebcf013f46e1e6a91a7a67f39d32bc8"
TABLE = paths.VALIDATION / "fotmob_history_20261216" / "player_matches.csv"
OTHER = ["bundesliga", "laliga", "serie_a", "ligue_1"]
LEAGUES = OTHER + ["premier_league"]
EXCLUDED = 2020
TEAM_WINDOW, LEAGUE_WINDOW, MIN_PREVIOUS = 38, 380, 10
BOOTSTRAPS, SEED = 2000, 42
ARM_COVARIATES = {"P": [], "E": ["log_pred"], "H": ["home"], "EH": ["log_pred", "home"],
                  "T": ["log_pred", "home", "log_touch"]}


def touches_by_team_match():
    """Sum of players' touches_opp_box per (match_id, team_id) from the frozen history pages."""
    cache = OUT / "touches_other_leagues.csv"
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for league in OTHER:
        for sdir in sorted((ROOT / league).iterdir()):
            if not sdir.is_dir():
                continue
            for f in sorted(sdir.glob("[0-9]*.json.gz")):
                props = read_saved(f)
                stats = (props.get("content") or {}).get("playerStats") or {}
                totals = {}
                for p in stats.values():
                    st = flat_stats(p)
                    if st.get("minutes_played"):
                        totals[p["teamId"]] = totals.get(p["teamId"], 0) + (st.get("touches_opp_box") or 0)
                rows += [{"match_id": int(f.name.split(".")[0]), "team_id": t, "touches": v} for t, v in totals.items()]
    out = pd.DataFrame(rows)
    out.to_csv(cache, index=False)
    return out


def other_league_rows():
    """Team-match rows for the four leagues with walk-forward forecasts from the production rating loop."""
    p = pd.read_csv(TABLE, low_memory=False)
    p = p[p.league.isin(OTHER)]
    p["npg"] = p.goals - p.pk_goals
    team = p.groupby(["league", "season", "match_id", "date", "team_id", "venue"], as_index=False)[
        ["pk_att", "npxG", "npg"]].sum()
    team = team.merge(touches_by_team_match(), on=["match_id", "team_id"], how="left", validate="one_to_one")
    out = []
    for league, t in team.groupby("league"):
        h, a = t[t.venue == "Home"], t[t.venue == "Away"]
        m = h.merge(a, on=["league", "season", "match_id", "date"], suffixes=("_h", "_a"), validate="one_to_one")
        assert len(m) * 2 == len(t), f"{league}: unpaired team rows"
        m = m.sort_values(["date", "match_id"], kind="stable").reset_index(drop=True)
        df = pd.DataFrame({"Season": m.season, "Home": m.team_id_h.astype(str), "Away": m.team_id_a.astype(str),
                           "Home_NPG": m.npg_h, "Away_NPG": m.npg_a, "Home_NPxG_Adj": m.npxG_h, "Away_NPxG_Adj": m.npxG_a})
        scored = df[df.Season != EXCLUDED]
        ave = float(pd.concat([scored.Home_NPG, scored.Away_NPG]).mean())
        ha = float(scored.Home_NPG.mean()) / ave
        prior, _ = signal_prior_map(df)
        ph, pa, _ = fast_run(df, ave, {"alpha": alpha, "beta": beta, "home_advantage": ha, "money_weight": money_weight},
                             prior)
        for side, pred, sfx, other in (("Home", ph, "_h", "_a"), ("Away", pa, "_a", "_h")):
            out.append(pd.DataFrame({"league": league, "Season": m.season, "order": m.index, "Team": df[side],
                                     "home": float(side == "Home"), "Pred": pred, "y": m["pk_att" + sfx],
                                     "npg": m["npg" + sfx], "npxG": m["npxG" + sfx], "touches": m["touches" + sfx]}))
    return pd.concat(out, ignore_index=True)


def premier_league_rows():
    """Return Premier League team-match rows with the production team model's pre-match forecasts."""
    rows = load_rows()
    hist = pd.read_csv(paths.current_file("team_ratings_history.csv"), encoding="utf-8-sig",
                       usecols=["Season", "MatchID", "Home", "Away"])
    hist["order"] = chrono_order(hist.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home"),
                                 paths.CURRENT).to_numpy()
    key = pd.concat([hist.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home"),
                     hist.rename(columns={"Away": "Team", "Home": "Opponent"}).assign(Venue="Away")])
    rows = rows.merge(key[["Season", "Team", "Opponent", "Venue", "order"]], on=["Season", "Team", "Opponent", "Venue"],
                      validate="one_to_one")
    stats = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False,
                        usecols=["Season", "Team", "Opponent", "Venue", "npxG", "Touches_ITB"])
    t = stats[stats.Season <= 2024].groupby(["Season", "Team", "Opponent", "Venue"], as_index=False)[
        ["npxG", "Touches_ITB"]].sum()
    rows = rows.merge(t, on=["Season", "Team", "Opponent", "Venue"], how="left", validate="one_to_one")
    return pd.DataFrame({"league": "premier_league", "Season": rows.Season, "order": rows.order, "Team": rows.Team,
                         "home": (rows.Venue == "Home").astype(float), "Pred": rows.Pred, "y": rows.y,
                         "npg": rows.NPG, "npxG": rows.npxG, "touches": rows.Touches_ITB})


def relative_touches(rows):
    """Team's touches per npxG over its previous 38 league matches / the league's over its previous 380 (protocol)."""
    rel = pd.Series(1.0, index=rows.index)
    for _, lg in rows.groupby("league"):
        lg = lg.sort_values(["order", "home"], ascending=[True, False])
        has = lg.touches.notna()
        match_t = lg.groupby("order").agg(t=("touches", "sum"), x=("npxG", "sum"), ok=("touches", lambda v: v.notna().all()))
        match_t = match_t[match_t.ok]
        league_ratio = (match_t.t.rolling(LEAGUE_WINDOW, min_periods=LEAGUE_WINDOW // 2).sum()
                        / match_t.x.rolling(LEAGUE_WINDOW, min_periods=LEAGUE_WINDOW // 2).sum()).shift(1)
        for _, tm in lg[has].groupby("Team"):
            t_sum = tm.touches.rolling(TEAM_WINDOW, min_periods=MIN_PREVIOUS).sum().shift(1)
            x_sum = tm.npxG.rolling(TEAM_WINDOW, min_periods=MIN_PREVIOUS).sum().shift(1)
            r = (t_sum / x_sum) / tm.order.map(league_ratio)
            rel.loc[tm.index] = r.where(np.isfinite(r) & (r > 0)).fillna(1.0).to_numpy()
    return rel


def fit(train, covariates):
    """Poisson ML with one intercept per league-season; returns the slopes (alternating intercepts and Newton)."""
    if not covariates:
        return np.array([])
    x = train[covariates].to_numpy()
    y, off = train.y.to_numpy(), np.log(train.Pred.to_numpy())
    # Arms with log_pred fit the forecast's power instead of fixing it at 1.
    off = off * 0 if "log_pred" in covariates else off
    groups = train.groupby(["league", "Season"]).ngroup().to_numpy()
    b = np.zeros(x.shape[1])
    if "log_pred" in covariates:
        b[covariates.index("log_pred")] = 1.0
    for _ in range(100):
        eta = off + x @ b
        alpha_g = np.log(np.bincount(groups, y) / np.bincount(groups, np.exp(eta)))
        mu = np.exp(eta + alpha_g[groups])
        step = np.linalg.solve(x.T @ (x * mu[:, None]), x.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def predict(test, covariates, b):
    """Return the arm's expected attempts for the test rows, level-matched within each league-season."""
    eta = np.log(test.Pred.to_numpy()) if "log_pred" not in covariates else np.zeros(len(test))
    if covariates:
        eta = eta + test[covariates].to_numpy() @ b
    lam = pd.Series(np.exp(eta), index=test.index)
    scale = test.groupby(["league", "Season"]).y.transform("sum") / lam.groupby([test.league, test.Season]).transform("sum")
    return lam * scale  # Level-matched within each league-season, as the protocol says.


def loglik(y, lam):
    """Return each row's Poisson log-likelihood without the log(y!) term, which cancels between arms."""
    return y * np.log(lam) - lam


def boot(rows, arm, base, rng):
    """Return the mean log-likelihood gain of arm over base, with a bootstrap interval over team-seasons."""
    d = rows.assign(d=loglik(rows.y, rows[arm]) - loglik(rows.y, rows[base]))
    cl = d.groupby(["league", "Season", "Team"]).agg(d=("d", "sum"), n=("d", "size"))
    idx = rng.integers(0, len(cl), size=(BOOTSTRAPS, len(cl)))
    gains = cl.d.to_numpy()[idx].sum(1) / cl.n.to_numpy()[idx].sum(1)
    loss = -loglik(rows.y, rows[base]).mean()
    return {"gain_pct": 100 * d.d.mean() / loss, "ci_pct": [100 * np.percentile(gains, 2.5) / loss,
                                                           100 * np.percentile(gains, 97.5) / loss],
            "detectable_pct": 100 * 2.8 * gains.std() / loss, "rows": len(rows), "attempts": int(rows.y.sum())}


def judge(rows, arm, base, rng):
    """Return the pooled and per-league gains of arm over base and whether the protocol's rule passes it."""
    pooled = boot(rows, arm, base, rng)
    per = {lg: boot(g, arm, base, rng) for lg, g in rows.groupby("league")}
    pl = per["premier_league"]
    passes = (pooled["ci_pct"][0] > 0 and sum(v["gain_pct"] > 0 for v in per.values()) >= 4
              and pl["ci_pct"][0] <= pooled["gain_pct"] <= pl["ci_pct"][1])
    return {"pooled": pooled, "per_league": per, "passes": bool(passes)}


def obs_exp(g, col):
    """Return a group's rows, observed and expected attempts, and their ratio."""
    return pd.Series({"rows": len(g), "observed": g.y.sum(), "expected": g[col].sum(), "obs_over_exp": g.y.sum() / g[col].sum()})


def main():
    """Check the frozen protocol, score every arm out of time and write the results."""
    assert hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest() == PROTOCOL_SHA256, "protocol changed"
    rows = pd.concat([other_league_rows(), premier_league_rows()], ignore_index=True)
    assert rows.Pred.gt(0).all() and rows.y.notna().all()
    rows["log_pred"] = np.log(rows.Pred)
    rows["rel_touch"] = relative_touches(rows)
    rows["log_touch"] = np.log(rows.rel_touch)
    rows = rows[rows.Season != EXCLUDED].reset_index(drop=True)
    params, parts = [], []
    for s in sorted(s for s in rows.Season.unique() if s >= 2021):
        train, test = rows[rows.Season < s], rows[rows.Season == s].copy()
        rec = {"season": s, "train_rows": len(train)}
        for arm, cov in ARM_COVARIATES.items():
            b = fit(train, cov)
            rec.update({f"{arm}_{c}": float(v) for c, v in zip(cov, b)})
            test[arm] = predict(test, cov, b)
        params.append(rec)
        parts.append(test)
    scored = pd.concat(parts)
    rng = np.random.default_rng(SEED)
    res = {"rows": len(scored), "attempts": int(scored.y.sum()),
           "rows_by_league": scored.groupby("league").agg(rows=("y", "size"), attempts=("y", "sum")).to_dict("index"),
           "touch_coverage": float((scored.rel_touch != 1).mean()), "params": params,
           "deviation": "PL box touches per npxG use player_match_stats npxG summed per team-match (match_results has no "
                        "plain Home_NPxG for 2017-24); decided before scoring."}
    res["E_v_P"], res["H_v_P"], res["EH_v_P"] = (judge(scored, a, "P", rng) for a in ("E", "H", "EH"))
    singles = [a for a in ("E", "H") if res[f"{a}_v_P"]["passes"]]
    best = max(singles, key=lambda a: res[f"{a}_v_P"]["pooled"]["gain_pct"]) if singles else None
    res["EH_v_best_single"] = judge(scored, "EH", best, rng) if best else None
    base = "EH" if (best and res["EH_v_best_single"]["passes"]) else (best or "P")
    res["adopted_base"] = base
    if base == "EH":
        res["T_v_base"] = judge(scored, "T", "EH", rng)
    else:  # The touches arm is refitted on the adopted base's covariates.
        cov = ARM_COVARIATES[base] + ["log_touch"]
        parts = []
        for s in sorted(scored.Season.unique()):
            train, test = rows[rows.Season < s], scored[scored.Season == s].copy()
            test["T_base"] = predict(test, cov, fit(train, cov))
            parts.append(test)
        scored = pd.concat(parts)
        res["T_v_base"] = judge(scored, "T_base", base, rng)
    full = {arm: fit(rows, cov).tolist() for arm, cov in ARM_COVARIATES.items()}
    res["refit_all_seasons"] = full
    scored["fifth"] = scored.groupby(["league", "Season"]).Pred.transform(lambda v: pd.qcut(v, 5, labels=False) + 1)
    cal = []
    for split in ("fifth", "home"):
        for arm in ("P", "E", "H", "EH"):
            t = scored.groupby(split).apply(obs_exp, arm, include_groups=False).reset_index().rename(columns={split: "group"})
            cal.append(t.assign(split=split, arm=arm))
    cal = pd.concat(cal)
    goal_home = scored.assign(pn=scored.Pred).groupby(["league", "home"]).apply(
        lambda g: g.npg.sum() / g.pn.sum(), include_groups=False).unstack()
    res["goal_forecast_obs_over_exp_by_venue"] = goal_home.rename(columns={0.0: "away", 1.0: "home"}).to_dict("index")
    cal.to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(params).to_csv(OUT / "params_by_season.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")

    print(json.dumps(res["rows_by_league"]), "touch coverage", round(res["touch_coverage"], 3))
    print(pd.DataFrame(params).round(3).to_string(index=False))
    for key in ("E_v_P", "H_v_P", "EH_v_P", "EH_v_best_single", "T_v_base"):
        r = res[key]
        if r is None:
            print(f"\n{key}: not run")
            continue
        p = r["pooled"]
        print(f"\n{key}: pooled {p['gain_pct']:+.3f}% [{p['ci_pct'][0]:+.3f}, {p['ci_pct'][1]:+.3f}] det {p['detectable_pct']:.3f}% "
              f"-> passes {r['passes']}")
        for lg, v in r["per_league"].items():
            print(f"   {lg:15s} {v['gain_pct']:+.3f}% [{v['ci_pct'][0]:+.3f}, {v['ci_pct'][1]:+.3f}]  ({v['attempts']} attempts)")
    print("\nadopted base:", base, "| refit on all seasons:", {k: [round(x, 3) for x in v] for k, v in full.items()})
    print("\n" + cal.pivot_table(index=["split", "group"], columns="arm", values="obs_over_exp").round(3).to_string())
    print("\ngoal forecast obs/exp by venue:\n" + goal_home.round(3).to_string())


if __name__ == "__main__":
    main()
