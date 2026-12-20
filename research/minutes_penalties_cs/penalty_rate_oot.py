"""Test four ways to set team penalty attempts per forecast goal against the all-season ratio, out of time.

The production ratio then was attempts per player-row non-penalty goal, applied to the team model's pre-match goal
forecast. Scored on every league team-match 2020-2026, each season's parameters from earlier seasons only. Protocol,
predictions and decision rule: data/validation/penalty_rate_oot_20261220/protocol.json (frozen 2026-12-20); writes
results.json, calibration.csv and params_by_season.csv there. None passed (§311). Its loading and scoring functions
are reused by penalty_rate_trend and penalty_shape_five_leagues.

    python -u -X utf8 -m research.minutes_penalties_cs.penalty_rate_oot
"""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats

from fpl_model import paths

OUT = paths.ROOT / "data" / "validation" / "penalty_rate_oot_20261220"
PROTOCOL_SHA256 = "72c564ac7eac2b0c23c74f3687d3b9976a4cea70a140fe6a8393aeaf28826a12"
TEST_SEASONS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
RECENT = [2024, 2025, 2026]
ARMS = ["A0_incumbent", "A1_forecast_ratio", "A2_recent_ratio", "B_elasticity", "C_team_multiplier"]
BOOTSTRAPS = 2000
SEED = 42
# Penalty conversion, used only in the clean-sheet consequence report; league_rates.penalty_rates() gives 0.810.
CONVERSION = 0.81


def load_rows():
    """One row per team-match: attempts, player-row NPG, pre-match forecast and attack rating."""
    stats_ = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False,
                         usecols=["Season", "Team", "Opponent", "Venue", "PKatt", "NPG"])
    team = stats_.groupby(["Season", "Team", "Opponent", "Venue"], as_index=False)[["PKatt", "NPG"]].sum()
    hist = pd.read_csv(paths.current_file("team_ratings_history.csv"), encoding="utf-8-sig")
    long = pd.concat([
        hist.assign(Team=hist.Home, Opponent=hist.Away, Venue="Home", Pred=hist.Home_Prediction,
                    Opp_Pred=hist.Away_Prediction, Attack=hist.Home_Attack_Rating),
        hist.assign(Team=hist.Away, Opponent=hist.Home, Venue="Away", Pred=hist.Away_Prediction,
                    Opp_Pred=hist.Home_Prediction, Attack=hist.Away_Attack_Rating),
    ])[["Season", "Team", "Opponent", "Venue", "Pred", "Opp_Pred", "Attack"]]
    rows = long.merge(team, on=["Season", "Team", "Opponent", "Venue"], how="left", validate="one_to_one")
    assert rows.PKatt.notna().all() and rows.Pred.notna().all(), "unmatched team-matches"
    assert (rows.groupby("Season").size().drop(rows.Season.max()) == 760).all()
    return rows.rename(columns={"PKatt": "y"}).reset_index(drop=True)


def fit_elasticity(train):
    """Poisson GLM log lambda = a + beta log Pred, by Newton's method."""
    x = np.column_stack([np.ones(len(train)), np.log(train.Pred.to_numpy())])
    y = train.y.to_numpy()
    theta = np.array([np.log(y.sum() / train.Pred.sum()), 1.0])
    for _ in range(50):
        mu = np.exp(x @ theta)
        step = np.linalg.solve(x.T @ (x * mu[:, None]), x.T @ (y - mu))
        theta += step
        if np.abs(step).max() < 1e-10:
            break
    return theta


def team_multipliers(train, season, r1):
    """Gamma-Poisson shrunk multipliers from each team's last three prior seasons (method-of-moments k)."""
    ts = train.assign(E=train.Pred * r1).groupby(["Season", "Team"]).agg(O=("y", "sum"), E=("E", "sum")).reset_index()
    inv_k = (((ts.O - ts.E) ** 2 - ts.E).sum()) / (ts.E ** 2).sum()
    if inv_k <= 0:
        return {}, np.inf
    k = 1 / inv_k
    mult = {}
    for team, g in ts.groupby("Team"):
        last3 = g.sort_values("Season").tail(3)
        mult[team] = (last3.O.sum() + k) / (last3.E.sum() + k)
    return mult, k


def predict_season(rows, season):
    """Return the season's rows with every arm's expected attempts, fitted on earlier seasons, and the fitted parameters."""
    train, test = rows[rows.Season < season], rows[rows.Season == season].copy()
    r0 = train.y.sum() / train.NPG.sum()
    r1 = train.y.sum() / train.Pred.sum()
    recent = train[train.Season >= season - 2]
    r2 = recent.y.sum() / recent.Pred.sum()
    a, beta = fit_elasticity(train)
    mult, k = team_multipliers(train, season, r1)
    test["A0_incumbent"] = r0 * test.Pred
    test["A1_forecast_ratio"] = r1 * test.Pred
    test["A2_recent_ratio"] = r2 * test.Pred
    test["B_elasticity"] = np.exp(a + beta * np.log(test.Pred))
    test["C_team_multiplier"] = r1 * test.Pred * test.Team.map(mult).fillna(1.0)
    m = pd.Series(mult)
    params = {"season": season, "r0": r0, "r1": r1, "r2": r2, "a": a, "beta": beta, "k": k,
              "team_mult_min": float(m.min()) if len(m) else 1.0, "team_mult_max": float(m.max()) if len(m) else 1.0}
    return test, params


def loglik(y, lam):
    """Return each row's Poisson log-likelihood without the log(y!) term, which cancels between arms."""
    return y * np.log(lam) - lam


def bootstrap(pred, arm, rng):
    """Paired cluster bootstrap over team-seasons of the mean log-likelihood gain of `arm` over A0."""
    d = pred.assign(d=loglik(pred.y, pred[arm]) - loglik(pred.y, pred.A0_incumbent),
                    dsq=(pred.y - pred.A0_incumbent) ** 2 - (pred.y - pred[arm]) ** 2)
    cl = d.groupby(["Season", "Team"]).agg(d=("d", "sum"), dsq=("dsq", "sum"), n=("d", "size"))
    idx = rng.integers(0, len(cl), size=(BOOTSTRAPS, len(cl)))
    dd, nn = cl.d.to_numpy()[idx].sum(1), cl.n.to_numpy()[idx].sum(1)
    gains = dd / nn
    base = -loglik(pred.y, pred.A0_incumbent).mean()  # The incumbent's mean loss, to state gains in per cent.
    point = d.d.mean()
    return {"gain_per_row": point, "ci": [float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))],
            "gain_pct_of_A0_loss": 100 * point / base, "ci_pct": [100 * np.percentile(gains, 2.5) / base,
                                                                   100 * np.percentile(gains, 97.5) / base],
            "detectable_pct": 100 * 2.8 * gains.std() / base,
            "mse_gain_pct": 100 * d.dsq.mean() / ((pred.y - pred.A0_incumbent) ** 2).mean()}


def obs_exp(g, arm):
    """Return observed attempts over the arm's expected attempts for a group, with a Poisson interval."""
    o, e = g.y.sum(), g[arm].sum()
    lo = stats.chi2.ppf(0.025, 2 * o) / 2 if o else 0.0
    hi = stats.chi2.ppf(0.975, 2 * (o + 1)) / 2
    return pd.Series({"rows": len(g), "observed": o, "expected": e, "obs_over_exp": o / e, "lo": lo / e, "hi": hi / e})


def calibration(pred):
    """Return observed over expected attempts by season, by fifth of the goal forecast and by attack group, for every arm."""
    pred = pred.copy()
    pred["pred_fifth"] = pd.qcut(pred.Pred, 5, labels=[1, 2, 3, 4, 5])
    rank = pred.groupby(["Season", "Team"]).Attack.mean().groupby(level=0).rank(ascending=False)
    pred["attack_rank"] = pred.set_index(["Season", "Team"]).index.map(rank)
    pred["attack_group"] = pd.cut(pred.attack_rank, [0, 6, 14, 99], labels=["top 6", "middle 8", "bottom 6"])
    out = []
    for by in ("Season", "pred_fifth", "attack_group"):
        for arm in ARMS:
            t = pred.groupby(by, observed=True).apply(obs_exp, arm, include_groups=False).reset_index()
            out.append(t.rename(columns={by: "group"}).assign(split=by, arm=arm))
    return pd.concat(out)


def main():
    """Check the frozen protocol, score every arm and write the results."""
    assert hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest() == PROTOCOL_SHA256, "protocol changed"
    rows = load_rows()
    preds, params = zip(*(predict_season(rows, s) for s in TEST_SEASONS))
    pred = pd.concat(preds)
    params = pd.DataFrame(params)
    rng = np.random.default_rng(SEED)
    results = {"rows": len(pred), "attempts": int(pred.y.sum()), "params": params.to_dict("records"),
               "pooled": {}, "recent": {}}
    for arm in ARMS[1:]:
        results["pooled"][arm] = bootstrap(pred, arm, rng)
        results["recent"][arm] = bootstrap(pred[pred.Season.isin(RECENT)], arm, rng)
    passing = [a for a in ARMS[1:] if results["pooled"][a]["ci"][0] > 0 and results["recent"][a]["gain_per_row"] >= 0]
    results["passing"] = passing
    pairwise = {}
    simple_order = ARMS[1:]
    for i, a in enumerate(simple_order):
        for b in simple_order[i + 1:]:
            if a in passing and b in passing:
                p = pred.assign(A0_incumbent=pred[a])
                pairwise[f"{b}_vs_{a}"] = bootstrap(p, b, rng)
    results["pairwise_between_passing"] = pairwise
    chosen = None
    for a in simple_order:
        if a in passing:
            chosen = a
            for b in simple_order[simple_order.index(a) + 1:]:
                key = f"{b}_vs_{chosen}"
                if b in passing and key in pairwise and pairwise[key]["ci"][0] > 0:
                    chosen = b
            break
    results["decision"] = chosen or "keep A0_incumbent (no arm passes)"
    p26 = pred[pred.Season == 2026]
    opp = p26[["Season", "Team", "Opponent", "Venue"] + ARMS].rename(columns={"Team": "Opponent", "Opponent": "Team"})
    opp["Venue"] = opp.Venue.map({"Home": "Away", "Away": "Home"})
    both = p26[["Season", "Team", "Opponent", "Venue", "Opp_Pred"]].merge(opp, on=["Season", "Team", "Opponent", "Venue"],
                                                                         validate="one_to_one")
    cs = {arm: float(np.exp(-(both.Opp_Pred + both[arm] * CONVERSION)).mean()) for arm in ARMS}
    results["mean_cs_prob_2026_by_arm"] = cs
    cal = calibration(pred)
    OUT.mkdir(parents=True, exist_ok=True)
    cal.to_csv(OUT / "calibration.csv", index=False, encoding="utf-8")
    params.to_csv(OUT / "params_by_season.csv", index=False, encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(params.round(4).to_string(index=False))
    for scope in ("pooled", "recent"):
        print(f"\n{scope}: log-score gain v A0 (% of A0 loss) [95% CI], detectable, MSE gain %")
        for arm, r in results[scope].items():
            print(f"  {arm:18s} {r['gain_pct_of_A0_loss']:+.3f}% [{r['ci_pct'][0]:+.3f}, {r['ci_pct'][1]:+.3f}]  "
                  f"det {r['detectable_pct']:.3f}%  mse {r['mse_gain_pct']:+.3f}%")
    print("\npairwise:", {k: (round(v["gain_pct_of_A0_loss"], 3), [round(c, 3) for c in v["ci_pct"]]) for k, v in pairwise.items()})
    print("passing:", passing, "| decision:", results["decision"])
    print("mean CS prob 2026 by arm:", {k: round(v, 4) for k, v in cs.items()})
    show = cal[cal.arm.isin(["A0_incumbent", "A1_forecast_ratio", "B_elasticity"])]
    print("\n" + show.pivot_table(index=["split", "group"], columns="arm", values="obs_over_exp", observed=True).round(3).to_string())
    print("\nA0 intervals:\n" + cal[cal.arm == "A0_incumbent"][["split", "group", "rows", "observed", "expected", "obs_over_exp", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
