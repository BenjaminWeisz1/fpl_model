"""Test whether the penalty-attempts ratio should follow trends, out of time on 2020-2026.

Recency-weighted seasons (half-lives of one and three seasons) and a within-season gamma-Poisson update, against the
all-season ratio (A0) and a fixed ratio to the forecast (A1). Protocol, predictions and decision rule:
data/validation/penalty_rate_trend_20261220/protocol.json (frozen 2026-12-20); writes results.json,
calibration_by_season.csv and params_by_season.csv there. None passed (§312). Shares loading and scoring with
penalty_rate_oot.

    python -u -X utf8 -m research.minutes_penalties_cs.penalty_rate_trend
"""
import hashlib
import json

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.match_order import chrono_order
from research.minutes_penalties_cs.penalty_rate_oot import bootstrap, load_rows, obs_exp

OUT = paths.ROOT / "data" / "validation" / "penalty_rate_trend_20261220"
PROTOCOL_SHA256 = "c6be1e8966baa5b3f412170c38d29ef3fcb97a80cfeedb385617a36e90274537"
TEST_SEASONS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
RECENT = [2024, 2025, 2026]
ARMS = ["A0_incumbent", "A1_fixed", "E1_halflife1", "E3_halflife3", "W_within_season", "EW_both"]
SEED = 42


def with_match_order(rows):
    """Adds Order (chronological, one value per match) from team_ratings_history's MatchIDs and fixtures.csv rounds."""
    hist = pd.read_csv(paths.current_file("team_ratings_history.csv"), encoding="utf-8-sig",
                       usecols=["Season", "MatchID", "Home", "Away"])
    frame = hist.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home")
    hist["Order"] = chrono_order(frame, paths.CURRENT).to_numpy()
    key = pd.concat([hist.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home"),
                     hist.rename(columns={"Away": "Team", "Home": "Opponent"}).assign(Venue="Away")])
    return rows.merge(key[["Season", "Team", "Opponent", "Venue", "Order"]], on=["Season", "Team", "Opponent", "Venue"],
                      how="left", validate="one_to_one")


def season_totals(train):
    """Return each training season's attempts (O) and summed goal forecasts (F)."""
    return train.groupby("Season").agg(O=("y", "sum"), F=("Pred", "sum"))


def weighted_ratio(totals, season, halflife):
    """Return attempts per forecast goal over earlier seasons; the last one weighs 1, each older one halves every halflife seasons, and no halflife weighs all equally."""
    age = season - totals.index.to_numpy()
    w = 0.5 ** ((age - 1) / halflife) if halflife else np.ones(len(age))
    return float((w * totals.O).sum() / (w * totals.F).sum())


def within_season_n0(totals):
    """Return the within-season prior weight n0 = r_bar / tau^2, in forecast goals, and tau^2.

    tau^2 is the between-season variance of the ratio beyond Poisson noise (the protocol's n0_definition); n0 is
    infinite, so the update never moves, when seasons vary no more than Poisson noise.
    """
    r_bar = totals.O.sum() / totals.F.sum()
    rates = totals.O / totals.F
    var_w = float((totals.F * (rates - r_bar) ** 2).sum() / totals.F.sum())
    tau2 = var_w - r_bar / totals.F.mean()
    return (r_bar / tau2 if tau2 > 0 else np.inf), tau2


def updated(test, prior, n0):
    """Per-row ratio from the season's earlier matches (strictly earlier Order), shrunk to the prior with n0."""
    if not np.isfinite(n0):
        return pd.Series(prior, index=test.index)
    per_match = test.groupby("Order").agg(O=("y", "sum"), F=("Pred", "sum")).sort_index()
    before = per_match.cumsum().shift(fill_value=0)
    r = (before.O + n0 * prior) / (before.F + n0)
    return test.Order.map(r)


def predict_season(rows, season, drop_2020=False):
    """Return the season's rows with every arm's expected attempts, from earlier seasons and earlier matches only."""
    train, test = rows[rows.Season < season], rows[rows.Season == season].copy()
    if drop_2020:
        train = train[train.Season != 2020]
    totals = season_totals(train)
    r0 = train.y.sum() / train.NPG.sum()
    r1 = weighted_ratio(totals, season, None)
    e1 = weighted_ratio(totals, season, 1)
    e3 = weighted_ratio(totals, season, 3)
    n0, tau2 = within_season_n0(totals)
    test["A0_incumbent"] = r0 * test.Pred
    test["A1_fixed"] = r1 * test.Pred
    test["E1_halflife1"] = e1 * test.Pred
    test["E3_halflife3"] = e3 * test.Pred
    test["W_within_season"] = updated(test, r1, n0) * test.Pred
    test["EW_both"] = updated(test, e3, n0) * test.Pred
    end_w = updated(test, r1, n0).loc[test.Order == test.Order.max()].iloc[0]
    return test, {"season": season, "r0": r0, "r1": r1, "e1": e1, "e3": e3, "n0": n0, "tau2": tau2,
                  "season_share_of_one_season": float(totals.F.mean() / (totals.F.mean() + n0)) if np.isfinite(n0) else 0.0,
                  "W_ratio_at_last_match": float(end_w)}


def run(rows, drop_2020, rng):
    """Score every arm on every test season, with or without 2020/21 in training."""
    preds, params = zip(*(predict_season(rows, s, drop_2020) for s in TEST_SEASONS))
    pred = pd.concat(preds)
    res = {"params": list(params), "v_A0": {}, "v_A0_recent": {}, "v_A1": {}, "v_A1_recent": {}}
    vs_a1 = pred.assign(A0_incumbent=pred.A1_fixed)
    recent = pred.Season.isin(RECENT)
    for arm in ARMS[1:]:
        res["v_A0"][arm] = bootstrap(pred, arm, rng)
        res["v_A0_recent"][arm] = bootstrap(pred[recent], arm, rng)
        if arm != "A1_fixed":
            res["v_A1"][arm] = bootstrap(vs_a1, arm, rng)
            res["v_A1_recent"][arm] = bootstrap(vs_a1[recent], arm, rng)
    return pred, res


def decide(res):
    """Apply the protocol's decision rule to the scored arms."""
    cand = ["E1_halflife1", "E3_halflife3", "W_within_season", "EW_both"]
    return [a for a in cand if res["v_A0"][a]["ci"][0] > 0 and res["v_A0_recent"][a]["gain_per_row"] >= 0]


def main():
    """Check the frozen protocol, score every arm with and without 2020/21 in training and write the results."""
    assert hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest() == PROTOCOL_SHA256, "protocol changed"
    rows = with_match_order(load_rows())
    assert rows.Order.notna().all()
    rng = np.random.default_rng(SEED)
    pred, res = run(rows, False, rng)
    _, sens = run(rows, True, rng)
    res["passing"] = decide(res)
    res["sensitivity_without_2020_training"] = {k: sens[k] for k in ("params", "v_A0", "v_A0_recent", "v_A1")}
    res["sensitivity_passing"] = decide(sens)
    cal = pd.concat([pred.groupby("Season").apply(obs_exp, arm, include_groups=False).reset_index().assign(arm=arm)
                     for arm in ARMS])
    OUT.mkdir(parents=True, exist_ok=True)
    cal.to_csv(OUT / "calibration_by_season.csv", index=False, encoding="utf-8")
    pd.DataFrame(res["params"]).to_csv(OUT / "params_by_season.csv", index=False, encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")

    print(pd.DataFrame(res["params"]).round(4).to_string(index=False))
    for scope in ("v_A0", "v_A0_recent", "v_A1", "v_A1_recent"):
        print(f"\n{scope}: log-score gain (% of comparator loss) [95% CI], detectable, MSE gain %")
        for arm, r in res[scope].items():
            print(f"  {arm:16s} {r['gain_pct_of_A0_loss']:+.3f}% [{r['ci_pct'][0]:+.3f}, {r['ci_pct'][1]:+.3f}]  "
                  f"det {r['detectable_pct']:.3f}%  mse {r['mse_gain_pct']:+.3f}%")
    print("\npassing:", res["passing"])
    print("\nsensitivity (2020 left out of training):")
    print(pd.DataFrame(sens["params"])[["season", "r1", "e1", "e3", "n0"]].round(4).to_string(index=False))
    for arm, r in sens["v_A0"].items():
        print(f"  v A0 {arm:16s} {r['gain_pct_of_A0_loss']:+.3f}% [{r['ci_pct'][0]:+.3f}, {r['ci_pct'][1]:+.3f}]")
    print("  passing:", res["sensitivity_passing"])
    print("\nobserved/expected by season:")
    print(cal.pivot_table(index="Season", columns="arm", values="obs_over_exp").round(3)[ARMS].to_string())


if __name__ == "__main__":
    main()
