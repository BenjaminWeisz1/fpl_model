"""Check whether Opta's xG is right on average for five types of shot, including the cut-inside curler.

Curlers score about 19% more than their xG; weak-foot shots, headers, fast breaks and set pieces score 6-9% less. Reads
the shots extract_shots.py writes. Protocol and results: data/validation/shot_calibration_20261230/. Research only;
nothing in the pipeline reads it.

    python -X utf8 -m research.shot_context.calibrate_by_type
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from research.player_ratings.group_scoring import holm
from research.shot_context.extract_shots import OUT

DRAWS, SEED = 2000, 20261230
TYPES = ["weak_foot", "header", "fast_break", "set_piece", "curler"]


def load():
    """Return non-penalty shots with scaled xG and one True/False column per type."""
    s = pd.read_csv(OUT / "shots.csv.gz", low_memory=False)
    s = s.sort_values(["match_id", "period", "min", "minAdded", "id"], na_position="first").reset_index(drop=True)
    previous = s.shift(1)
    s["rebound"] = ((s.match_id == previous.match_id) & (s.teamId == previous.teamId) & (s["min"] == previous["min"])
                    & (s.minAdded.fillna(0) == previous.minAdded.fillna(0))
                    & previous.eventType.isin(["AttemptSaved", "Post"]))
    s = s[(s.situation != "Penalty") & ~s.isOwnGoal.astype(bool) & s.expectedGoals.gt(0)].copy()
    s["goal"] = (s.eventType == "Goal").astype(int)
    by_season = s.groupby(["league", "season"])
    s["level"] = by_season.goal.transform("sum") / by_season.expectedGoals.transform("sum")
    s["xg"] = s.expectedGoals * s.level

    right, left = s.shotType == "RightFoot", s.shotType == "LeftFoot"
    footed = right | left
    rights = right.groupby(s.playerId).transform("sum") - right
    others = footed.groupby(s.playerId).transform("sum") - footed
    share = rights / others.where(others >= 20)
    s["foot"] = np.select([share >= 0.65, share <= 0.35], ["R", "L"], "")
    strong = (right & (s.foot == "R")) | (left & (s.foot == "L"))
    s["strong_foot"] = strong
    s["weak_foot"] = (right & (s.foot == "L")) | (left & (s.foot == "R"))
    s["header"] = s.shotType == "Header"
    s["fast_break"] = s.situation == "FastBreak"
    s["set_piece"] = s.situation.isin(["FromCorner", "SetPiece", "ThrowInSetPiece"])
    zone = ((s.y - 34).abs().between(5, 20) & (105 - s.x).between(8, 25)
            & s.situation.isin(["RegularPlay", "FastBreak", "IndividualPlay"]))
    opposite = (right & (s.y > 34)) | (left & (s.y < 34))
    s["curler"] = zone & strong & opposite
    s["same_side"] = zone & strong & ~opposite
    return s


def ratio(s, mask, weights=None):
    """Return shots, goals per scaled xG, its interval and p-value, resampling players."""
    d = s[mask].groupby("playerId").agg(g=("goal", "sum"), x=("xg", "sum"))
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(len(d), np.full(len(d), 1 / len(d)), size=DRAWS)
    logs = np.log(np.maximum(counts @ d.g.to_numpy(), 0.5) / (counts @ d.x.to_numpy()))
    point = d.g.sum() / d.x.sum()
    z = abs(np.log(max(point, 1e-9))) / logs.std()
    low, high = np.exp(np.percentile(logs, [2.5, 97.5]))
    return {"shots": int(mask.sum()), "xg_per_shot": s.xg[mask].mean(), "goals": int(d.g.sum()), "ratio": point,
            "low": low, "high": high, "p": 2 * norm.sf(z)}


def show(name, r):
    print(f"{name:34s} n {r['shots']:6d}  xG/shot {r['xg_per_shot']:.3f}  G/xG {r['ratio']:.3f} "
          f"[{r['low']:.3f}, {r['high']:.3f}]  p {r['p']:.4f}")


def design(s, columns):
    logit = np.log(s.xg.clip(1e-4, 0.99) / (1 - s.xg.clip(1e-4, 0.99))).to_numpy()
    return np.column_stack([np.ones(len(s)), logit, *(s[c].astype(float) for c in columns)])


def fit(s, columns):
    """Fit the logistic correction, with weak priors (sd 0.3 on the types)."""
    x, y = design(s, columns), s.goal.to_numpy()
    centre = np.r_[0, 1, np.zeros(len(columns))]
    precision = 1 / np.r_[0.2, 0.2, np.full(len(columns), 0.3)] ** 2

    def loss(b):
        eta = x @ b
        gradient = x.T @ (1 / (1 + np.exp(-eta)) - y) + precision * (b - centre)
        return np.logaddexp(0, eta).sum() - y @ eta + 0.5 * (precision * (b - centre) ** 2).sum(), gradient
    return minimize(loss, centre, jac=True, method="BFGS").x


def predict(s, columns, b):
    return 1 / (1 + np.exp(-design(s, columns) @ b))


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    s = load()
    pl = s.league == "premier_league"
    print(f"{len(s)} shots, {s.playerId.nunique()} players; preferred foot known for {(s.foot != '').mean():.1%}")
    print(s.groupby(["league", "season"])["level"].first().unstack().round(3).to_string())

    results = {t: ratio(s, s[t]) for t in TYPES}
    adjusted = holm([results[t]["p"] for t in TYPES])
    print("\nPRIMARY")
    for t, p in zip(TYPES, adjusted, strict=True):
        r = results[t]
        show(t, r)
        leagues = {lg: ratio(s, s[t] & (s.league == lg)) for lg in s.league.unique()}
        for lg, v in leagues.items():
            show(f"    {lg}", v)
        sign = np.sign(r["ratio"] - 1)
        same = {lg: np.sign(v["ratio"] - 1) == sign for lg, v in leagues.items()}
        r["holm_p"] = float(p)
        r["passes"] = bool(p < 0.05 and abs(r["ratio"] - 1) >= 0.05 and same.pop("premier_league")
                           and sum(same.values()) >= 3)
        r["leagues"] = leagues
        print(f"    Holm p {p:.4f}  PASS {r['passes']}")

    print("\nSECONDARY")
    for name in ("strong_foot", "same_side", "rebound"):
        results[name] = ratio(s, s[name])
        show(name, results[name])
    volume = s.curler.groupby(s.playerId).transform("sum")
    for low, high in ((1, 10), (11, 30), (31, 75), (76, 10**6)):
        show(f"curler, players with {low}-{high}", ratio(s, s.curler & volume.between(low, high)))
    c = s[s.curler].groupby(["playerId", "season"]).agg(n=("goal", "size"), g=("goal", "sum"), x=("xg", "sum"))
    c = c[c.n >= 10].reset_index()
    c["over"] = (c.g - c.x) / c.n
    pairs = c.merge(c.assign(season=c.season - 1), on=["playerId", "season"], suffixes=("", "_next"))
    print(f"curler goals above xG per shot, season to season: r {pairs.over.corr(pairs.over_next):+.3f}, "
          f"{len(pairs)} pairs, {pairs.playerId.nunique()} players")

    train, test = s[~pl], s[pl].copy()
    base = fit(train, [])
    full = fit(train, TYPES)
    print("\nlogit coefficients:", dict(zip(["level", "slope", *TYPES], full.round(3), strict=True)))
    raw = log_loss(test.goal, test.xg)
    test["gain"] = raw - log_loss(test.goal, predict(test, TYPES, full))
    slope_only = raw - log_loss(test.goal, predict(test, [], base))
    clusters = test.groupby("playerId").gain.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=DRAWS) @ clusters
    low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
    print(f"PL log loss {raw.mean():.5f}; gain {test.gain.mean():+.5f} [{low:+.5f}, {high:+.5f}]; "
          f"level and slope alone {slope_only.mean():+.5f}")
    test["corrected"] = predict(test, TYPES, full)
    players = test.groupby("playerId").agg(name=("playerName", "first"), xg=("xg", "sum"), new=("corrected", "sum"))
    players = players[players.xg >= 5]
    change = players.new / players.xg
    change = change / (players.new.sum() / players.xg.sum())
    print(f"corrected / raw xG over {len(players)} PL players with 5+ xG: SD {change.std():.4f}, "
          f"range {change.min():.3f} to {change.max():.3f}")
    print(change.set_axis(players.name).sort_values().iloc[np.r_[0:5, -5:0]].round(3).to_string())
    results["pl_gain"] = [test.gain.mean(), low, high]
    results["player_sd"] = change.std()
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
