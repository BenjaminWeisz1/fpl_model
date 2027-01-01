"""Test shrinking a player's finishing towards his position's average instead of 1, on five leagues.

It forecast goals better than the formula then live. The follow-up scripts found that centre-backs' average is the part
that matters, and only that was adopted. Protocol and results: data/validation/position_finishing_20261230/. Research
only; no production writes.

    python -X utf8 -m research.player_ratings.validate_position_finishing
"""
import json

import numpy as np
import pandas as pd

from fpl_model import paths
from research.team_alignment import alignment as al
from research.team_alignment import combined as cb

OUT = paths.VALIDATION / "position_finishing_20261230"
GROUPS = ["CB", "FB", "CM", "AW", "FW"]
DRAWS = 2000


def before(frame, keys, columns):
    """Return each column's running total over the key's earlier matches (rows of the same match left out)."""
    per_match = frame.groupby([*keys, "match"], sort=False)[columns].sum()
    earlier = per_match.groupby(level=list(range(len(keys)))).cumsum() - per_match
    return frame[[*keys, "match"]].join(earlier, on=[*keys, "match"])[columns]


def load():
    """Return the five leagues' rows in date order, with the live rating's pre-match forecast."""
    f = pd.read_parquet(al.OUT / "frame_ctx.parquet")
    final = pd.read_parquet(cb.OUT / "final_forecasts.parquet")
    assert len(f) == len(final)
    f["live"] = final["final_n"].to_numpy()
    f["match"] = f.league + f.match_id.astype(str)
    f["npg"] = f.npg.fillna(0.0)
    f = f.sort_values(["league", "order"], kind="stable").reset_index(drop=True)
    assert f[["npg", "y_n", "live"]].notna().all().all(), f[["npg", "y_n", "live"]].isna().sum().to_dict()
    return f


def add_finishing(f):
    """Add each arm's finishing ratio, from matches before the row's own."""
    f[["g0", "x0"]] = before(f, ["league", "Player"], ["npg", "y_n"])
    level = before(f.assign(everyone=1), ["league", "everyone"], ["npg", "y_n"])
    level = (level.npg + 30) / (level.y_n + 30)
    centre = pd.DataFrame(index=f.index)
    minutes = pd.DataFrame(index=f.index)
    for g in GROUPS:
        mine = f.group.eq(g)
        part = f[["league", "match"]].assign(npg=f.npg.where(mine, 0), y_n=f.y_n.where(mine, 0),
                                             everyone=1, Player=f.Player, mins=f.Minutes.where(mine, 0))
        past = before(part, ["league", "everyone"], ["npg", "y_n"])
        centre[g] = (past.npg + 30) / (past.y_n + 30)
        minutes[g] = before(part, ["league", "Player"], ["mins"]).mins
    first = minutes.sum(axis=1).eq(0)
    today = pd.get_dummies(f.group).reindex(columns=GROUPS, fill_value=0).astype(float)
    weights = minutes.where(~first, today)
    known = weights.sum(axis=1)
    m = (weights * centre).sum(axis=1) / known.where(known > 0)
    m = m.fillna(level)
    for name, c, middle in (("one30", 30, 1.0), ("one100", 100, 1.0), ("level30", 30, level), ("pos30", 30, m),
                            ("pos100", 100, m)):
        f[name] = (f.g0 + c * middle) / (f.x0 + c)
    return centre


def losses(f, mask, form, arm):
    y = f.npg[mask].to_numpy()
    q = np.maximum((f[form] * f[arm])[mask].to_numpy(), 0.001)
    return y * np.log(q) - q, (y - q) ** 2


def compare(f, mask, form, arm, base="one30"):
    """Return the arm's log-likelihood gain per row and percentage change in squared error, with intervals."""
    (l1, e1), (l0, e0) = losses(f, mask, form, arm), losses(f, mask, form, base)
    d = pd.DataFrame({"l": l1 - l0, "e1": e1, "e0": e0, "n": 1.0, "p": (f.league + f.Player)[mask].to_numpy()})
    d = d.groupby("p").sum().to_numpy()
    s = np.random.default_rng(1).multinomial(len(d), np.full(len(d), 1 / len(d)), size=DRAWS) @ d
    ll, mse = s[:, 0] / s[:, 3], 100 * (s[:, 1] / s[:, 2] - 1)
    t = d.sum(0)
    return {"ll": t[0] / t[3], "ll_ci": np.percentile(ll, [2.5, 97.5]).tolist(),
            "mse": 100 * (t[1] / t[2] - 1), "mse_ci": np.percentile(mse, [2.5, 97.5]).tolist()}


def calibration(f, mask, form, arms):
    """Goals / forecast by group."""
    d = pd.DataFrame({"group": f.group, "npg": f.npg, **{a: f[form] * f[a] for a in arms}})[mask]
    t = d.groupby("group").sum()
    return pd.DataFrame({"goals": t.npg, **{a: t.npg / t[a] for a in arms}}).loc[GROUPS]


def main():
    f = load()
    centres = add_finishing(f)
    pl = f.league.eq("premier_league")
    sets = {"four leagues 2022-25": ~pl & f.Season.ge(2022), "Premier League 2020-26": pl & f.Season.ge(2020)}
    forms = {"a: match npxG": "y_n", "b: live forecast": "live"}
    last = f.groupby("league").tail(1).index
    print("position centres now\n", centres.loc[last].set_axis(f.league[last]).round(3).to_string())
    res = {}
    for name, mask in sets.items():
        print(f"\n== {name}: {mask.sum()} rows, {int(f.npg[mask].sum())} goals")
        for label, form in forms.items():
            for arm in ("one100", "level30", "pos30", "pos100"):
                r = res[f"{name}|{form}|{arm}"] = compare(f, mask, form, arm)
                print(f"{label:17s} {arm:8s} LL {r['ll']*1e5:+6.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]"
                      f"   MSE {r['mse']:+.3f}% [{r['mse_ci'][0]:+.3f}, {r['mse_ci'][1]:+.3f}]")
            print(calibration(f, mask, form, ["one30", "level30", "pos30", "pos100"]).round(3).to_string())
    four, prem = sets
    for a, b in (("pos30", "one100"), ("pos30", "level30"), ("pos100", "pos30")):
        r = res[f"{a} v {b}"] = compare(f, sets[four], "y_n", a, b)
        print(f"four leagues, form a, {a} v {b}: LL {r['ll']*1e5:+.2f}e-5 [{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]")
    print("\nby season, form a, LL e-5, pos30:")
    for name, mask in sets.items():
        print(name, {int(y): round(compare(f, mask & f.Season.eq(y), "y_n", "pos30")["ll"] * 1e5, 2)
                     for y in sorted(f.Season[mask].unique())})
    for arm in ("pos30", "pos100"):
        cal = calibration(f, sets[four], "y_n", ["one30", arm])
        rules = {1: res[f"{four}|y_n|{arm}"]["ll_ci"][0] > 0,
                 2: res[f"{four}|live|{arm}"]["ll"] > 0 and res[f"{four}|live|{arm}"]["mse"] <= 0.02,
                 3: all(res[f"{prem}|{form}|{arm}"]["ll"] > 0 for form in forms.values()),
                 4: all(compare(f, sets[four], "y_n", arm, b)["ll"] > 0 for b in ("one100", "level30")),
                 5: bool((((cal[arm] - 1).abs() - (cal.one30 - 1).abs()) <= 0.02).all())}
        res[f"rules|{arm}"] = {str(k): bool(v) for k, v in rules.items()}
        print(arm, "rules", rules)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
