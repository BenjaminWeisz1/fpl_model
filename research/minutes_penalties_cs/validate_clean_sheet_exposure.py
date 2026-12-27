"""Clean-sheet and goals-conceded points of players taken off after 60 minutes, tested on 2018-2026 matches.

A player off at 60-89 keeps his clean sheet if his team concedes nothing while he is on. The protocol, written before
scoring, is data/validation/clean_sheet_exposure_20261227/protocol.md.

    python -m research.minutes_penalties_cs.validate_clean_sheet_exposure
"""
import json

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.league_rates import penalty_rates

OUT = paths.DATA / "validation" / "clean_sheet_exposure_20261227" / "results.json"
KEY = ["Season", "Team", "Opponent", "Venue"]
POSITIONS = {1: "G", 2: "D", 3: "M", 4: "F"}
LAST, SHRINK = 38, 10
DRAWS = 2000


def deduction(goals):
    """Expected number of complete pairs of goals conceded, for Poisson goals."""
    return goals / 2 - (1 - np.exp(-2 * goals)) / 4


def forecasts():
    """Expected goals conceded of each team in each match, from the pre-match ratings."""
    r = pd.read_csv(paths.current_file("team_ratings_history.csv"), encoding="utf-8-sig", low_memory=False)
    attempts, conversion = penalty_rates()
    r["Order"] = range(len(r))
    sides = []
    for venue, team, opponent in (("Home", "Home", "Away"), ("Away", "Away", "Home")):
        sides.append(pd.DataFrame({"Season": r["Season"], "Team": r[team], "Opponent": r[opponent], "Venue": venue, "Order": r["Order"],
                                   "Expected": r[f"{opponent}_Prediction"] * (1 + attempts * conversion),
                                   "Team_GC": r[f"{opponent}_Goals"]}))
    return pd.concat(sides).drop_duplicates(KEY)


def load_rows():
    v = pd.read_csv(paths.current_file("vaastav_player_match_history.csv"), encoding="utf-8-sig", low_memory=False)
    positions = {}
    for path in sorted((paths.RAW / "vaastav").glob("20*/players_raw.csv")):
        raw = pd.read_csv(path, encoding="latin-1", low_memory=False)
        positions[int(path.parent.name[:4])] = dict(zip(raw["id"], raw["element_type"].map(POSITIONS), strict=True))
    v["Pos"] = [positions[s].get(e) for s, e in zip(v["Season"], v["Element_FPL"], strict=True)]
    v["Name"] = v["Local_Player"].fillna(v["Name_FPL"])
    v = v.rename(columns={"minutes": "Minutes", "clean_sheets": "CS", "goals_conceded": "GC"})
    p = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    p = p[p["Data_Source"] == "FPL_API"].rename(columns={"Clean_Sheet": "CS", "Goals_Conceded": "GC", "Player": "Name"})
    now = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig").drop_duplicates("Player").set_index("Player")["Pos"]
    p["Pos"] = p["Name"].map(now)  # players who have left since have no position and are dropped
    columns = [*KEY, "Name", "Pos", "Minutes", "CS", "GC"]
    rows = pd.concat([v[columns], p[columns]], ignore_index=True)
    rows = rows[(rows["Minutes"] >= 60) & rows["Pos"].isin(["D", "M"])]
    n = len(rows)
    rows = rows.merge(forecasts(), on=KEY, how="left").dropna(subset=["Expected"])
    print(f"{n} rows of 60+ minutes, {len(rows)} with a pre-match forecast")
    rows["Off"] = (rows["Minutes"] < 90).astype(float)
    return rows.sort_values(["Order", "Team", "Name"]).reset_index(drop=True)


def fitted(train):
    off = train[train["Off"] == 1]
    return off["GC"].sum() / off["Team_GC"].sum(), train.groupby("Pos")["Off"].mean()


def trailing(rows, position_rate):
    past = rows.groupby("Name")["Off"].transform(lambda s: s.shift().rolling(LAST, min_periods=1).sum()).fillna(0)
    n = rows.groupby("Name")["Off"].transform(lambda s: s.shift().rolling(LAST, min_periods=1).count()).fillna(0)
    return (past + SHRINK * position_rate) / (n + SHRINK)


def points(rows, h, share):
    e, back = rows["Expected"], rows["Pos"].eq("D")
    sheet = (1 - h) * np.exp(-e) + h * np.exp(-share * e)
    lost = (1 - h) * deduction(e) + h * deduction(share * e)
    return np.where(back, 4 * sheet - lost, sheet)


def compare(rows, arm, rng):
    """Mean squared error of an arm against control, with a match-cluster interval, and the mean errors."""
    change = (rows[arm] - rows["Actual"]) ** 2 - (rows["control"] - rows["Actual"]) ** 2
    base = ((rows["control"] - rows["Actual"]) ** 2).mean()
    g = change.groupby(rows["Order"]).agg(["sum", "count"]).to_numpy()
    pick = rng.integers(0, len(g), (DRAWS, len(g)))
    draws = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"rows": len(rows), "control_mse": base, "change": change.mean(), "change_pct": 100 * change.mean() / base,
            "low": lo, "high": hi, "error_control": (rows["control"] - rows["Actual"]).mean(), "error_arm": (rows[arm] - rows["Actual"]).mean()}


def main():
    rows = load_rows()
    rows["Actual"] = np.where(rows["Pos"].eq("D"), 4 * rows["CS"] - rows["GC"] // 2, rows["CS"])
    shares = {}
    for season in range(2018, 2027):
        at = rows["Season"] == season
        share, rate = fitted(rows[rows["Season"] < min(season, 2025)])
        shares[season] = {"share": share, **rate.to_dict()}
        position = rows["Pos"].map(rate)
        own = trailing(rows, position)
        for arm, h in (("control", 0.0), ("mechanism", rows["Off"]), ("position", position), ("trailing", own)):
            rows.loc[at, arm] = points(rows, h, share)[at]
    rng = np.random.default_rng(42)
    sets = {"2018-2024": rows["Season"].between(2018, 2024), "2025-2026": rows["Season"] >= 2025}
    out = {"fitted": shares, "results": {}}
    for name, keep in sets.items():
        for who, also in (("all", True), ("D", rows["Pos"].eq("D")), ("M", rows["Pos"].eq("M"))):
            for arm in ("mechanism", "position", "trailing"):
                r = compare(rows[keep & also], arm, rng)
                out["results"][f"{name} {who} {arm}"] = r
                print(f"{name} {who:3} {arm:9} n={r['rows']:6} MSE {r['control_mse']:.4f} change {r['change']:+.5f} ({r['change_pct']:+.2f}%) "
                      f"[{r['low']:+.5f}, {r['high']:+.5f}] mean error {r['error_control']:+.3f} -> {r['error_arm']:+.3f}")
    stay = rows[rows["Season"].ge(2018) & rows["Off"].eq(0)]
    print("stayed on, control mean error:", stay.groupby("Pos").apply(lambda g: (g["control"] - g["Actual"]).mean(), include_groups=False).round(3).to_dict())
    by = rows[rows["Season"].ge(2018)].groupby("Season").apply(
        lambda g: ((g["trailing"] - g["Actual"]) ** 2 - (g["control"] - g["Actual"]) ** 2).mean(), include_groups=False)
    print("trailing change by season:", by.round(5).to_dict())
    print("fitted:", {s: {k: round(float(x), 3) for k, x in f.items()} for s, f in shares.items()})
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
