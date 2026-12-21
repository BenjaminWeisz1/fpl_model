"""Each player's chance of playing 0 minutes in each gameweek, for the solver's bench and captain cover (§294).

Starts from FPL Review's `P_Unused` per fixture (fplreview_minutes_breakdown.csv, §292), which includes being
unavailable. §293 found FPL Review's far-week chances for regulars below history, so for outfield players in groups
A-C (mean minutes over their last five matches: >= 85, 70-85, 55-70) and from their third fixture on, `P_Unused` is
scaled so the group's mean matches the historical rate (user decision 2026-12-15: the recent seasons, 2022-23 to
2024-25, since five substitutes became permanent). The factor is recomputed each week from the current capture, so
it falls to 1 if FPL Review comes into line. Keepers, group D and the first two fixtures (where FPL Review knows the
news) are left as they are.

A gameweek's chance of 0 minutes is the product over its fixtures (0 minutes in every one); a blank gameweek is 1.
A fixture FPL Review isn't sure is played that gameweek counts at its likelihood L: the player misses it with chance
1 - L x (1 - P0), so a possible match raises the chance of playing by L times his chance of playing in it (user
decision 2026-12-21, §318).

The historical rates live in lookups/zero_minute_rates.json, written by
    python -m fpl_model.optimizer.availability --refresh-history
from vaastav's full gameweek files (every listed player and fixture, 0-minute rows included).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_model import paths

RATES_FILE = "zero_minute_rates.json"
CHANCES_FILE = "zero_minute_chances.csv"  # precomputed for the cloud image, which has no breakdown or history (§297)
ALL_SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
RECENT_SEASONS = ["2022-23", "2023-24", "2024-25"]
ORIGINS = range(13, 18)
HORIZONS = range(1, 11)
SCALED_FROM_FIXTURE = 3
GROUPS = [("A", 85, 1e9), ("B", 70, 85), ("C", 55, 70), ("D", 35, 55)]
SCALED_GROUPS = ("A", "B", "C")
MAX_P0 = 1.0


def group_of(mean_minutes):
    for name, lo, hi in GROUPS:
        if lo <= mean_minutes < hi:
            return name
    return None


def read_merged(season):
    path = paths.RAW / "vaastav" / season / "gws" / "merged_gw.csv"
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def history_rows(seasons=ALL_SEASONS):
    """One row per (season, player, origin, horizon): group, keeper flag, 0-minute outcome (§293's design)."""
    out = []
    for season in seasons:
        m = read_merged(season)
        fx = pd.read_csv(paths.RAW / "vaastav" / season / "fixtures.csv")[["id", "event", "kickoff_time"]]
        raw = pd.read_csv(paths.RAW / "vaastav" / season / "players_raw.csv", encoding="utf-8")[["id", "element_type"]]
        m = m[["element", "fixture", "minutes"]].drop_duplicates(["element", "fixture"])
        m = m.merge(fx, left_on="fixture", right_on="id", how="inner").merge(
            raw.rename(columns={"id": "element"}), on="element", how="left")
        m = m.dropna(subset=["event"]).sort_values(["element", "kickoff_time", "fixture"])
        for element, rows in m.groupby("element", sort=False):
            ev, mins = rows["event"].to_numpy(), rows["minutes"].to_numpy()
            keeper = rows["element_type"].iloc[0] == 1
            for t in ORIGINS:
                past, future = np.flatnonzero(ev <= t), np.flatnonzero(ev > t)
                if len(past) < 5 or len(future) == 0:
                    continue
                g = group_of(mins[past[-5:]].mean())
                if g is None:
                    continue
                for k in HORIZONS:
                    if k <= len(future):
                        out.append((season, int(element), t, k, g, keeper, int(mins[future[k - 1]] == 0)))
    return pd.DataFrame(out, columns=["Season", "Element", "Origin", "k", "Group", "Keeper", "Zero"])


def refresh_history_rates(data=paths.CURRENT):
    """Write the recent seasons' outfield 0-minute rate per group, fixtures 3-10 pooled, to the lookup."""
    rows = history_rows(RECENT_SEASONS)
    rows = rows[~rows.Keeper & rows.k.between(SCALED_FROM_FIXTURE, max(HORIZONS))]
    rates = rows.groupby("Group")["Zero"].mean().round(4).to_dict()
    record = {"rates": rates, "seasons": RECENT_SEASONS, "origins": [min(ORIGINS), max(ORIGINS)],
              "fixtures": [SCALED_FROM_FIXTURE, max(HORIZONS)], "rows": int(len(rows)),
              "how": "python -m fpl_model.optimizer.availability --refresh-history (§293-§294)"}
    path = paths.current_file(RATES_FILE, root=data)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def current_profiles(data=paths.CURRENT, season=2026, before_round=None):
    """{FPL ID: mean minutes over the team's last five played matches before `before_round`} from the 2026 data."""
    b = pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv", root=data), encoding="utf-8-sig")
    before_round = before_round or int(b["Gameweek"].min())
    players = pd.read_csv(paths.current_file("players_current.csv", root=data), encoding="utf-8-sig")
    ident = players.drop_duplicates(["Raw_Web_Name", "Team_Short"], keep=False)[["Raw_Web_Name", "Team_Short", "Player", "Team"]]
    keys = b[["ID", "Name", "Team"]].drop_duplicates().merge(
        ident, left_on=["Name", "Team"], right_on=["Raw_Web_Name", "Team_Short"], how="inner", suffixes=("", "_full"))
    results = pd.read_csv(paths.current_file("match_results.csv", root=data), encoding="utf-8-sig", low_memory=False)
    fixtures = pd.read_csv(paths.current_file("fixtures.csv", root=data), encoding="utf-8-sig")
    played = results[(results.Season == season) & results.Home_Goals.notna()][["Home", "Away"]].copy()
    for frame in (played, fixtures):
        for c in ("Home", "Away"):
            frame[c] = frame[c].str.strip()
    played = played.merge(fixtures[fixtures.Season == season][["Home", "Away", "Round"]], on=["Home", "Away"], how="left")
    played = played[played.Round < before_round]
    team_matches = pd.concat([
        played.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home"),
        played.rename(columns={"Away": "Team", "Home": "Opponent"}).assign(Venue="Away")]).sort_values(["Team", "Round"])
    last5 = {team: list(zip(g.Opponent, g.Venue, strict=True)) for team, g in team_matches.groupby("Team")}
    last5 = {team: games[-5:] for team, games in last5.items() if len(games) >= 5}
    pms = pd.read_csv(paths.current_file("player_match_stats.csv", root=data), encoding="utf-8-sig", low_memory=False,
                      usecols=["Season", "Player", "Team", "Opponent", "Venue", "Minutes"])
    pms = pms[pms.Season == season].groupby(["Player", "Team", "Opponent", "Venue"])["Minutes"].sum().to_dict()
    return {int(r.ID): float(np.mean([pms.get((r.Player, r.Team_full, o, v), 0) for o, v in last5[r.Team_full]]))
            for r in keys.itertuples() if r.Team_full in last5}


def zero_minute_probabilities(gws, data=paths.CURRENT):
    """({(FPL ID, gw): chance of 0 minutes in the gameweek}, report). Players without a breakdown row are left out.

    Without FPL Review's breakdown (the cloud image) the chances come from CHANCES_FILE, written by write_chances at
    deploy time from the same calculation.
    """
    breakdown = paths.current_file("fplreview_minutes_breakdown.csv", root=data)
    chances = paths.current_file(CHANCES_FILE, root=data)
    if not breakdown.exists() and chances.exists():
        c = pd.read_csv(chances, encoding="utf-8-sig")
        c = c[c["Gameweek"].isin(gws)]
        p0 = {(int(i), int(w)): float(v) for i, w, v in zip(c["ID"], c["Gameweek"], c["P0"], strict=True)}
        return p0, {"source": CHANCES_FILE, "players": int(c["ID"].nunique())}
    b = pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv", root=data), encoding="utf-8-sig")
    b = b.sort_values(["ID", "Gameweek", "Fixture"])
    b["k"] = b.groupby("ID").cumcount() + 1
    rates = json.loads(paths.current_file(RATES_FILE, root=data).read_text(encoding="utf-8"))["rates"]
    profiles = current_profiles(data)
    b["Group"] = b["ID"].map(lambda i: group_of(profiles[i]) if i in profiles else None)
    scaled = b["Group"].isin(SCALED_GROUPS) & b["Pos"].ne("GKP") & b["k"].between(SCALED_FROM_FIXTURE, max(HORIZONS))
    factors = {}
    for g in SCALED_GROUPS:
        rows = scaled & b["Group"].eq(g)
        mean = b.loc[rows, "P_Unused"].mean()
        factors[g] = float(rates[g] / mean) if rows.any() and mean > 0 else 1.0
    b["P0"] = b["P_Unused"]
    b.loc[scaled, "P0"] = (b.loc[scaled, "P_Unused"] * b.loc[scaled, "Group"].map(factors)).clip(upper=MAX_P0)
    b["P0_Weighted"] = 1 - b.get("Likelihood", 1.0) * (1 - b["P0"])
    week = b.groupby(["ID", "Gameweek"])["P0_Weighted"].prod()
    p0 = {}
    ids = b["ID"].unique()
    for i in ids:
        for w in gws:
            p0[int(i), int(w)] = float(week.get((i, w), 1.0))
    report = {"factors": {g: round(f, 4) for g, f in factors.items()}, "history_rates": rates,
              "players": int(len(ids)), "profiled": int(sum(1 for i in ids if i in profiles))}
    return p0, report


def write_chances(target, data=paths.CURRENT):
    """Write every breakdown gameweek's chances of 0 minutes to `target` (ID, Gameweek, P0), for the cloud image."""
    gws = sorted(int(w) for w in pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv", root=data),
                                             encoding="utf-8-sig")["Gameweek"].unique())
    p0, report = zero_minute_probabilities(gws, data)
    rows = pd.DataFrame([(i, w, v) for (i, w), v in sorted(p0.items())], columns=["ID", "Gameweek", "P0"])
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(target, index=False, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh-history", action="store_true", help="rewrite lookups/zero_minute_rates.json")
    args = parser.parse_args()
    if args.refresh_history:
        print(json.dumps(refresh_history_rates(), indent=2))
    else:
        gws = sorted(pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv"), encoding="utf-8-sig")["Gameweek"].unique())
        _, report = zero_minute_probabilities(gws)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
