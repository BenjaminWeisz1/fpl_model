"""Defcon chance averaged over the minutes a player may get, instead of taken at his expected minutes.

A threshold chance isn't linear in minutes: 63 expected minutes that means "88 or nothing" is worth far more than a sure
63. Protocol, written before scoring: data/validation/defcon_minutes_20261227/protocol.md. Arms:

    control  the chance at expected minutes (production)
    L        P60 x chance(long) + (P1 - P60) x chance(cameo), expected minutes kept
    C        FPL Review's full / taken off / brought on chances, where a capture exists (GW16 on)

Independent set: 2025/26 and 2026/27 GW1-9 with minutes forecast from the team's last matches. Frozen set: our own
pre-deadline forecasts from GW10. `--first 18` scores the confirmation weeks once they are played.

Run (after defcon_yardstick, under a minute):
    python -u -X utf8 -m research.defcon.evaluate_minutes_mix [--first 10] [--last 38]
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from fpl_model.clean_sheet_exposure import SUB_OFF_SPREAD
from fpl_model.fplreview import clean_fplreview_capture as capture_stage
from fpl_model.league_rates import minute_bands
from research.defcon import defcon_yardstick as ys

FPLREVIEW_MATCH = 95                 # FPL Review's full match, minutes
LONG_MIN, LONG_MAX = 60, 90
WINDOW = 5
LAST_INDEPENDENT_ROUND = 9
XMINS_BINS = [-0.1, 1, 15, 30, 45, 60, 75, 85, 91]


def lookup_mix(mu90, xmins, p1, p60, threshold, cameo):
    """Hit chance over playing 60+, a cameo or nothing, keeping expected minutes where 60-90 allows it."""
    xmins, p1, p60 = (np.asarray(v, dtype=float) for v in (xmins, p1, p60))
    p_cameo = np.clip(p1 - p60, 0, None)
    long = np.divide(xmins - p_cameo * cameo, p60, out=np.full(len(p60), float(LONG_MIN)), where=p60 > 0)
    long = np.clip(long, LONG_MIN, LONG_MAX)
    return p60 * ys.hit_chance(mu90, long, threshold) + p_cameo * ys.hit_chance(mu90, np.full(len(p60), cameo), threshold)


def capture_mix(mu90, breakdown, threshold):
    """Hit chance over FPL Review's full match, taken off (a spread around the mean minute) and brought on."""
    mu90, threshold = np.asarray(mu90, dtype=float), np.asarray(threshold)
    minute = np.arange(1, 90)
    centre = breakdown["Min_SubOff"].to_numpy(dtype=float)[:, None]
    weight = norm.pdf((minute - centre) / SUB_OFF_SPREAD)
    weight = weight / weight.sum(axis=1, keepdims=True)
    off = (weight * ys.hit_chance(mu90[:, None], minute[None, :], threshold[:, None])).sum(axis=1)
    on = ys.hit_chance(mu90, breakdown["Min_SubOn"].to_numpy(dtype=float) * 90 / FPLREVIEW_MATCH, threshold)
    return (breakdown["P_Full"].to_numpy() * ys.hit_chance(mu90, np.full(len(mu90), 90.0), threshold)
            + breakdown["P_SubOff"].to_numpy() * off + breakdown["P_SubOn"].to_numpy() * on)


def independent_rows(window):
    """Player x team match rows with minutes forecast from the team's last `window` matches, 0-minute matches included."""
    matches = ys.fpl_era_matches()
    held = ys.held_out_rows()
    held = held[held["Pos"].isin(["D", "M"])]
    keep = matches["Season"].eq(ys.SEASON - 1) | matches["Round"].le(LAST_INDEPENDENT_ROUND)
    # Team-match numbers follow kickoff order, so rounds 1-9 are the first nine numbers unless a match was moved.
    m = matches[keep].merge(held[[*ys.KEYS, "Pos", "mu", "Hit", "Arrival", "MatchesPlayed", "Threshold"]], on=ys.KEYS,
                            how="left", validate="one_to_one")
    total = m.groupby(["Season", "Team"])["Team_Match"].max()
    last_match = m.groupby(["Season", "Player"])["Team_Match"].transform("max")
    parts = []
    for (season, player, team), g in m.sort_values("Team_Match").groupby(["Season", "Player", "Team"], sort=False):
        if g["mu"].isna().all():
            continue
        first = int(g["Team_Match"].iloc[0])
        moved = g["Team_Match"].iloc[-1] < last_match[g.index[0]] and m.loc[m["Season"].eq(season) & m["Player"].eq(player), "Team"].nunique() > 1
        end = int(g["Team_Match"].iloc[-1]) if moved else int(total[(season, team)])
        grid = pd.DataFrame(index=pd.RangeIndex(first, end + 1, name="Team_Match"))
        grid = grid.join(g.set_index("Team_Match")[["Minutes", "Hit", "mu", "Pos", "Arrival", "MatchesPlayed", "Threshold"]])
        grid["Minutes"] = grid["Minutes"].fillna(0.0)
        grid["Hit"] = grid["Hit"].fillna(0.0)
        for lag in range(1, window + 1):
            grid[f"lag{lag}"] = grid["Minutes"].shift(lag)
        # A played match has its own pre-match mean; a missed one takes the last known. No back-fill.
        known = ["mu", "Pos", "Arrival", "MatchesPlayed", "Threshold"]
        grid[known] = grid[known].ffill().infer_objects()
        parts.append(grid.reset_index().assign(Season=season, Player=player, Team=team))
    r = pd.concat(parts, ignore_index=True)
    lags = [f"lag{i}" for i in range(1, window + 1)]
    r = r.dropna(subset=[*lags, "mu"]).reset_index(drop=True)
    r["Arrival"] = r["Arrival"].astype(bool)
    r["xMins"] = r[lags].mean(axis=1)
    table = ys.read("mins_lookup_table.csv").sort_values("xMins")
    raw = r["xMins"] * FPLREVIEW_MATCH / 90
    r["P60"] = np.interp(raw, table["xMins"], table["P60"])
    r["P1"] = np.interp(raw, table["xMins"], table["AppPts"]) - r["P60"]
    r["Role"] = r["Pos"]
    r["mechanism"] = np.mean([ys.hit_chance(r["mu"], r[c], r["Threshold"]) for c in lags], axis=0)
    return r


def breakdown_for(gameweek):
    """FPL Review's breakdown of one gameweek from its raw capture, keyed as our snapshots are; None without one."""
    path = capture_stage.folder_for(ys.SEASON, gameweek) / capture_stage.SOURCE_NAME
    if not path.is_file():
        return None
    b = capture_stage.build_breakdown(capture_stage.real_players(capture_stage.load_capture(path)), [gameweek])
    players = ys.read("players_current.csv")
    names = pd.concat([players.assign(Name=players["Raw_Web_Name"]), players.assign(Name=players["Web_Name"])])
    names = names.drop_duplicates(["Name", "Team_Short"])[["Name", "Team_Short", "Web_Name", "Team"]]
    full = dict(zip(players["Team_Short"], players["Team"]))
    b = b.rename(columns={"Team": "Team_Short", "xMins": "Review_xMins"}).merge(names, on=["Name", "Team_Short"], how="inner")
    return b.assign(GW=gameweek, Opponent=b["Opponent"].map(full), Venue=np.where(b["Home"], "Home", "Away")).drop_duplicates(
        ["GW", "Web_Name", "Team", "Opponent", "Venue"])


def summary(r, arms, control="control"):
    """Total points forecast and scored, and each arm's points MSE and log loss change."""
    losses, logs = ({k: f(r["Hit"], p) for k, p in arms.items()} for f in (ys.points_mse, ys.log_loss))
    out = {"rows": len(r), "players": int(r["Player"].nunique()), "points_scored": float(2 * r["Hit"].sum())}
    for name, p in arms.items():
        out[name] = {"points_forecast": float(2 * np.sum(p)), "mse": float(losses[name].mean())}
        if name != control:
            out[name]["mse_change"] = ys.compare(r, losses[name], losses[control])
            out[name]["log_loss_change"] = ys.compare(r, logs[name], logs[control])
    return out


def by_minutes(r, arms):
    """Points scored and forecast per row, and MSE change, in bands of expected minutes."""
    rows = []
    control = ys.points_mse(r["Hit"], arms["control"])
    for band, index in r.groupby(pd.cut(r["xMins"], XMINS_BINS), observed=True).groups.items():
        i = r.index.get_indexer(index)
        row = {"xMins": str(band), "rows": len(i), "scored": 2 * r["Hit"].to_numpy()[i].mean()}
        for name, p in arms.items():
            row[name] = 2 * np.asarray(p)[i].mean()
            if name != "control":
                row[f"{name}_dMSE"] = (ys.points_mse(r["Hit"], p) - control)[i].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", type=int, default=ys.FIRST_FROZEN_GW)
    parser.add_argument("--last", type=int, default=38)
    args = parser.parse_args()
    cameo = minute_bands()[1]
    results, tables = {"cameo_minutes": cameo}, {}
    if args.first == ys.FIRST_FROZEN_GW:
        for window in (WINDOW, 10):
            r = independent_rows(window)
            arms = {"control": ys.hit_chance(r["mu"], r["xMins"], r["Threshold"]),
                    "L": lookup_mix(r["mu"], r["xMins"], r["P1"], r["P60"], r["Threshold"], cameo),
                    "mechanism": r["mechanism"].to_numpy()}
            results[f"independent_last{window}"] = summary(r, arms)
            if window == WINDOW:
                tables["independent_minutes"] = by_minutes(r, arms)
                tables["independent_groups"] = ys.group_table(r, arms, "control", ys.points_mse)
                for season in (ys.SEASON - 1, ys.SEASON):
                    m = r["Season"].eq(season).to_numpy()
                    results[f"independent_{season}"] = summary(r[m].reset_index(drop=True), {k: v[m] for k, v in arms.items()})

    everyone = ys.frozen_rows(args.first, args.last)
    everyone["control"] = ys.hit_chance(everyone["mu"], everyone["xMins"], everyone["Threshold"])
    everyone["L"] = lookup_mix(everyone["mu"], everyone["xMins"], everyone["P1"], everyone["P60"], everyone["Threshold"], cameo)
    found = [b for b in map(breakdown_for, sorted(everyone["GW"].unique())) if b is not None]
    everyone["C"] = np.nan
    if found:
        columns = ["P_Full", "P_SubOff", "Min_SubOff", "P_SubOn", "Min_SubOn", "P_Unused", "Review_xMins"]
        keys = ["GW", "Web_Name", "Team", "Opponent", "Venue"]
        everyone = everyone.merge(pd.concat(found)[[*keys, *columns]], on=keys, how="left", validate="one_to_one")
        has = everyone["P_Full"].notna()
        everyone.loc[has, "C"] = capture_mix(everyone.loc[has, "mu"], everyone[has], everyone.loc[has, "Threshold"])
    for label, positions in (("frozen", ["D", "M"]), ("frozen_forwards", ["F"])):
        r = everyone[everyone["Pos"].isin(positions)].reset_index(drop=True)
        arms = {k: r[k].to_numpy() for k in ("control", "L")}
        results[label] = summary(r, arms)
        weeks = {}
        for gw, g in r.groupby("GW"):
            loss = {k: ys.points_mse(g["Hit"], g[k]).mean() for k in arms}
            weeks[int(gw)] = [2 * g["Hit"].sum(), round(2 * g["control"].sum(), 1), round(2 * g["L"].sum(), 1), round(loss["L"] - loss["control"], 5)]
        results[label]["weeks: scored, control, L, MSE change"] = weeks
        if label == "frozen":
            tables["frozen_minutes"] = by_minutes(r, arms)
            tables["frozen_groups"] = ys.group_table(r, arms, "control", ys.points_mse)
        covered = r[r["C"].notna()].reset_index(drop=True)
        if len(covered) and label == "frozen":
            arms = {k: covered[k].to_numpy() for k in ("control", "L", "C")}
            results["capture_weeks"] = {"gameweeks": sorted(map(int, covered["GW"].unique())),
                                        "rows_without_breakdown": int(r[r["GW"].isin(covered["GW"])]["C"].isna().sum()), **summary(covered, arms)}
            results["capture_weeks"]["C_against_L"] = ys.compare(covered, ys.points_mse(covered["Hit"], covered["C"]), ys.points_mse(covered["Hit"], covered["L"]))
            tables["capture_minutes"] = by_minutes(covered, arms)
    suffix = "" if args.first == ys.FIRST_FROZEN_GW else f"_from_gw{args.first}"
    (ys.OUT / f"minutes_results{suffix}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    everyone.to_csv(ys.OUT / f"minutes_frozen_rows{suffix}.csv.gz", index=False, encoding="utf-8-sig")
    print(json.dumps(results, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        for name, t in tables.items():
            t.to_csv(ys.OUT / f"minutes_{name}{suffix}.csv", index=False, encoding="utf-8-sig")
            print(f"\n{name}\n{t.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
