"""
Scores our forecasts and Solio's Baselines against what happened, stat by stat (protocol in
data/validation/solio_outcomes_20261215/protocol.md). A week without a usable Solio capture (GW16) is skipped.

For each gameweek g, our forecast is the last pre-deadline part-2 snapshot of GW g, and Solio's is that
snapshot's copy or the raw capture made before the deadline (compare_solio.solio_for_snapshot). Outcomes are
FPL's event/<g>/live and fixtures, cached under the output folder's raw/ on first run.

Per player-gameweek: points, minutes, and goals, assists, bonus and defensive contributions at the minutes
actually played; clean sheets per team fixture. Solio's rates are fixture-neutral, so each stat is scored for
Solio as captured and with our fixture adjustment applied to it ("solio_fx"). Reports each side's MSE, the
difference with a player-cluster bootstrap interval, and the blend weight on ours. Benchmark only (§236).

Run:
    python -m research.solio.score_solio_outcomes --folder solio_outcomes_<date> [--first 11 --last 15]
The folder is made under data/validation/; one that already holds results is refused, so older evidence stays.
"""
import argparse
import json

import numpy as np
import pandas as pd
import requests

from fpl_model import paths
from fpl_model.defcon_scaling import points_mu90
from fpl_model.solio.compare_solio import solio_for_snapshot

OUT = paths.VALIDATION / "solio_outcomes_20261215"          # the first scoring, GW11-15; defcon_vs_solio's default
SEASON = 2026
DRAWS = 2000
SEED = 20261215
REGULAR = 60
MIN_XMINS = 18
CS_CAP = 0.99
LIVE_URL = "https://fantasy.premierleague.com/api/event/{gw}/live/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/?event={gw}"
BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"

# stat -> (our column, Solio per-90 column, outcome column, positions)
RATE_STATS = {
    "goals": ("Goals", "Solio_G90", "goals_scored", "DMF"),
    "assists": ("Assists", "Solio_A90", "assists", "GDMF"),
    "bonus": ("BonusPts", "Solio_Bon90", "bonus", "GDMF"),
    "dc": ("DC", "Solio_DC90", "defensive_contribution", "DMF"),
}


def cached_json(name, url, folder):
    path = folder / "raw" / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        path.write_text(resp.text, encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def outcomes(gameweeks, folder):
    """Player rows (FPL id, round, stats) and team-fixture clean sheets for the played gameweeks."""
    teams = {t["id"]: t["short_name"] for t in cached_json("bootstrap_teams.json", BOOTSTRAP_URL, folder)["teams"]}
    players, sheets = [], []
    for gw in gameweeks:
        fixtures = cached_json(f"fixtures_gw{gw}.json", FIXTURES_URL.format(gw=gw), folder)
        unfinished = [f["id"] for f in fixtures if not f["finished"]]
        if unfinished:
            raise SystemExit(f"GW{gw} has unfinished fixtures {unfinished}; delete raw/ and rerun later")
        for f in fixtures:
            sheets.append({"Round": gw, "Team": teams[f["team_h"]], "CS": int(f["team_a_score"] == 0)})
            sheets.append({"Round": gw, "Team": teams[f["team_a"]], "CS": int(f["team_h_score"] == 0)})
        for el in cached_json(f"live_gw{gw}.json", LIVE_URL.format(gw=gw), folder)["elements"]:
            players.append({"FPL_ID": el["id"], "Round": gw, **{k: el["stats"][k] for k in (
                "minutes", "total_points", "goals_scored", "assists", "bonus", "defensive_contribution")}})
    return pd.DataFrame(players), pd.DataFrame(sheets)


def snapshot_for(gw):
    found = sorted((paths.SNAPSHOTS / str(SEASON) / f"GW{gw}").glob("*_pre_deadline_partall"))
    if not found:
        raise SystemExit(f"no pre-deadline part-2 snapshot for GW{gw}")
    return found[-1]


def our_rounds(snap):
    """Our forecast per player and round, with DC as a count per 90 on FPL's scale."""
    comp = pd.read_csv(snap / "outputs" / "predicted_components.csv", encoding="utf-8-sig")
    sim = pd.read_csv(snap / "outputs" / "simulation_features.csv", encoding="utf-8-sig")
    sim = sim.drop(columns="Player").rename(columns={"Web_Name": "Player"})
    if not sim["Team"].isin(comp["Team"]).all():
        teams = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig").drop_duplicates("Team").set_index("Team")["Team_Short"]
        sim["Team"] = sim["Team"].map(teams)
    sim["DC"] = points_mu90(sim["Defcon_Mu90"], sim["Pos"]) * sim["xMins"] / 90 * sim.get("Likelihood", 1.0)
    dc = sim.groupby(["Player", "Team", "Round"], as_index=False)["DC"].sum()
    cols = ["xMins", "xMins_Raw", "Goals", "Assists", "BonusPts", "TotalPts"]
    # A fixture counts at FPL Review's chance of it being played that gameweek (§318); older snapshots have none.
    comp[cols] = comp[cols].mul(comp.get("Likelihood", 1.0), axis=0)
    o = comp.groupby(["Player", "Team", "Pos", "Round"], as_index=False)[cols].sum()
    o = o.merge(dc, on=["Player", "Team", "Round"], how="left").fillna({"DC": 0.0})
    cs = comp.drop_duplicates(["Team", "Round", "Opponent"]).groupby(["Team", "Round"], as_index=False)["CS_Prob_Team"].mean()
    return o, cs


def fixture_factors(o, cs):
    """Our rate in each round over our mean rate across the snapshot's rounds (1 where we forecast nothing)."""
    g = o.groupby(["Player", "Team"])
    # Per 90 for points too: our xMins fall over the horizon (FPL Review's far weeks), so a per-match ratio
    # would carry that decline into the first week's factor.
    for stat in ("Goals", "Assists", "BonusPts", "DC", "TotalPts"):
        mean_rate = g[stat].transform("sum") / g["xMins"].transform("sum")
        o[f"FX_{stat}"] = (o[stat] / o["xMins"] / mean_rate).where((o["xMins"] > 0) & (mean_rate > 0), 1.0)
    first5 = sorted(cs["Round"].unique())[:5]
    mean_cs = cs[cs["Round"].isin(first5)].groupby("Team")["CS_Prob_Team"].mean()
    cs["FX_CS"] = cs["CS_Prob_Team"] / cs["Team"].map(mean_cs)
    return o, cs


def with_solio(gameweeks):
    """The gameweeks that have a usable Solio capture; prints the ones skipped."""
    kept = []
    for gw in gameweeks:
        solio, status = solio_for_snapshot(snapshot_for(gw))
        if solio is None:
            print(f"GW{gw} skipped: no usable Solio data ({status.get('reasons')})")
        else:
            kept.append(gw)
    return kept


def build_rows(gameweeks, played, folder):
    players, sheets = outcomes(played, folder)
    rows, cs_rows, sources = [], [], {}
    for gw in gameweeks:
        snap = snapshot_for(gw)
        solio, status = solio_for_snapshot(snap)
        if solio is None:
            raise SystemExit(f"GW{gw}: no usable Solio data ({status.get('reasons')})")
        sources[gw] = {"snapshot": snap.name, "solio_from": "raw capture" if "raw capture" in " ".join(status.get("notes", [])) else "snapshot",
                       "captured_utc": status.get("capture", {}).get("captured_utc")}
        o, cs = fixture_factors(*our_rounds(snap))
        o, cs = o[o["Round"].isin(played)], cs[cs["Round"].isin(played)]
        s = solio[["Web_Name", "Team_Short", "FPL_ID", "Solio_Pts90", "Solio_Mins", "Solio_G90", "Solio_A90",
                   "Solio_Bon90", "Solio_DC90"]].rename(columns={"Web_Name": "Player", "Team_Short": "Team"})
        j = o.merge(s, on=["Player", "Team"], how="inner").merge(players, on=["FPL_ID", "Round"], how="inner")
        j["Origin"], j["K"] = gw, j["Round"] - gw + 1
        rows.append(j)
        team_cs = solio.groupby("Solio_Team_Short")["Solio_Team_CS"].first()
        c = cs.merge(sheets, on=["Team", "Round"], how="inner")
        c["Solio_CS"] = c["Team"].map(team_cs)
        c["Origin"], c["K"] = gw, c["Round"] - gw + 1
        cs_rows.append(c)
    return pd.concat(rows, ignore_index=True), pd.concat(cs_rows, ignore_index=True), sources


def scored_frames(j, c):
    """One long frame of (stat, version, cluster, group columns, outcome, ours, Solio) rows."""
    out = []
    base = j[["FPL_ID", "Pos", "Origin", "K"]].assign(
        Regular=(j["xMins"] >= REGULAR) & (j["Solio_Mins"] >= REGULAR))
    solio_pts = j["Solio_Pts90"] * j["Solio_Mins"] / 90
    for version, factor in (("solio_raw", 1.0), ("solio_fx", j["FX_TotalPts"])):
        out.append(base.assign(Stat="points", Version=version, Y=j["total_points"], Ours=j["TotalPts"], Solio=solio_pts * factor))
    out.append(base.assign(Stat="minutes", Version="solio_raw", Y=j["minutes"], Ours=j["xMins"], Solio=j["Solio_Mins"]))
    out.append(base.assign(Stat="minutes_raw_clock", Version="solio_raw", Y=j["minutes"], Ours=j["xMins_Raw"], Solio=j["Solio_Mins"]))
    played = (j["minutes"] > 0) & (j["xMins"] >= MIN_XMINS)
    for stat, (ours_col, solio_col, y_col, positions) in RATE_STATS.items():
        keep = played & j[solio_col].notna() & j["Pos"].isin(list(positions))
        d, b = j[keep], base[keep]
        ours = d[ours_col] / d["xMins"] * d["minutes"]
        for version, factor in (("solio_raw", 1.0), ("solio_fx", d[f"FX_{ours_col}"])):
            out.append(b.assign(Stat=stat, Version=version, Y=d[y_col], Ours=ours, Solio=d[solio_col] * factor * d["minutes"] / 90))
    cb = pd.DataFrame({"FPL_ID": c["Team"], "Pos": "team", "Origin": c["Origin"], "K": c["K"], "Regular": False})
    for version, solio in (("solio_raw", c["Solio_CS"]), ("solio_fx", (c["Solio_CS"] * c["FX_CS"]).clip(upper=CS_CAP))):
        out.append(cb.assign(Stat="clean_sheets", Version=version, Y=c["CS"], Ours=c["CS_Prob_Team"], Solio=solio))
    return pd.concat(out, ignore_index=True)


def score(d, rng):
    """MSE of each side, the difference with a cluster-bootstrap interval, and the blend weight on ours."""
    eo, es = d["Y"] - d["Ours"], d["Y"] - d["Solio"]
    parts = pd.DataFrame({"C": d["FPL_ID"].astype(str).values, "n": 1.0, "so": (eo ** 2).values, "ss": (es ** 2).values,
                          "a": (es * (d["Ours"] - d["Solio"])).values, "b": ((d["Ours"] - d["Solio"]) ** 2).values})
    sums = parts.groupby("C")[["n", "so", "ss", "a", "b"]].sum().to_numpy()
    counts = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=DRAWS)
    boot = counts @ sums
    diff = (boot[:, 1] - boot[:, 2]) / boot[:, 2] * 100
    weight = np.divide(boot[:, 3], boot[:, 4], out=np.full(DRAWS, np.nan), where=boot[:, 4] > 0)
    total = sums.sum(axis=0)
    return {"rows": int(total[0]), "clusters": len(sums), "mean_y": d["Y"].mean(), "mean_ours": d["Ours"].mean(),
            "mean_solio": d["Solio"].mean(), "mse_ours": total[1] / total[0], "mse_solio": total[2] / total[0],
            "diff_pct": (total[1] - total[2]) / total[2] * 100,
            "diff_lo": np.percentile(diff, 2.5), "diff_hi": np.percentile(diff, 97.5),
            "w_ours": total[3] / total[4] if total[4] > 0 else np.nan,
            "w_lo": np.nanpercentile(weight, 2.5), "w_hi": np.nanpercentile(weight, 97.5)}


def report(frame):
    rng = np.random.default_rng(SEED)
    results = []
    for horizon, sel in (("k1", frame["K"].eq(1)), ("all_k", frame["K"].ge(1))):
        f = frame[sel]
        for (stat, version), d in f.groupby(["Stat", "Version"], sort=False):
            groups = [("all", d), ("regulars", d[d["Regular"]])]
            groups += [(f"pos_{p}", d[d["Pos"].eq(p)]) for p in "GDMF"]
            for name, g in groups:
                if g["FPL_ID"].nunique() >= 20:
                    results.append({"Horizon": horizon, "Stat": stat, "Version": version, "Group": name, **score(g, rng)})
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=11)
    parser.add_argument("--last", type=int, default=15)
    parser.add_argument("--folder", required=True, help="output folder under data/validation/")
    args = parser.parse_args()
    folder = paths.VALIDATION / args.folder
    if (folder / "results.csv").is_file():
        raise SystemExit(f"{folder} already holds results: name a new --folder")
    weeks = list(range(args.first, args.last + 1))
    # A skipped week has no Solio forecast made in it, but earlier captures are still scored on its matches.
    j, c, sources = build_rows(with_solio(weeks), weeks, folder)
    frame = scored_frames(j, c)
    results = report(frame).round(4)
    folder.mkdir(parents=True, exist_ok=True)
    results.to_csv(folder / "results.csv", index=False, encoding="utf-8-sig")
    j.to_csv(folder / "player_rows.csv.gz", index=False, encoding="utf-8-sig")
    c.to_csv(folder / "clean_sheet_rows.csv", index=False, encoding="utf-8-sig")
    (folder / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print(json.dumps(sources, indent=1))
    show = ["Stat", "Version", "Group", "rows", "clusters", "mean_y", "mean_ours", "mean_solio", "mse_ours",
            "mse_solio", "diff_pct", "diff_lo", "diff_hi", "w_ours", "w_lo", "w_hi"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        for horizon in ("k1", "all_k"):
            print(f"\n{horizon} (diff = ours MSE v Solio's, %; below 0 = ours better; w = blend weight on ours)")
            print(results[results["Horizon"].eq(horizon)][show].to_string(index=False))


if __name__ == "__main__":
    main()
