"""
Scores ours, Solio's and FPL Review's goal and assist forecasts for defenders against outcomes, with attacking
defenders as their own group (protocol in data/validation/attacking_defenders_20261216/protocol.md).

Three comparisons, each on the rows both sides forecast: ours v Solio (origins GW11-15), ours v FPL Review (the
GW10 and GW11 downloads) and all three (GW11 origin, our snapshot carrying the FPL Review download). Every side's
per-90 rate times the minutes played; targets goals, assists, xG and xA from FPL's event live data. Benchmark only
(§236).

Run:
    python -m research.solio.attacking_defenders
"""
import json
import shutil

import numpy as np
import pandas as pd
import requests

from fpl_model import paths
from fpl_model.solio.compare_solio import solio_for_snapshot

OUT = paths.ROOT / "data" / "validation" / "attacking_defenders_20261216"
OLD_RAW = paths.ROOT / "data" / "validation" / "solio_outcomes_20261215" / "raw"
SEASON = 2026
LAST = 15
DRAWS = 2000
SEED = 20261216
MIN_XMINS = 18
REGULAR_XMINS = 45
LIVE_URL = "https://fantasy.premierleague.com/api/event/{gw}/live/"
FPLR_SNAPSHOTS = {10: "20261105T122345_460118Z_GW10_pre_deadline_partall",
                  11: "20261110T092105_739240Z_GW11_pre_deadline_partall"}
TARGETS = {"goals": ("goals_scored", "G"), "assists": ("assists", "A"),
           "xG": ("expected_goals", "G"), "xA": ("expected_assists", "A")}


def live(gw):
    path = OUT / "raw" / f"live_gw{gw}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        if (OLD_RAW / path.name).is_file():
            shutil.copy2(OLD_RAW / path.name, path)
        else:
            resp = requests.get(LIVE_URL.format(gw=gw), timeout=30)
            resp.raise_for_status()
            path.write_text(resp.text, encoding="utf-8")
    rows = []
    for el in json.loads(path.read_text(encoding="utf-8"))["elements"]:
        s = el["stats"]
        rows.append({"FPL_ID": el["id"], "Round": gw, "minutes": s["minutes"], "goals_scored": s["goals_scored"],
                     "assists": s["assists"], "expected_goals": float(s["expected_goals"]),
                     "expected_assists": float(s["expected_assists"])})
    return pd.DataFrame(rows)


def ids():
    """(Web_Name, Team_Short) -> FPL id, from the cleaned Solio captures, which already carry our names."""
    frames = []
    for gw in range(11, LAST + 1):
        snap = sorted((paths.SNAPSHOTS / str(SEASON) / f"GW{gw}").glob("*_pre_deadline_partall"))[-1]
        s, _ = solio_for_snapshot(snap)
        if s is not None:
            frames.append(s[["Web_Name", "Team_Short", "FPL_ID"]])
    m = pd.concat(frames).drop_duplicates()
    assert not m.duplicated(["Web_Name", "Team_Short"]).any()
    return m.rename(columns={"Web_Name": "Player", "Team_Short": "Team"})


def ours(snap):
    """Our goals and assists per 90 per defender and round, and our fixture factor per round."""
    c = pd.read_csv(snap / "outputs" / "predicted_components.csv", encoding="utf-8-sig")
    c = c[c["Pos"].eq("D")].groupby(["Player", "Team", "Round"], as_index=False)[["xMins", "xMins_Raw", "Goals", "Assists"]].sum()
    g = c.groupby(["Player", "Team"])
    for stat, col in (("G", "Goals"), ("A", "Assists")):
        c[f"ours_{stat}90"] = (c[col] / c["xMins"] * 90).where(c["xMins"] > 0)
        mean = g[col].transform("sum") / g["xMins"].transform("sum") * 90
        c[f"fx_{stat}"] = (c[f"ours_{stat}90"] / mean).where(mean > 0, 1.0).fillna(1.0)
    c["mean_xmins"] = g["xMins"].transform("mean")
    return c


def fplreview(snap):
    fr = pd.read_csv(snap / "fplreview" / "fplreview_projections.csv", encoding="utf-8-sig")
    fr = fr.rename(columns={"Web_Name": "Player", "Team_Short": "Team"}).groupby(["Player", "Team", "Round"], as_index=False)[["Goals", "Assists"]].sum()
    return fr.rename(columns={"Goals": "fr_G", "Assists": "fr_A"})


def solio(snap):
    s, status = solio_for_snapshot(snap)
    if s is None:
        raise SystemExit(f"{snap.name}: no Solio data ({status.get('reasons')})")
    return s[["FPL_ID", "Solio_G90", "Solio_A90"]].rename(columns={"Solio_G90": "solio_G90", "Solio_A90": "solio_A90"})


def frame(origin, snap, sides, outcomes, idmap):
    o = ours(snap).merge(idmap, on=["Player", "Team"], how="inner")
    if "fplreview" in sides:
        o = o.merge(fplreview(snap), on=["Player", "Team", "Round"], how="inner")
        for stat in "GA":
            o[f"fplreview_{stat}90"] = (o[f"fr_{stat}"] / o["xMins_Raw"] * 90).where(o["xMins_Raw"] > 0)
    if "solio" in sides:
        o = o.merge(solio(snap), on="FPL_ID", how="inner")
        for stat in "GA":
            o[f"solio_fx_{stat}90"] = o[f"solio_{stat}90"] * o[f"fx_{stat}"]
    # Attacking quartile among regulars, by the compared sides' mean G+A per 90 over the snapshot's rounds.
    rate_sides = ["ours"] + [s for s in sides if s != "solio_fx"]
    o["ga90_mean"] = sum(o[f"{s}_G90"] + o[f"{s}_A90"] for s in rate_sides) / len(rate_sides)
    per_player = o.groupby("FPL_ID").agg(ga=("ga90_mean", "mean"), xm=("mean_xmins", "first"))
    reg = per_player[per_player["xm"] >= REGULAR_XMINS]
    cut = reg["ga"].quantile(0.75)
    o["Group"] = np.where(~o["FPL_ID"].isin(reg.index), "irregular",
                          np.where(o["FPL_ID"].map(per_player["ga"]) >= cut, "attacking", "other_regular"))
    o = o[o["Round"].between(origin, LAST)].merge(outcomes, on=["FPL_ID", "Round"], how="inner")
    o = o[(o["minutes"] > 0) & (o["xMins"] >= MIN_XMINS)].copy()
    o["Origin"] = origin
    return o


def score(d, a, b, y, rng):
    eo, es = d[y] - d[a], d[y] - d[b]
    parts = pd.DataFrame({"C": d["FPL_ID"].values, "n": 1.0, "y": d[y].values, "pa": d[a].values, "pb": d[b].values,
                          "sa": (eo ** 2).values, "sb": (es ** 2).values})
    sums = parts.groupby("C")[["n", "y", "pa", "pb", "sa", "sb"]].sum().to_numpy()
    counts = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=DRAWS)
    boot = counts @ sums
    diff = (boot[:, 4] - boot[:, 5]) / boot[:, 5] * 100
    cal_a, cal_b = boot[:, 1] / boot[:, 2], boot[:, 1] / boot[:, 3]
    t = sums.sum(axis=0)
    return {"rows": int(t[0]), "players": len(sums), "sum_y": round(t[1], 2), "y_over_A": t[1] / t[2],
            "A_lo": np.percentile(cal_a, 2.5), "A_hi": np.percentile(cal_a, 97.5), "y_over_B": t[1] / t[3],
            "B_lo": np.percentile(cal_b, 2.5), "B_hi": np.percentile(cal_b, 97.5),
            "mse_A": t[4] / t[0], "mse_B": t[5] / t[0], "diff_pct": (t[4] - t[5]) / t[5] * 100,
            "diff_lo": np.percentile(diff, 2.5), "diff_hi": np.percentile(diff, 97.5)}


def compare(name, rows, sides, rng):
    out = []
    for target, (y, stat) in TARGETS.items():
        d = rows.copy()
        for s in ["ours"] + sides:
            d[f"p_{s}"] = d[f"{s}_{stat}90"] * d["minutes"] / 90
        d = d.dropna(subset=[f"p_{s}" for s in ["ours"] + sides])
        for group in ("all", "attacking", "other_regular"):
            g = d if group == "all" else d[d["Group"].eq(group)]
            for s in sides:
                out.append({"Comparison": name, "Target": target, "Group": group, "A": "ours", "B": s,
                            **score(g, "p_ours", f"p_{s}", y, rng)})
    return out


def main():
    idmap = ids()
    outcomes = pd.concat([live(gw) for gw in range(10, LAST + 1)], ignore_index=True)
    rng = np.random.default_rng(SEED)
    results, kept = [], {}

    s_rows = []
    for origin in range(11, LAST + 1):
        snap = sorted((paths.SNAPSHOTS / str(SEASON) / f"GW{origin}").glob("*_pre_deadline_partall"))[-1]
        s_rows.append(frame(origin, snap, ["solio", "solio_fx"], outcomes, idmap))
    kept["solio"] = pd.concat(s_rows, ignore_index=True)
    results += compare("ours_v_solio GW11-15", kept["solio"], ["solio", "solio_fx"], rng)

    r_rows = [frame(o, paths.SNAPSHOTS / str(SEASON) / f"GW{o}" / n, ["fplreview"], outcomes, idmap) for o, n in FPLR_SNAPSHOTS.items()]
    kept["fplreview"] = pd.concat(r_rows, ignore_index=True)
    results += compare("ours_v_fplreview GW10-11", kept["fplreview"], ["fplreview"], rng)

    snap = paths.SNAPSHOTS / str(SEASON) / "GW11" / FPLR_SNAPSHOTS[11]
    kept["three"] = frame(11, snap, ["fplreview", "solio", "solio_fx"], outcomes, idmap)
    results += compare("three_way GW11", kept["three"], ["fplreview", "solio", "solio_fx"], rng)

    res = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
    for k, v in kept.items():
        v.to_csv(OUT / f"rows_{k}.csv", index=False, encoding="utf-8-sig")
    show = ["Comparison", "Target", "Group", "B", "rows", "players", "sum_y", "y_over_A", "A_lo", "A_hi", "y_over_B",
            "B_lo", "B_hi", "diff_pct", "diff_lo", "diff_hi"]
    with pd.option_context("display.width", 260, "display.max_rows", 500):
        print("y_over_A = outcome / ours, y_over_B = outcome / theirs (above 1 = under-predicted); "
              "diff = ours MSE v theirs, % (below 0 = ours better)")
        print(res[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
