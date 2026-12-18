"""
Real assists per Opta expected assist by match slot on other leagues' FotMob starts, next to the Premier League factors
production applies to forwards (x1.635) and centre-backs (x0.817) (§243-§244). (protocol:
data/validation/fotmob_xa_by_position_20261217/protocol.md; AGENDA "More match data", step 7b)

A description check, not a loop change: does Opta xA undercount forwards' assists and overcount centre-backs' in the
Bundesliga, LaLiga, Serie A and Ligue 1 too, and by how much? The Premier League factors are computed at run time
(`xag_source_scale.compute_assist_factors(..., "opta")`: Sofascore assists / Sofascore expected assists, 2022-2024 starts).

    python -m research.fotmob_history.xa_by_position size   # sizes (starts, xA) and the assist-definition check only
    python -m research.fotmob_history.xa_by_position test   # the ratios (once)
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings.xag_source_scale import CANON, compute_assist_factors
from research.fotmob_history.adapter import label_positions
from research.fotmob_history.build_match_table import OUT as TABLE_DIR

OUT = paths.VALIDATION / "fotmob_xa_by_position_20261217"
LEAGUES = ["bundesliga", "laliga", "serie_a", "ligue_1"]
SEASONS = (2020, 2025)
SLOTS = ["FW", "CB", "AM", "W", "WB", "DM", "WM", "CM", "FB"]
DRAWS, SEED = 2000, 20261217
KEY = ["Season", "Team", "Opponent", "Venue"]


def starts():
    """FotMob starts in the four leagues with their slot (production's FotMob slot map, CANON as §243)."""
    pm = pd.read_csv(TABLE_DIR / "player_matches.csv", encoding="utf-8-sig")
    pm = pm[pm.league.isin(LEAGUES) & pm.season.between(*SEASONS)]
    pm = label_positions(pm)
    s = pm[pm.starter & (pm.minutes > 0)].copy()
    s["Slot"] = s.position.map(CANON)
    s = s[s.Slot.isin(SLOTS)]
    s["player"] = s.league + ":" + s.player_id.astype(str)
    s["assists"] = s.assists.fillna(0)
    return s


def assist_definition_check():
    """FotMob assists v Sofascore's (the factors' assists) on the paired Premier League sample rows."""
    pairs = pd.read_csv(TABLE_DIR / "premier_league_pairs.csv", encoding="utf-8-sig").rename(columns={"ours": "Player"})
    sf = pd.read_csv(paths.current_file("sofascore_player_match_stats.csv"), encoding="utf-8-sig", low_memory=False,
                     usecols=KEY + ["Local_Player", "Sofascore_minutesPlayed", "Sofascore_goalAssist",
                                    "Sofascore_expectedAssists"]).rename(columns={"Local_Player": "Player"})
    sf = sf[sf.Sofascore_minutesPlayed.fillna(0) > 0].drop_duplicates(KEY + ["Player"])
    j = pairs.merge(sf, on=KEY + ["Player"])
    a_fm, a_sf = j.ast_fm.fillna(0), j.Sofascore_goalAssist.fillna(0)
    x = j.Sofascore_expectedAssists.notna()
    return {"rows": len(j), "seasons": sorted(int(v) for v in j.Season.unique()),
            "assists_fotmob": int(a_fm.sum()), "assists_sofascore": int(a_sf.sum()),
            "rows_differing": int((a_fm != a_sf).sum()),
            "xA_ratio_fotmob_over_sofascore": round(float(j.xA_fm[x].sum() / j.Sofascore_expectedAssists[x].sum()), 4)}


def ratio(s, by=None):
    """Assists / xA with a player-cluster interval, overall or per value of `by`."""
    def one(d):
        g = d.groupby("player")[["assists", "xA"]].sum()
        a, x = g.assists.to_numpy(), g.xA.to_numpy()
        idx = np.random.default_rng(SEED).integers(0, len(g), (DRAWS, len(g)))
        boot = a[idx].sum(1) / x[idx].sum(1)
        return {"starts": len(d), "players": len(g), "assists": int(a.sum()), "xA": round(float(x.sum()), 1),
                "ratio": round(float(a.sum() / x.sum()), 3),
                "ci": [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])]}
    if by is None:
        return one(s)
    return {str(k): one(g) for k, g in s.groupby(by)}


def size():
    OUT.mkdir(parents=True, exist_ok=True)
    s = starts()
    sizes = {lg: {slot: {"starts": int(len(g)), "players": int(g.player.nunique()), "xA": round(float(g.xA.sum()), 1)}
                  for slot, g in d.groupby("Slot")} for lg, d in s.groupby("league")}
    pooled = {slot: {"starts": int(len(g)), "players": int(g.player.nunique()), "xA": round(float(g.xA.sum()), 1)}
              for slot, g in s.groupby("Slot")}
    out = {"premier_league_factors": {k: round(v, 3) for k, v in
                                       compute_assist_factors(paths.CURRENT, "opta").items()},
           "assist_definition_check": assist_definition_check(), "pooled": pooled, "by_league": sizes}
    (OUT / "sizing.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


def test():
    if not (OUT / "protocol.md").exists():
        sys.exit("protocol.md missing: the test runs only after the protocol is frozen")
    if (OUT / "results.json").exists():
        sys.exit("results.json exists: the test has run; a rerun must be labelled and saved under another name")
    s = starts()
    pl = compute_assist_factors(paths.CURRENT, "opta")
    res = {"premier_league_factors": {k: round(v, 3) for k, v in pl.items()}, "pooled": ratio(s, "Slot"),
           "pooled_overall": ratio(s)}
    res["by_league"] = {lg: ratio(d, "Slot") for lg, d in s.groupby("league")}
    res["by_season"] = {str(se): ratio(d, "Slot") for se, d in s.groupby("season")}
    res["by_league_season_fw_cb"] = {f"{lg} {se}": ratio(d[d.Slot.isin(["FW", "CB"])], "Slot")
                                     for (lg, se), d in s.groupby(["league", "season"])}
    p = res["pooled"]
    fw, cb = p["FW"], p["CB"]
    res["checks"] = {
        "FW_above_1": bool(fw["ci"][0] > 1),
        "FW_every_league_above_1": all(res["by_league"][lg]["FW"]["ratio"] > 1 for lg in LEAGUES),
        "FW_size_within_15pct": bool(abs(fw["ratio"] / pl["FW"] - 1) <= 0.15),
        "CB_below_1": bool(cb["ci"][1] < 1),
        "CB_every_league_below_1": all(res["by_league"][lg]["CB"]["ratio"] < 1 for lg in LEAGUES),
        "CB_size_within_15pct": bool(abs(cb["ratio"] / pl["CB"] - 1) <= 0.15),
    }
    res["direction_replicates"] = all(res["checks"][k] for k in ("FW_above_1", "FW_every_league_above_1",
                                                                  "CB_below_1", "CB_every_league_below_1"))
    res["size_replicates"] = res["checks"]["FW_size_within_15pct"] and res["checks"]["CB_size_within_15pct"]
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("premier_league_factors", "pooled", "pooled_overall", "checks")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["size", "test"])
    {"size": size, "test": test}[ap.parse_args().mode]()
