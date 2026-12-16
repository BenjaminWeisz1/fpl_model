"""Checks FPL Review's chance of playing 0 minutes against history, by horizon (protocol in
data/validation/fplreview_p0_calibration_20261215/protocol.md, pre-registered 2026-12-15).

Groups players by mean minutes over their last five fixtures before the origin, then compares FPL Review's mean
`P_Unused` for its GW16 capture (origin GW15) with the share of 0-minute fixtures k fixtures later in 2018-19 to
2024-25 (origins at team gameweeks 13-17, the same time of season).

Run:
    python -X utf8 -m research.optimizer.fplreview_p0_calibration
"""
import json

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.optimizer.availability import group_of, history_rows

OUT = paths.VALIDATION / "fplreview_p0_calibration_20261215"
SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
HORIZONS = range(1, 11)
POOLED = range(3, 11)
GROUPS = [("A", 85, 1e9), ("B", 70, 85), ("C", 55, 70), ("D", 35, 55)]  # as availability.GROUPS
DECISIVE = ["A", "B", "C"]
DRAWS = 2000
CURRENT_SEASON, ORIGIN_GW = 2026, 15


def fplreview_rows():
    """GW16 capture: one row per (player, horizon) with P_Unused, grouped by 2026 minutes before GW16."""
    b = pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv"), encoding="utf-8-sig")
    b = b.sort_values(["ID", "Gameweek", "Fixture"])
    b["k"] = b.groupby("ID").cumcount() + 1
    b = b[b["k"] <= max(HORIZONS)]
    players = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    ident = players.drop_duplicates(["Raw_Web_Name", "Team_Short"], keep=False)[["Raw_Web_Name", "Team_Short", "Player", "Team"]]
    b = b.merge(ident, left_on=["Name", "Team"], right_on=["Raw_Web_Name", "Team_Short"], how="left", suffixes=("", "_full"))
    results = pd.read_csv(paths.current_file("match_results.csv"), encoding="utf-8-sig", low_memory=False)
    fixtures = pd.read_csv(paths.current_file("fixtures.csv"), encoding="utf-8-sig")
    played = results[(results.Season == CURRENT_SEASON) & results.Home_Goals.notna()][["Home", "Away"]]
    for c in ("Home", "Away"):
        played[c] = played[c].str.strip()
        fixtures[c] = fixtures[c].str.strip()
    played = played.merge(fixtures[fixtures.Season == CURRENT_SEASON][["Home", "Away", "Round"]], on=["Home", "Away"], how="left")
    played = played[played.Round <= ORIGIN_GW]
    team_matches = pd.concat([
        played.rename(columns={"Home": "Team", "Away": "Opponent"}).assign(Venue="Home"),
        played.rename(columns={"Away": "Team", "Home": "Opponent"}).assign(Venue="Away")]).sort_values(["Team", "Round"])
    pms = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False,
                      usecols=["Season", "Player", "Team", "Opponent", "Venue", "Minutes"])
    pms = pms[pms.Season == CURRENT_SEASON].groupby(["Player", "Team", "Opponent", "Venue"])["Minutes"].sum()
    last5 = team_matches.groupby("Team").tail(5)
    profile = {}
    keys = b[["ID", "Player", "Team_full"]].drop_duplicates()
    for r in keys.itertuples():
        if pd.isna(r.Player):
            continue
        games = last5[last5.Team == r.Team_full]
        if len(games) < 5:
            continue
        mins = [pms.get((r.Player, r.Team_full, g.Opponent, g.Venue), 0) for g in games.itertuples()]
        profile[r.ID] = float(np.mean(mins))
    b["Mean5"] = b["ID"].map(profile)
    b["Group"] = b["Mean5"].map(lambda x: group_of(x) if pd.notna(x) else None)
    b["Keeper"] = b["Pos"].eq("GKP")
    unmatched = int(keys.Player.isna().sum())
    return b.dropna(subset=["Group"])[["ID", "Name", "Team", "k", "Group", "Keeper", "P_Unused", "Availability"]], unmatched


def bootstrap_ratio(fr, hist, rng):
    """Ratio of means (FPL Review / history) with a percentile interval; clusters: player (FR), player-season (history)."""
    f = fr.groupby("ID")["P_Unused"].agg(["sum", "count"]).to_numpy()
    h = hist.groupby(["Season", "Element"])["Zero"].agg(["sum", "count"]).to_numpy()
    ratios = []
    for _ in range(DRAWS):
        fs = f[rng.integers(0, len(f), len(f))].sum(axis=0)
        hs = h[rng.integers(0, len(h), len(h))].sum(axis=0)
        ratios.append((fs[0] / fs[1]) / (hs[0] / hs[1]))
    point = (f[:, 0].sum() / f[:, 1].sum()) / (h[:, 0].sum() / h[:, 1].sum())
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def verdict(results):
    ratios = {g: results[g] for g in DECISIVE}
    if all(0.8 <= r["ratio"] <= 1.25 for r in ratios.values()):
        return "use P_Unused as it is"
    off = [g for g, r in ratios.items() if not 0.8 <= r["ratio"] <= 1.25 and (r["lo"] > 1 or r["hi"] < 1)]
    if off:
        return f"rescale P_Unused to the historical curve for groups {off}"
    return "inconclusive on one capture: use as is, re-check with each weekly capture until 4 exist"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261215)
    hist = history_rows()
    fr, unmatched = fplreview_rows()
    hist.to_csv(OUT / "history_rows.csv.gz", index=False)
    fr.to_csv(OUT / "fplreview_rows.csv", index=False)
    report = {"history_rows": len(hist), "history_player_seasons": int(hist.groupby(["Season", "Element"]).ngroups),
              "fplreview_players": int(fr.ID.nunique()), "fplreview_unmatched_names": unmatched}

    def table(h, f):
        hk = h.groupby(["Group", "k"])["Zero"].agg(["mean", "size"]).rename(columns={"mean": "History", "size": "History_n"})
        fk = f.groupby(["Group", "k"])["P_Unused"].agg(["mean", "size"]).rename(columns={"mean": "FPLReview", "size": "FPLReview_n"})
        t = hk.join(fk, how="outer").reset_index()
        t["Ratio"] = t.FPLReview / t.History
        return t

    out_h, out_f = hist[~hist.Keeper], fr[~fr.Keeper]
    t = table(out_h, out_f)
    t.to_csv(OUT / "by_group_and_horizon.csv", index=False)
    print(t.round(3).to_string(index=False))

    def pooled(h, f, label):
        res = {}
        for g, _, _ in GROUPS:
            hh, ff = h[(h.Group == g) & h.k.isin(POOLED)], f[(f.Group == g) & f.k.isin(POOLED)]
            if hh.empty or ff.empty:
                continue
            ratio, lo, hi = bootstrap_ratio(ff, hh, rng)
            res[g] = {"history": round(hh.Zero.mean(), 4), "fplreview": round(ff.P_Unused.mean(), 4),
                      "ratio": round(ratio, 3), "lo": round(lo, 3), "hi": round(hi, 3),
                      "fplreview_players": int(ff.ID.nunique()), "history_player_seasons": int(hh.groupby(["Season", "Element"]).ngroups)}
        print(f"\n{label} (k = 3..10 pooled):")
        for g, r in res.items():
            print(f"  {g}: history {r['history']:.3f}  FPL Review {r['fplreview']:.3f}  ratio {r['ratio']:.2f} "
                  f"[{r['lo']:.2f}, {r['hi']:.2f}]  ({r['fplreview_players']} players; {r['history_player_seasons']} player-seasons)")
        return res

    main_res = pooled(out_h, out_f, "Outfield, all seasons (decisive)")
    report["decisive"] = main_res
    report["verdict"] = verdict(main_res)
    print("\nVerdict:", report["verdict"])
    report["sensitivity_no_2022_23"] = pooled(out_h[out_h.Season != "2022-23"], out_f, "Excluding 2022-23")
    report["sensitivity_2018_2021"] = pooled(out_h[out_h.Season.isin(SEASONS[:4])], out_f, "2018-19..2021-22")
    report["sensitivity_2022_2024"] = pooled(out_h[out_h.Season.isin(SEASONS[4:])], out_f, "2022-23..2024-25")
    report["keepers"] = pooled(hist[hist.Keeper], fr[fr.Keeper], "Keepers")
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
