"""Values solver plans with autosubs and the vice-captain counted, by simulation (protocol in
data/validation/solver_cover_20261215/protocol.md, pre-registered 2026-12-15).

For each plan folder (plan_1.csv, verification.json, projection.csv) and each week: draws which players play 0
minutes (each player's chance, independent), scores the XI at points-when-playing (expected points / (1 - chance)),
applies FPL's autosubs (cover.simulate), doubles the captain, or the vice when the captain plays 0, subtracts 4 per
hit and weights weeks by TIME_DECAY. Run with the scaled chances (availability.py) and with FPL Review's own.

    python -X utf8 -m research.optimizer.evaluate_cover_plans <folder> [<folder> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.forecast_horizon import TIME_DECAY
from fpl_model.optimizer import availability, cover

SAMPLES = 20000
SEED = 7


def unscaled_chances(gws):
    b = pd.read_csv(paths.current_file("fplreview_minutes_breakdown.csv"), encoding="utf-8-sig")
    week = b.groupby(["ID", "Gameweek"])["P_Unused"].prod()
    return {(int(i), int(w)): float(v) for (i, w), v in week.items() if w in gws}


def chance(p0, projection, pid, w):
    if (pid, w) in p0:
        return p0[pid, w]
    return 1.0 if projection.loc[pid, f"{w}_xMins"] == 0 else 0.0


def week_value(week, projection, p0, w, rng):
    """Expected simulated points of one week of a plan (before hits), and the bench's share of it."""
    lineup = [(int(r.id), cover.POS_CODE[r.pos]) for r in week[week["lineup"] == 1].itertuples()]
    bench = [(int(r.id), cover.POS_CODE[r.pos]) for r in week[week["bench"] >= 0].sort_values("bench").itertuples()]
    captain = int(week.loc[week["captain"] == 1, "id"].item())
    vice = int(week.loc[week["vicecaptain"] == 1, "id"].item())
    triple = (week["chip"] == "TC").any()
    ids = [i for i, _ in lineup + bench]
    c = {i: chance(p0, projection, i, w) for i in ids}
    when_playing = {i: cover.points_if_playing(projection.loc[i, f"{w}_Pts"], c[i]) for i in ids}
    plays = {i: rng.random(SAMPLES) >= c[i] for i in ids}
    total = sum(plays[i] * when_playing[i] for i, _ in lineup)
    extra = (2 if triple else 1)
    total = total + extra * np.where(plays[captain], when_playing[captain], plays[vice] * when_playing[vice])
    bench_part = 0.0
    if bench:
        keeper = next(i for i, q in lineup if q == "G")
        on = cover.simulate(keeper, [x for x in lineup if x[1] != "G"], [bench[0][0], *bench[1:]], c, plays)
        bench_total = sum(on[:, k] * when_playing[i] for k, (i, _) in enumerate(bench))
        bench_part = float(bench_total.mean())
        total = total + bench_total
    return float(total.mean()), bench_part


def evaluate(folder, chances_by_name):
    picks = pd.read_csv(folder / "plan_1.csv")
    projection = pd.read_csv(folder / "projection.csv").set_index("ID")
    plan = json.loads((folder / "verification.json").read_text(encoding="utf-8"))["plans"]["1"]
    hits = {wk["gw"]: wk["hits"] for wk in plan["weeks"]}
    gws = sorted(picks["week"].unique())
    out = {"ft_end": plan["ft_end"], "moves": {wk["gw"]: {"in": wk["in"], "out": wk["out"]} for wk in plan["weeks"] if wk["in"]}}
    for name, p0 in chances_by_name.items():
        rng = np.random.default_rng(SEED)
        weeks = []
        for w in gws:
            value, bench_part = week_value(picks[picks["week"] == w], projection, p0, w, rng)
            weeks.append({"gw": int(w), "value": value, "bench": bench_part, "hits": hits[w],
                          "weight": TIME_DECAY ** (w - gws[0])})
        out[name] = {"decayed": sum(x["weight"] * (x["value"] - 4 * x["hits"]) for x in weeks),
                     "raw": sum(x["value"] - 4 * x["hits"] for x in weeks), "weeks": weeks}
    return out


def main():
    folders = [Path(a) for a in sys.argv[1:]]
    gws = sorted(pd.read_csv(folders[0] / "plan_1.csv")["week"].unique())
    scaled, _ = availability.zero_minute_probabilities(gws)
    chances = {"scaled": scaled, "fplreview": unscaled_chances(gws)}
    results = {str(f): evaluate(f, chances) for f in folders}
    for f, r in results.items():
        print(f"{f}: decayed scaled {r['scaled']['decayed']:.2f}, FPL Review {r['fplreview']['decayed']:.2f}; "
              f"raw scaled {r['scaled']['raw']:.2f}; FT end {r['ft_end']}")
        print("   week value (bench part), scaled: " + ", ".join(
            f"GW{x['gw']} {x['value']:.2f} ({x['bench']:.2f})" for x in r["scaled"]["weeks"]))
    out = folders[0].parent / "evaluation.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
