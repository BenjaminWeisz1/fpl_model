"""Step 7 of the defcon improvement series: everything recommended, scored once on 2026/27 against production.

Rates at the minutes played (every appearance), points on our own forecasts of GW10-17 with step 1's minutes, and Solio on
its captured weeks. Protocol: data/validation/defcon_series_20261227/protocol.md.

Run (after evaluate_series 6 and evaluate_minutes_mix, under a minute):
    python -u -X utf8 -m research.defcon.evaluate_together
"""
import json

import numpy as np
import pandas as pd

from fpl_model.league_rates import minute_bands
from research.defcon import defcon_yardstick as ys
from research.defcon import evaluate_series as ev
from research.defcon import series_frames as sf
from research.defcon.evaluate_minutes_mix import lookup_mix


def held_out(frames):
    """2026/27 appearances with production's 90-minute mean (`old`) and the new one (`new`)."""
    parts = []
    for pos in "DM":
        head = ev.Head(pos, frames)
        rows, old = head.means([ys.SEASON], cols=head.base_cols, w=1.0, beta=None)
        parts.append(rows.assign(old=old, new=head.means([ys.SEASON])[1]))
    return pd.concat(parts, ignore_index=True)


def on_frozen(rows):
    """Our GW10-17 forecast rows with new / old means carried from the held-out rows: the match's own, else his latest before it."""
    f = pd.read_csv(ys.OUT / "minutes_frozen_rows.csv.gz", encoding="utf-8-sig")
    f = f[f["Pos"].isin(["D", "M"])].copy()
    rounds = ys.fpl_era_matches()[[*ys.KEYS, "Round"]]
    r = rows.merge(rounds, on=ys.KEYS, how="left", validate="one_to_one")
    r["ratio"] = np.divide(r["new"], r["old"], out=np.ones(len(r)), where=r["old"].to_numpy() > 0)
    r = r[["Player", "Round", "ratio"]].dropna().sort_values("Round").drop_duplicates(["Player", "Round"], keep="last")
    f = f.rename(columns={"Round": "_r"}).assign(Round=f["GW"].astype(float))
    f = pd.merge_asof(f.sort_values("Round"), r.assign(Round=r["Round"].astype(float)), on="Round", by="Player")
    print(f"frozen rows without a 2026/27 appearance to take the ratio from: {int(f['ratio'].isna().sum())}, minutes played by them {f.loc[f['ratio'].isna(), 'Minutes'].sum():.0f}")
    return f.assign(new_mu=f["mu"] * f["ratio"].fillna(1.0)).reset_index(drop=True)


def line(rows, new, old, loss=ys.points_mse):
    a, b = loss(rows["Hit"], new), loss(rows["Hit"], old)
    return {"control": float(b.mean()), "change": ys.compare(rows, a, b)}


def main():
    rows = held_out(sf.load())
    out = {"rates_2026": {}}
    for name, m in (("D+M", slice(None)), ("D", rows["_pos"].eq("D")), ("M", rows["_pos"].eq("M"))):
        d = rows[m] if not isinstance(m, slice) else rows
        out["rates_2026"][name] = ev.show(f"rates 2026/27 {name}", d, ev.losses(d, d["new"].to_numpy()), ev.losses(d, d["old"].to_numpy()))
    f = on_frozen(rows)
    cameo = minute_bands()[1]
    thr = f["Threshold"]
    f["production"] = f["control"]
    f["minutes"] = f["L"]
    f["rates"] = ys.hit_chance(f["new_mu"], f["xMins"], thr)
    f["together"] = lookup_mix(f["new_mu"], f["xMins"], f["P1"], f["P60"], thr, cameo)
    out["points_frozen"] = {"scored": float(2 * f["Hit"].sum()), **{k: float(2 * f[k].sum()) for k in ("production", "minutes", "rates", "together")}}
    for name, (new, old) in {"minutes v production": ("minutes", "production"), "together v production": ("together", "production"),
                             "together v minutes": ("together", "minutes")}.items():
        out["points_frozen"][name] = {"all": line(f, f[new], f[old]), **{g: line(f[m], f[new][m], f[old][m]) for g, m in (
            ("D", f["Pos"].eq("D")), ("M", f["Pos"].eq("M")), ("arrivals", f["Arrival"]))}}
    s = f[f["Solio_DC90"].notna() & f["Minutes"].gt(0)].reset_index(drop=True)
    solio = ys.hit_chance(s["Solio_DC90"], s["Minutes"], s["Threshold"])
    solio_fx = ys.hit_chance(s["Solio_DC90"] * s["Fixture_Factor"].clip(0.5, 2), s["Minutes"], s["Threshold"])
    out["solio_at_minutes_played"] = {"weeks": sorted(map(int, s["GW"].unique())), "rows": len(s)}
    for name, mu in (("production", "mu"), ("new", "new_mu")):
        p = ys.hit_chance(s[mu], s["Minutes"], s["Threshold"])
        out["solio_at_minutes_played"][f"{name} v Solio"] = line(s, p, solio)
        out["solio_at_minutes_played"][f"{name} v Solio with our fixtures"] = line(s, p, solio_fx)
    (sf.OUT / "step7.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("points_frozen", "solio_at_minutes_played")}, indent=1))


if __name__ == "__main__":
    main()
