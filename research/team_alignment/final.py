"""The final candidate: team-linked, role-aware, with entrant terms and the extra stats (1b_combined/protocol.md).

    python -u -X utf8 -m research.team_alignment.final
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import position_changes as pc
from research.team_alignment.confirm import groups
from research.team_alignment.role_arm import moved_rows
from research.team_alignment.teammates import FINAL

STATS = ["touches_box", "shots", "crosses", "corners", "kp", "final_third_passes"]


def pl_features(_=None):
    """Premier League features with the FotMob stats joined."""
    cb.EXTRA["kp"] = "kp"
    f = pd.read_parquet(al.OUT / "frame_ctx.parquet")
    s = pd.read_parquet(al.ROOT / "pl_page_stats.parquet").set_index("order")
    m = f.league.eq("premier_league") & f.Season.ge(2024)
    for c in STATS:
        new = f.order[m].map(s[c])
        if c in ("touches_box", "shots"):
            keep = f.Season[m].eq(2024)
            new = f.loc[m, c].where(keep, new)
        f.loc[m, c] = new
    tmp = al.OUT / "frame_final.parquet"
    f.to_parquet(tmp)
    old = pd.read_parquet
    pd.read_parquet = lambda p, *a, **k: old(tmp if str(p).endswith("frame_ctx.parquet") else p, *a, **k)
    try:
        return cb.features("premier_league")
    finally:
        pd.read_parquet = old


def matrix(f, t, x, r, c, names):
    """Columns of the final arm for one target."""
    use, n = x["use_t_" + c].to_numpy(), f.n_prior.to_numpy()
    s = 10 / (10 + n)
    return np.column_stack([ex.columns(f, t, x, c, names), *[r[f"g_{c}_{j}"].to_numpy() * use for j in range(5)],
                            al.forecasts(f, t, c, "L", None) * s, x[f"t_{c}_0"].to_numpy() * use * s])


def main():
    f, t, x = ex.load()
    with ProcessPoolExecutor(1) as pool:
        p = next(iter(pool.map(pl_features, [None])))
    x = pd.concat([x[~f.league.eq("premier_league")], p.reindex(columns=x.columns)]).sort_index()
    x.to_parquet(cb.OUT / "features_final.parquet")
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, S = (f.league + f.Player).to_numpy(), f.Season.to_numpy()
    prem = f.league.eq("premier_league").to_numpy()
    fit = al.mask(f, al.CHOOSE) & ~prem
    have = pd.read_parquet(al.OUT / "frame_final.parquet")
    mv = moved_rows(f)
    moved = np.zeros(len(f), bool)
    moved[mv.index] = True
    res, keep = {}, {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y, today = f["y_" + c].to_numpy(), f["p_" + c].to_numpy()
        arms = {}
        for lab, names in (("final", FINAL[c]), ("no extras", [])):
            X = matrix(f, t, x, r, c, names)
            arms[lab] = np.maximum(X @ ex.ridge(X[fit], y[fit]), 0)
        keep["final_" + c] = arms["final"]
        sets = {"LaLiga+Serie A": al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"}),
                "PL": prem & ((2023 if c == "n" else 2025) <= S) & have[STATS[0] if c == "n" else "corners"].notna().to_numpy()}
        for lab, m in sets.items():
            e = {k: (y - q) ** 2 for k, q in {**arms, "today": today}.items()}
            o = {"rows": int(m.sum()), "v today": [float(v) for v in al.boot(e["today"][m], e["final"][m], pl[m])],
                 "extras' share": [float(v) for v in al.boot(e["no extras"][m], e["final"][m], pl[m])],
                 "align today": al.alignment(f, t, c, today, m), "align final": al.alignment(f, t, c, arms["final"], m),
                 "level": [round(float(y[m].sum() / q[m].sum()), 3) for q in (today, arms["final"])],
                 "seasons": {int(s): round(100 * (e["final"][m & (s == S)].sum() / e["today"][m & (s == S)].sum() - 1), 2) for s in sorted(set(S[m]))},
                 "groups": {g: [float(v) for v in al.boot(e["today"][m & k], e["final"][m & k], pl[m & k])] for g, k in {**groups(f), "after a position change": moved}.items() if (m & k).any()}}
            res[f"{nm} {lab}"] = o
            print("\n", nm, lab)
            for k, v in o.items():
                print("   ", k, v)
    if "--save" in sys.argv:
        (cb.OUT / "final.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        pd.DataFrame(keep, index=f.index).to_parquet(cb.OUT / "final_forecasts.parquet")


if __name__ == "__main__":
    main()
