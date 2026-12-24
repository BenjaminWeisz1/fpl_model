"""The remaining FotMob stats on top of the final candidate (6_other/protocol.md, H2).

    python -u -X utf8 -m research.team_alignment.more_stats
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import final
from research.team_alignment import position_changes as pc
from research.team_alignment.teammates import FINAL

OUT = al.ROOT / "6_other"
NEW = {"tch": "touches", "pas": "passes", "lb": "line_breaking", "drb": "dribbles", "bm": "big_missed", "fld": "fouled", "hc": "headed_clear"}
OLD = ["xgot", "bigc"]


def one(lg):
    """Streams of the new stats for one league."""
    keep, read = dict(cb.EXTRA), pd.read_parquet
    s = pd.read_parquet(al.ROOT / "page_stats.parquet", columns=["match_id", "player_id", "passes", "fouled"])
    key = s.match_id.astype(str) + "_fm" + s.player_id.astype(str)

    def patched(p, *a, **k):
        d = read(p, *a, **k)
        if str(p).endswith("frame_ctx.parquet"):
            kk = d.match_id + "_" + d.Player
            for c in ("passes", "fouled"):
                d[c] = kk.map(pd.Series(s[c].to_numpy(), index=key))
            have = d.groupby(["league", "Season"]).line_breaking.transform("mean") > .05       # not recorded in older seasons
            d["line_breaking"] = d.line_breaking.astype(float).where(have)
        return d

    cb.EXTRA.clear()
    cb.EXTRA.update(NEW)
    pd.read_parquet = patched
    try:
        out = cb.features(lg)
    finally:
        pd.read_parquet = read
        cb.EXTRA.clear()
        cb.EXTRA.update(keep)
    return out[[c for c in out.columns if c.startswith("e_")]]


def main():
    f, t, x = ex.load()
    lgs = ["bundesliga", "ligue_1", "laliga", "serie_a"]
    with ProcessPoolExecutor(3) as pool:
        z = pd.concat(pool.map(one, lgs)).reindex(f.index)
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, S = (f.league + f.Player).to_numpy(), f.Season.to_numpy()
    ch = al.mask(f, al.CHOOSE) & ~f.league.eq("premier_league").to_numpy()
    te = al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"})
    res, p = {}, {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y, use = f["y_" + c].to_numpy(), x["use_t_" + c].to_numpy()
        X0 = final.matrix(f, t, x, r, c, FINAL[c])
        q0 = ex.walk(f, X0, y, ch)
        k = ~np.isnan(q0)
        for e in [*NEW, *OLD]:
            src = z if e in NEW else x
            X = np.column_stack([X0, *[src[f"e_{e}_{j}"].fillna(0).to_numpy() * use for j in (0, 2, 3)]])
            d = pd.DataFrame({"a": ((y - q0) ** 2)[k], "b": ((y - ex.walk(f, X, y, ch)) ** 2)[k], "p": pl[k]})
            v = [round(float(u), 3) for u in al.boot(d.a, d.b, d.p)]
            g = d.groupby("p").sum()
            w = np.random.default_rng(1).multinomial(len(g), np.ones(len(g)) / len(g), size=4000) @ (g.b - g.a).to_numpy()
            p[f"{nm} {e}"] = float((w >= 0).mean())
            res[f"{nm} {e}"] = {"choosing": v, "X": X}
            print(nm, NEW.get(e, e), v, "p", p[f"{nm} {e}"], flush=True)
    ordered, run = sorted(p, key=p.get), 0.
    for i, k in enumerate(ordered):
        run = max(run, min(1., p[k] * (len(ordered) - i)))
        res[k]["holm"] = run
        X, (nm, e) = res[k].pop("X"), k.split()
        if run < .05 and res[k]["choosing"][2] < 0:
            c = "n" if nm == "npxG" else "x"
            y, X0 = f["y_" + c].to_numpy(), final.matrix(f, t, x, r, c, FINAL[c])
            a, b = X0[te] @ ex.ridge(X0[ch], y[ch]), X[te] @ ex.ridge(X[ch], y[ch])
            res[k]["LaLiga+Serie A"] = [round(float(u), 3) for u in al.boot((y[te] - a) ** 2, (y[te] - b) ** 2, pl[te])]
            print("CONFIRM", nm, e, "Holm", run, res[k]["LaLiga+Serie A"])
    (OUT / "more_stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
