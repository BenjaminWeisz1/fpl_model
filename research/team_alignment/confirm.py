"""The one confirming look at the frozen finalists (1b_combined/protocol.md).

    python -u -X utf8 -m research.team_alignment.confirm
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment.teammates import FINAL


def groups(f):
    """Position, stage and season splits."""
    out = {g: f.group.eq(g).to_numpy() for g in cb.GROUPS}
    out |= {"under 20 apps": (f.n_prior < 20).to_numpy(), "20-75": f.n_prior.between(20, 75).to_numpy(), "76+": (f.n_prior > 75).to_numpy()}
    q = f.groupby(["league", "Season"])["T"].rank(pct=True)
    return out | {"weak-team third": (q < 1 / 3).to_numpy(), "strong-team third": (q > 2 / 3).to_numpy()}


def pval(e0, e1, pl):
    """One-sided bootstrap p for the change being below 0."""
    d = pd.DataFrame({"a": e0, "b": e1, "p": pl}).groupby("p").sum().to_numpy()
    s = np.random.default_rng(7).multinomial(len(d), np.ones(len(d)) / len(d), size=4000) @ d
    return float((s[:, 1] >= s[:, 0]).mean())


def main():
    f, t, x = ex.load()
    pl = (f.league + f.Player).to_numpy()
    ch = al.mask(f, al.CHOOSE)
    choose_ex = ch & ~f.league.eq("premier_league").to_numpy()
    two = al.mask(f, {k: v for k, v in al.CONFIRM.items() if k != "premier_league"})
    prem = al.mask(f, {"premier_league": al.CONFIRM["premier_league"]})
    res, preds = {}, {}
    for name, c in (("npxG", "n"), ("xAG", "x")):
        y, p, lev = f["y_" + c].to_numpy(), f["p_" + c].to_numpy(), al.forecasts(f, t, c, "L", None)
        for fin, names, tr, sets in (("core", [], ch, (("LaLiga+Serie A", two), ("PL 2023-26", prem))),
                                     ("extra", FINAL[c], choose_ex, (("LaLiga+Serie A", two),))):
            X = ex.columns(f, t, x, c, names)
            q = np.maximum(X @ ex.ridge(X[tr], y[tr]), 0)
            preds[f"{fin}_{c}"] = q
            for lab, m in sets:
                e0, e1, eL = ((y - p) ** 2)[m], ((y - q) ** 2)[m], ((y - lev) ** 2)[m]
                r = {"rows": int(m.sum()), "v_today": [float(v) for v in al.boot(e0, e1, pl[m])], "v_level": [float(v) for v in al.boot(eL, e1, pl[m])],
                     "p": pval(e0, e1, pl[m]), "align_today": al.alignment(f, t, c, p, m), "align_new": al.alignment(f, t, c, q, m),
                     "level": [round(float(y[m].sum() / p[m].sum()), 3), round(float(y[m].sum() / q[m].sum()), 3)]}
                s = f.Season.to_numpy()
                r["seasons"] = {f"{lg[:6]} {yr}": round(100 * (((y - q) ** 2)[k].sum() / ((y - p) ** 2)[k].sum() - 1), 2)
                                for lg in al.CONFIRM for yr in range(2021, 2027) if (k := m & f.league.eq(lg).to_numpy() & (s == yr)).any()}
                r["groups"] = {g: [float(v) for v in al.boot(((y - p) ** 2)[m & k], ((y - q) ** 2)[m & k], pl[m & k])] for g, k in groups(f).items()}
                res[f"{name} {fin} {lab}"] = r
                print(f"\n{name} {fin} | {lab}")
                for k, v in r.items():
                    print("   ", k, v)
    for lab in ("LaLiga+Serie A", "PL 2023-26"):
        ps = sorted((v["p"], k) for k, v in res.items() if k.endswith(lab))
        run = 0.
        for i, (pv, k) in enumerate(ps):
            run = max(run, min(1, pv * (len(ps) - i)))
            r = res[k]
            r["holm"] = run
            r["gap_halved"] = abs(r["align_new"]["gap"]) <= .5 * abs(r["align_today"]["gap"])
            r["passes_user_rule"] = r["gap_halved"] and r["v_today"][2] < .1
            print(k, "Holm p", run, "gap halved", r["gap_halved"], "passes", r["passes_user_rule"])
    (cb.OUT / "confirm.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(preds, index=f.index).to_parquet(cb.OUT / "finalist_forecasts.parquet")


if __name__ == "__main__":
    main()
