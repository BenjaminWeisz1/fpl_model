"""Opponent weakness by position, opponent style, missing defenders and short-term form (5_report_rest/protocol.md).

    python -u -X utf8 -m research.team_alignment.report_rest
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import extras as ex
from research.team_alignment import position_changes as pc
from research.team_alignment.teammates import FINAL

OUT = al.ROOT / "5_report_rest"
FITL, TESTL = ["bundesliga", "ligue_1"], ["laliga", "serie_a"]


def decayed(df, key, cols, decay):
    """Pre-match decayed sums of cols per key, rows in time order."""
    out, st = np.zeros((len(df), len(cols))), {}
    v = df[cols].to_numpy(float)
    for i, k in enumerate(zip(*(df[c] for c in key), strict=True)):
        s = st.get(k, np.zeros(len(cols)))
        out[i] = s
        st[k] = s * decay + v[i]
    return out


def main():
    f, t, x = ex.load()
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    pl, S = (f.league + f.Player).to_numpy(), f.Season.to_numpy()
    fit, test = f.league.isin(FITL).to_numpy() & (S >= 2021), f.league.isin(TESTL).to_numpy() & (S >= 2021)
    res, base = {}, {}
    for nm, c in (("npxG", "n"), ("xAG", "x")):
        y, use = f["y_" + c].to_numpy(), x["use_t_" + c].to_numpy()
        X = np.column_stack([ex.columns(f, t, x, c, FINAL[c]), *[r[f"g_{c}_{j}"].to_numpy() * use for j in range(5)]])
        q = base[c] = np.maximum(X @ ex.ridge(X[fit], y[fit]), 1e-6)
        # O1
        d = f.assign(q=q).groupby(["league", "order", "Opponent", "tm", "group"], sort=False)[["y_" + c, "q"]].sum().reset_index()
        d = d.groupby(["league", "tm", "Opponent", "group"], sort=False).agg(y=("y_" + c, "sum"), q=("q", "sum"), o=("order", "min")).reset_index().sort_values(["league", "o"])
        g = decayed(d, ["league", "Opponent", "group"], ["y", "q"], .98)
        tot = d.groupby(["league", "tm", "Opponent"], sort=False).agg(y=("y", "sum"), q=("q", "sum"), o=("o", "min")).reset_index().sort_values(["league", "o"])
        a = decayed(tot, ["league", "Opponent"], ["y", "q"], .98)
        tot["ratio"] = (a[:, 0] + 5) / (a[:, 1] + 5)
        d["all"] = d.tm.map(tot.set_index("tm").ratio)
        d["z"] = np.log((g[:, 0] + 5 * d["all"]) / (g[:, 1] + 5) / d["all"])
        z = f[["tm", "group"]].merge(d[["tm", "group", "z"]], on=["tm", "group"], how="left").z.to_numpy()
        s3 = f.assign(e=y - q)
        l3 = np.nan_to_num(s3.groupby(["league", "Player"]).apply(lambda v: (v.e.shift(1).rolling(3, min_periods=1).sum() / v.weight.shift(1).rolling(3, min_periods=1).sum().clip(lower=.5)), include_groups=False).reset_index(level=[0, 1], drop=True).reindex(f.index).to_numpy())
        for lab, extra in (("O1 position weakness", q * z), ("H last three matches", l3 * f.weight.to_numpy())):
            Z = np.column_stack([q, extra])
            b = np.linalg.lstsq(Z[fit], y[fit], rcond=None)[0]
            b0 = (q[fit] @ y[fit]) / (q[fit] @ q[fit])
            res[f"{nm} {lab}"] = {"weight": round(float(b[1]), 3), "change": [float(v) for v in al.boot(((y - b0 * q) ** 2)[test], ((y - Z @ b) ** 2)[test], pl[test])]}
            print(nm, lab, res[f"{nm} {lab}"])
    # team level
    f["q"] = base["n"]
    m = f.groupby("tm").agg(league=("league", "first"), Season=("Season", "first"), Team=("Team", "first"), Opponent=("Opponent", "first"), match=("match_id", "first"),
                            order=("order", "min"), y=("y_n", "sum"), q=("q", "sum"), T=("T", "first"), cr=("crosses", "sum"), box=("touches_box", "sum"), f3=("final_third_passes", "sum")).reset_index()
    m = m[m.league.isin(FITL + TESTL)].sort_values(["league", "order"]).reset_index(drop=True)
    kt = t["k_n"] * t["T"]
    m["fc"] = m.tm.map(kt)
    back = f[f.Starter & f.group.isin(["CB", "FB"])].groupby("tm").Player.agg(set).to_dict()
    tm_of = {(a, b): c for a, b, c in zip(m.match, m.Team, m.tm, strict=True)}
    miss, hist = {}, {}
    for r_ in m.itertuples():
        k = (r_.league, r_.Season, r_.Team)
        h = hist.setdefault(k, [])
        if len(h) >= 6:
            c = pd.Series([p for s in h[-6:] for p in s]).value_counts()
            usual = set(c[c >= 4].index)
            miss[r_.tm] = len(usual - back.get(r_.tm, set()))
        h.append(back.get(r_.tm, set()))
    m["missing"] = [miss.get(tm_of.get((a, b)), np.nan) for a, b in zip(m.match, m.Opponent, strict=True)]
    sty = ["cr", "box", "f3"]
    lm = m.groupby(["league", "Season"])[["y", *sty]].transform("mean")
    for s in ["y", *sty]:
        m[s + "_r"] = m[s] / lm[s]
    for side, key in (("own", ["league", "Team"]), ("opp", ["league", "Opponent"])):
        a = decayed(m, key, ["y_r", *[s + "_r" for s in sty]], .95)
        for i, s in enumerate(sty, 1):
            m[f"{side}_{s}"] = np.log((a[:, i] + 5) / (a[:, 0] + 5))
    m = m[m.Season >= 2021]
    fi, te = m.league.isin(FITL).to_numpy(), m.league.isin(TESTL).to_numpy()
    y, fc = m.y.to_numpy(), m.fc.to_numpy()
    cl = (m.league + m.Season.astype(str) + m.Team).to_numpy()
    b0 = (fc[fi] @ y[fi]) / (fc[fi] @ fc[fi])
    for lab, cols in (("O2 style interactions", [fc * m["opp_" + s] * v for s in sty for v in (1., m["own_" + s])]), ("O2 opponent style alone", [fc * m["opp_" + s] for s in sty]), ("D missing defenders", [fc * m.missing.fillna(0)])):
        Z = np.column_stack([fc, *cols])
        ok = m.missing.notna().to_numpy() if lab[0] == "D" else np.ones(len(m), bool)
        b = ex.ridge(Z[fi & ok], y[fi & ok])
        k = te & ok
        base0 = (fc[fi & ok] @ y[fi & ok]) / (fc[fi & ok] @ fc[fi & ok])
        res["team " + lab] = {"weights": b.round(3).tolist(), "change": [float(v) for v in al.boot(((y - base0 * fc) ** 2)[k], ((y - Z @ b) ** 2)[k], cl[k])]}
        print(lab, res["team " + lab])
    dd = m[m.missing.notna()]
    tab = dd.groupby(dd.missing.clip(upper=3)).agg(n=("y", "size"), y=("y", "sum"), fc=("fc", "sum"))
    tab["ratio"] = tab.y / tab.fc
    print(tab.round(3).to_string())
    res["missing_table"] = tab.ratio.to_dict()
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
