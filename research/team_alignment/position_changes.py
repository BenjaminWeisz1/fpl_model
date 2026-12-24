"""Position changes: a case table for every Premier League change, and whether the combined forecast handles them better.

Protocol: data/validation/overnight_20261223/2_position_changes/protocol.md. Writes cases.csv (read by
position_workbook.py) and results.json there.

    python -u -X utf8 -m research.team_alignment.position_changes
"""
import json
from collections import Counter

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment import combined as cb

OUT = al.ROOT / "2_position_changes"
LINE = {"CB": "Centre-back", "FB": "Full-back", "CM": "Midfield", "AW": "Winger/AM", "FW": "Forward"}
RANK = {g: i for i, g in enumerate(cb.GROUPS)}
MIN_REF, RUN, SPAN, WIN = 15, 5, 38, 20


def find(g):
    """Return (index of the first start, old line, new line) for each change in one player's starts."""
    L, T, out, i, start = g.group.to_numpy(), g.Team.to_numpy(), [], MIN_REF, 0
    while i <= len(L) - RUN:
        ref = Counter(L[max(start, i - SPAN):i]).most_common(1)[0][0]
        win = L[i:i + RUN]
        if len(set(win)) == 1 and win[0] != ref and T[i - 1] == T[i]:
            out.append((i, ref, win[0]))
            start, i = i, i + RUN
        else:
            i += 1
    return out


def per90(d, col):
    return float(d[col].sum() / d.weight.sum())


def main():
    f, t = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet")
    late = f.league.eq("premier_league") & f.Season.ge(2025)       # shots and box touches from FotMob; the match table has none
    s = pd.read_parquet(al.ROOT / "pl_page_stats.parquet").set_index("order")
    for c in ("shots", "touches_box"):
        f.loc[late, c] = f.order[late].map(s[c])
    p = pd.read_parquet(cb.OUT / "finalist_forecasts.parquet")
    f["q_n"], f["q_x"] = p.core_n, p.core_x
    role = OUT / "role_forecasts.parquet"                 # written later by role_arm.py; adds columns to the case table
    role = pd.read_parquet(role) if role.exists() else pd.DataFrame({"role_n": f.q_n, "role_x": f.q_x})
    f["o_n"], f["o_x"] = role.role_n, role.role_x
    tm = f.tm.to_numpy()
    for c in "nx":
        f["team_" + c] = (t["k_" + c] * t["T"]).to_numpy()[tm] * f.weight
    s = f[f.Starter & f.position.notna()].sort_values(["league", "Player", "order"])
    cases, rows, ctrl = [], [], []
    for (lg, pl), g in s.groupby(["league", "Player"], sort=False):
        ch = find(g)
        at = [c[0] for c in ch]
        for j, (i, old, new) in enumerate(ch):
            stop = at[j + 1] if j + 1 < len(at) else len(g)
            b, a = g.iloc[max(at[j - 1] if j else 0, i - WIN):i], g.iloc[i:min(i + WIN, stop)]
            same = g.iloc[i:stop]
            rows += [(ix, len(cases), lg, old, new) for ix in g.index[i + RUN:min(i + RUN + WIN, stop)]]
            r = {"league": lg, "player": g.name.iat[0] if hasattr(g.name, "iat") else pl, "team": g.Team.iat[i], "season": int(g.Season.iat[i]),
                 "opponent_first": g.Opponent.iat[i], "old": old, "new": new, "old_pos": b.position.mode().iat[0], "new_pos": a.position.mode().iat[0],
                 "starts_before": len(b), "starts_after": len(a), "after_in_new": int((a.group == new).sum()),
                 "returned": bool(j + 1 < len(ch) and ch[j + 1][2] == old), "starts_until_return": at[j + 1] - i if j + 1 < len(at) and ch[j + 1][2] == old else None}
            for lab, d in (("before", b), ("after", a)):
                for k, col in (("npxg", "y_n"), ("xag", "y_x"), ("shots", "shots"), ("box", "touches_box"), ("goals", "npg"), ("assists", "assists")):
                    r[f"{k}_{lab}"] = per90(d, col) if d[col].notna().all() else np.nan
                r[f"team_{lab}"] = float(d["T"].mean())
                r[f"relnpxg_{lab}"] = float(d.y_n.sum() / d.team_n.sum())
                r[f"relxag_{lab}"] = float(d.y_x.sum() / d.team_x.sum())
                r[f"fc_npxg_{lab}"], r[f"fc_xag_{lab}"] = per90(d, "p_n"), per90(d, "p_x")
                r[f"role_npxg_{lab}"], r[f"role_xag_{lab}"] = per90(d, "o_n"), per90(d, "o_x")
                r[f"new_npxg_{lab}"], r[f"new_xag_{lab}"] = per90(d, "q_n"), per90(d, "q_x")
            for k, col in (("npxg", "npxg90"), ("xag", "xag90")):
                se = np.sqrt(b[col].var(ddof=1) / len(b) + a[col].var(ddof=1) / len(a))
                r[k + "_z"] = float((a[col].mean() - b[col].mean()) / se) if se > 0 else 0.
            for n in (0, 5, 10, 20):
                ok = i + n < stop
                r[f"rate_npxg_{n}"] = float(g.NPG_Rating_Pre.iat[i + n]) if ok else np.nan
                r[f"rate_xag_{n}"] = float(g.Assist_Rating_Pre.iat[i + n]) if ok else np.nan
            r["same_len"] = len(same)
            cases.append(r)
        if not ch and len(g) >= 40:
            for i in range(20, len(g) - 20, 20):          # non-movers: 20 starts before and after an arbitrary point
                b, a = g.iloc[i - 20:i], g.iloc[i:i + 20]
                if b.group.nunique() == 1 and (a.group == b.group.iat[0]).mean() > .9 and b.Team.iat[-1] == a.Team.iat[0]:
                    ctrl.append((lg, b.group.iat[0], *(float(d["y_" + c].sum() / d["team_" + c].sum()) for d in (b, a) for c in "nx")))
    c = pd.DataFrame(cases)
    c.to_csv(OUT / "cases_all_leagues.csv", index=False, encoding="utf-8-sig")
    k = pd.DataFrame(ctrl, columns=["league", "g", "bn", "bx", "an", "ax"])
    res = {"changes": c.groupby("league").size().to_dict(), "returned": float(c.returned.mean())}
    print(res, "controls", len(k))
    # average level by line and the average change, regression to the mean removed with the non-movers
    print("\nOutput relative to the team's forecast. expected = what non-movers with the same before-number did next")
    lines = s.groupby("group")[["y_n", "team_n", "y_x", "team_x"]].sum()
    lv = pd.DataFrame({"npxG": lines.y_n / lines.team_n, "xAG": lines.y_x / lines.team_x})
    print(lv.round(3).to_string())
    res["line_level"] = lv.round(4).to_dict()
    tab = []
    for (o, n), g in c[c.starts_after >= 5].groupby(["old", "new"]):
        z = {"old": LINE[o], "new": LINE[n], "changes": len(g)}
        for lab, col, b0, a0 in (("npxG", "relnpxg", "bn", "an"), ("xAG", "relxag", "bx", "ax")):
            kk = k[k.g == o]
            slope, icpt = np.polyfit(kk[b0], kk[a0], 1)
            exp = icpt + slope * g[col + "_before"]
            w = g.starts_after
            d = np.average(g[col + "_after"] - exp, weights=w)
            bs = [np.average((g[col + "_after"] - exp).to_numpy()[ix], weights=w.to_numpy()[ix]) for ix in np.random.default_rng(3).integers(0, len(g), (1000, len(g)))]
            z |= {f"{lab} before": np.average(g[col + "_before"], weights=w), f"{lab} expected": np.average(exp, weights=w), f"{lab} after": np.average(g[col + "_after"], weights=w),
                  f"{lab} change": d, f"{lab} lo": np.percentile(bs, 2.5), f"{lab} hi": np.percentile(bs, 97.5), f"{lab} line gap": lv.at[n, lab] - lv.at[o, lab]}
        tab.append(z)
    tab = pd.DataFrame(tab)
    tab.to_csv(OUT / "by_type.csv", index=False, encoding="utf-8-sig")
    print(tab[tab.changes >= 15].round(3).to_string(index=False))
    r = pd.DataFrame(rows, columns=["ix", "case", "league", "old", "new"]).drop_duplicates("ix").set_index("ix")
    d = f.loc[r.index].assign(old=r.old, new=r.new)
    d["fwd"] = d.new.map(RANK) > d.old.map(RANK)
    print("\nstarts 6-25 after a change: combined v today's forecast; actual / forecast")
    out = {}
    for lab, m in (("all leagues, 2018 on", np.ones(len(d), bool)), ("LaLiga+Serie A", d.league.isin(["laliga", "serie_a"])), ("PL 2023-26", d.league.eq("premier_league") & (d.Season >= 2023)),
                   ("moved forward", d.fwd), ("moved back", ~d.fwd)):
        q = d[np.asarray(m)]
        out[lab] = {}
        for nm, a in (("npxG", "n"), ("xAG", "x")):
            e0, e1 = (q["y_" + a] - q["p_" + a]) ** 2, (q["y_" + a] - q["q_" + a]) ** 2
            out[lab][nm] = {"rows": len(q), "change": [float(v) for v in al.boot(e0.to_numpy(), e1.to_numpy(), (q.league + q.Player).to_numpy())],
                            "today": round(float(q["y_" + a].sum() / q["p_" + a].sum()), 3), "combined": round(float(q["y_" + a].sum() / q["q_" + a].sum()), 3)}
            print(lab, nm, out[lab][nm])
    res["test"] = out
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
