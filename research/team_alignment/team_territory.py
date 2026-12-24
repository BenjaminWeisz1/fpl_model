"""Do box touches add to the team forecast? (5_report_rest/protocol.md, follow-up T)

    python -u -X utf8 -m research.team_alignment.team_territory
"""
import json

import numpy as np
import pandas as pd

from research.team_alignment import alignment as al
from research.team_alignment.report_rest import OUT, decayed


def league_past_mean(m, col):
    """Mean of col over the league's previous 380 team-matches, so season counting changes wash out."""
    return m.groupby("league")[col].transform(lambda s: s.rolling(380, min_periods=40).mean().shift(2)).bfill()


def main():
    f, t = pd.read_parquet(al.OUT / "frame_ctx.parquet"), pd.read_parquet(al.OUT / "teams.parquet")
    m = f.groupby("tm").agg(league=("league", "first"), Season=("Season", "first"), Team=("Team", "first"), Opponent=("Opponent", "first"),
                            order=("order", "min"), y=("y_n", "sum"), g=("npg", "sum"), box=("touches_box", lambda s: s.sum(min_count=1))).reset_index()
    m = m[~(m.league.eq("premier_league") & (m.Season > 2024))].sort_values(["league", "order"]).reset_index(drop=True)
    assert m.box.notna().all()
    m["fc"] = m.tm.map(t["k_n"] * t["T"])
    # each match's touches and npxG relative to the league's recent level; earlier rows only
    m["b_r"], m["y_r"] = m.box / league_past_mean(m, "box"), m.y / league_past_mean(m, "y")
    res = {}
    for dec in (.95, .98):
        for side, key in (("own", ["league", "Team"]), ("opp", ["league", "Opponent"])):
            a = decayed(m, key, ["b_r", "y_r"], dec)
            m[side] = np.log((a[:, 0] + 5) / (a[:, 1] + 5))
        fit = (m.league.isin(["bundesliga", "ligue_1"]) & (m.Season >= 2021)).to_numpy()
        y, fc = m.y.to_numpy(), m.fc.to_numpy()
        Z = np.column_stack([fc, fc * m.own, fc * m.opp])
        b = np.linalg.lstsq(Z[fit], y[fit], rcond=None)[0]
        b0 = (fc[fit] @ y[fit]) / (fc[fit] @ fc[fit])
        q0, q = b0 * fc, np.maximum(Z @ b, .05)
        cl = (m.league + m.Season.astype(str) + m.Team).to_numpy()
        for lab, k in (("PL 2018-24", (m.league.eq("premier_league") & (m.Season >= 2018)).to_numpy()), ("LaLiga+Serie A", (m.league.isin(["laliga", "serie_a"]) & (m.Season >= 2021)).to_numpy())):
            c = m.g[k].sum()
            ll = lambda q: (q * c / q[k].sum() - m.g * np.log(q * c / q[k].sum()))[k].to_numpy()       # noqa: E731, B023
            d = ll(q) - ll(q0)
            g = pd.Series(d).groupby(cl[k]).sum().to_numpy()
            s = np.random.default_rng(5).multinomial(len(g), np.ones(len(g)) / len(g), size=2000) @ g / k.sum()
            r = {"weights": b.round(3).tolist(), "npxG_error": [float(v) for v in al.boot(((y - q0) ** 2)[k], ((y - q) ** 2)[k], cl[k])],
                 "goals_loglik_diff": [round(float(v), 5) for v in (d.mean(), *np.percentile(s, [2.5, 97.5]))],
                 "seasons": {int(z): round(100 * (((y - q) ** 2)[k & (m.Season == z)].sum() / ((y - q0) ** 2)[k & (m.Season == z)].sum() - 1), 2) for z in sorted(m.Season[k].unique())}}
            res[f"{lab} decay {dec}"] = r
            print(dec, lab, r)
    (OUT / "territory.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
