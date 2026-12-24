"""Current players' ratings under the final candidate beside today's: average opponent, neutral venue, a starter.

Appends one tiny-weight row per current player at his current club to the Premier League history, so the features are
exactly what the candidate would use for his next match. Writes preview_ratings.csv and team_sums.csv in the overnight
folder; nothing in data/current changes.

    python -u -X utf8 -m research.team_alignment.preview_ratings
"""
import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings import build_player_ratings as bpr
from research.team_alignment import alignment as al
from research.team_alignment import combined as cb
from research.team_alignment import extras as ex
from research.team_alignment import final, role_arm
from research.team_alignment import position_changes as pc
from research.team_alignment.deploy_check import DEPLOY

NEUTRAL = (0.8242783 + 0.6960530) / 2        # team forecast over attack x opponent defence: mean of home and away
TINY = 1e-6


def current_rows(f, t):
    """One row per current outfield player, and the matching team rows."""
    pc_now = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    pc_now = pc_now[pc_now.Pos.ne("G") & pc_now.Status.ne("u")]
    r = pd.read_csv(paths.current_file("player_goal_assist_ratings.csv"), encoding="utf-8-sig").rename(columns={"Player": "Web_Name"})
    s = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    c = s.groupby("Player").agg(g=("NPG", "sum"), x=("npxG", "sum"))
    conv = (c.g + bpr.SHRINKAGE_PRIOR) / (c.x + bpr.SHRINKAGE_PRIOR)
    d = pc_now.merge(r[["Web_Name", "Team", "NPG/90", "Assists/90"]], on=["Web_Name", "Team"], validate="one_to_one")
    d["conv"] = d.Player.map(conv).fillna(1.)
    tr = pd.read_csv(paths.current_file("team_ratings_current.csv"), encoding="utf-8-sig").set_index("Team")
    pl = f[f.league.eq("premier_league")]
    last = pl.groupby("Player").group.last()
    guess = {"D": "FB", "M": "CM", "F": "FW"}
    tl = t[t.league.eq("premier_league")].sort_values("order").iloc[-1]
    n0, o0 = int(f.tm.max()) + 1, int(pl.order.max()) + 1
    teams = {k: n0 + i for i, k in enumerate(sorted(d.Team.unique()))}
    tt = pd.DataFrame({"league": "premier_league", "Season": 2026, "Team": list(teams), "Venue": "Home", "T": [tr.Attack_Rating[k] * tr.Defense_Rating.mean() * NEUTRAL for k in teams], "opp": 1., "att": 1.,
                       "Y_n": 0., "Y_x": 0., "order": o0, **{c: tl[c] for c in ("k_n", "k_x", "lev_n", "lev_x")}}, index=list(teams.values()))
    n_seen = pl.groupby("Player").size()
    rows = pd.DataFrame({"league": "premier_league", "Season": 2026, "Team": d.Team, "Opponent": "-", "Venue": "Neutral", "match_id": "now", "order": o0 + np.arange(len(d)), "Player": d.Player, "name": d.Web_Name,
                         "group": d.Player.map(last).fillna(d.Pos.map(guess)), "Starter": True, "Minutes": 90 * TINY, "weight": TINY, "Opp_Factor": 1., "NPG_Rating_Pre": d["NPG/90"] / d.conv, "Assist_Rating_Pre": d["Assists/90"],
                         "y_n": 0., "y_x": 0., "npg": 0., "assists": 0., "tm": d.Team.map(teams), "n_prior": d.Player.map(n_seen).fillna(0).astype(int), "conv": d.conv, "Pos": d.Pos, "Price": d.Price})
    rows["p_n"], rows["p_x"] = rows.NPG_Rating_Pre * TINY, rows.Assist_Rating_Pre * TINY
    return rows, pd.concat([t, tt])


def main():
    f, t, x = ex.load()
    ff = pd.read_parquet(al.OUT / "frame_final.parquet") if (al.OUT / "frame_final.parquet").exists() else f
    now, t2 = current_rows(ff, t)
    now.index = np.arange(len(ff), len(ff) + len(now))
    f2 = pd.concat([ff, now])
    old = pd.read_parquet
    neutral = lambda v, h: 1. if v == "Neutral" else VC(v, h)      # noqa: E731
    VC = cb.venue_coefficient
    cb.venue_coefficient, cb.EXTRA["kp"] = neutral, "kp"
    pd.read_parquet = lambda p, *a, **k: f2.copy() if str(p).endswith("frame_ctx.parquet") else t2 if str(p).endswith("teams.parquet") else old(p, *a, **k)
    try:
        fx, rx = cb.features("premier_league"), role_arm.role_features("premier_league")
    finally:
        pd.read_parquet, cb.venue_coefficient = old, VC
    fin = cb.OUT / "features_final.parquet"
    x = pd.read_parquet(fin) if fin.exists() else x
    r = pd.read_parquet(pc.OUT / "role_features.parquet")
    fit = al.mask(f, al.CHOOSE) & ~f.league.eq("premier_league").to_numpy()
    q = now.loc[now.index]
    xn, rn = fx.loc[now.index].reindex(columns=x.columns), rx.loc[now.index]
    out = now[["name", "Player", "Pos", "Team", "Price", "group", "n_prior"]].copy()
    for c, col in (("n", "npg"), ("x", "ast")):
        X = final.matrix(f, t, x, r, c, DEPLOY[c])
        b = ex.ridge(X[fit], f["y_" + c].to_numpy()[fit])
        v = np.maximum(final.matrix(q, t2, xn, rn, c, DEPLOY[c]) @ b, 0) / TINY
        m = now.conv if c == "n" else 1.
        out[col + "_today"], out[col + "_new"] = now[("NPG" if c == "n" else "Assist") + "_Rating_Pre"] * m, v * m
        out[col + "_diff"] = out[col + "_new"] - out[col + "_today"]
    out.round(4).to_csv(al.ROOT / "preview_ratings.csv", index=False, encoding="utf-8-sig")
    # does each club's expected eleven add up to its team rating?
    last5 = ff[ff.league.eq("premier_league") & ff.Season.eq(2026)].sort_values("order")
    ids = last5.groupby("Team").tm.unique().map(lambda a: a[-5:])
    mins = pd.concat([last5[last5.tm.isin(v)].groupby("Player").weight.sum().div(5).rename("m").reset_index().assign(Team=k) for k, v in ids.items()])
    z = out.merge(mins, on=["Player", "Team"])
    g = z.assign(a=z.npg_today * z.m, b=z.npg_new * z.m).groupby("Team")[["a", "b"]].sum()
    g["team_forecast"] = t2.loc[now.tm.unique()].set_index("Team")["T"]
    g["today_over_team"], g["new_over_team"] = g.a / g.team_forecast, g.b / g.team_forecast
    g = g.sort_values("team_forecast", ascending=False)
    g.round(3).to_csv(al.ROOT / "team_sums.csv", encoding="utf-8-sig")
    print(g.round(2).to_string())
    print("spread of player sum / team forecast (SD): today", round(g.today_over_team.std(), 3), "new", round(g.new_over_team.std(), 3))
    reg = z[z.m > .5]
    for c in ("npg", "ast"):
        s = reg.sort_values(c + "_diff")
        print(pd.concat([s.head(8), s.tail(8)])[["name", "Team", "group", "n_prior", c + "_today", c + "_new", c + "_diff"]].round(3).to_string(index=False))
    print(out[["npg_today", "npg_new", "ast_today", "ast_new"]].corr(method="spearman").round(3).to_string(), out.isna().sum().sum(), "blanks")


if __name__ == "__main__":
    main()
