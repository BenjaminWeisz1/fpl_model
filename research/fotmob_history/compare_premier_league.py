"""
Checks FotMob's history pages against our own Premier League match rows (player_match_stats.csv) on the sampled
Premier League matches, before FotMob's other leagues are used for research (AGENDA "More match data", step 1).

Questions: is FotMob's npxG Opta's, as ours is (fbref to 2024, FPL from 2025)? Is FotMob's xA the FPL expected
assists of 2025 on, rather than fbref's xAG of earlier seasons (the scale break at 2025, §241)? Does an absent xA key
mean 0? Players are matched within each team's match by name tokens, then by equal minutes.

Run (after build_match_table):
    python -m research.fotmob_history.compare_premier_league
"""
import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_matches import norm, team_name
from research.fotmob_history.build_match_table import OUT

KEY = ["Season", "Team", "Opponent", "Venue"]


def match_players(fm, ours):
    """Pairs FotMob rows with ours inside one team's match: best name-token overlap, ties and blanks by minutes."""
    pairs, left = [], ours.copy()
    for _, r in fm.iterrows():
        toks = set(norm(r.player))
        score = left.Player.map(lambda n, toks=toks: len(toks & set(norm(n))))
        cand = left[score == score.max()] if len(left) and score.max() > 0 else left.iloc[0:0]
        if len(cand) != 1:
            cand = (cand if len(cand) else left)[(cand if len(cand) else left).Minutes == r.minutes]
        if len(cand) == 1:
            pairs.append((r.name, cand.index[0]))
            left = left.drop(cand.index[0])
    return pairs


def main():
    fm = pd.read_csv(OUT / "player_matches.csv", encoding="utf-8-sig")
    fm = fm[fm.league == "premier_league"].copy()
    fm["Team"], fm["Opponent"] = fm.team.map(team_name), fm.opponent.map(team_name)
    fm = fm.rename(columns={"season": "Season", "venue": "Venue"})
    pms = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    pms = pms[pms.Season.isin(fm.Season.unique()) & (pms.Minutes > 0)]
    rows, unmatched_teams = [], []
    for k, g in fm.groupby(KEY):
        ours = pms[(pms[KEY] == pd.Series(k, index=KEY)).all(axis=1)]
        if ours.empty:
            unmatched_teams.append(k)
            continue
        for i, j in match_players(g, ours):
            a, b = fm.loc[i], pms.loc[j]
            rows.append({**dict(zip(KEY, k, strict=True)), "fotmob": a.player, "ours": b.Player,
                         "era": b.Data_Source, "min_fm": a.minutes, "min_ours": b.Minutes,
                         "goals_fm": a.goals, "goals_ours": b.Goals, "ast_fm": a.assists, "ast_ours": b.Assists,
                         "npxG_fm": a.npxG, "npxG_ours": b.npxG, "xA_fm": a.xA, "xA_ours": b.xAG,
                         "xA_key": a.xA_key, "pk_fm": a.pk_att, "pk_ours": b.PKatt})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "premier_league_pairs.csv", index=False)
    print(f"FotMob PL rows {len(fm)}, paired {len(df)}, team-matches not in ours {len(unmatched_teams)} {unmatched_teams[:4]}")
    out = []
    for era, e in df.groupby("era"):
        line = {"era": era, "rows": len(e), "team_matches": e.groupby(KEY).ngroups,
                "minutes_equal": (e.min_fm == e.min_ours).mean(), "minutes_within_2": ((e.min_fm - e.min_ours).abs() <= 2).mean(),
                "goals_equal": (e.goals_fm == e.goals_ours).mean(), "assists_equal": (e.ast_fm == e.ast_ours).mean(),
                "pk_equal": (e.pk_fm == e.pk_ours).mean()}
        for t in ("npxG", "xA"):
            x, y = e[f"{t}_fm"], e[f"{t}_ours"].astype(float)
            line[f"{t}_fm_sum"], line[f"{t}_ours_sum"] = x.sum(), y.sum()
            line[f"{t}_ratio"] = x.sum() / y.sum()
            line[f"{t}_corr"] = np.corrcoef(x, y)[0, 1]
            line[f"{t}_mean_abs_diff"] = (x - y).abs().mean()
            line[f"{t}_within_0.02"] = ((x - y).abs() <= 0.02).mean()
        nk = e[~e.xA_key]
        line["no_key_rows"] = len(nk)
        line["no_key_ours_xA_max"] = nk.xA_ours.max()
        line["no_key_ours_xA_mean"] = nk.xA_ours.mean()
        out.append(line)
    res = pd.DataFrame(out).set_index("era").T
    res.to_csv(OUT / "premier_league_comparison.csv")
    pd.set_option("display.width", 160)
    print(res.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
