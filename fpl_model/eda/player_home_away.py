"""EDA charts: home/away bias of the leading midfielders and forwards in non-penalty xGI per 90.

Players: the top 30 midfielders and top 20 forwards by predicted goal involvement over the next five gameweeks
(simulation_features.csv: NPG90_scaled and Ast90_scaled x xMins / 90, plus expected penalty goals from
penalty_predictions.csv, as the next-gameweek goal-involvement chart computes it), among those with at least
MIN_MINUTES at home and away. Players short of that are named in the footer.

Metric, over Premier League matches from 2025/26 (FPL_API rows of player_match_stats.csv), home and away
separately: npxGI/90 = 90 x sum(npxG + xA) / sum(minutes), every appearance counted.
- Red cards: npxG and xA x the player-match factors of `fpl_model/player_ratings/red_card_player_factors.py`
  (red_card_player_factors.csv, the factors the goal/assist model applies; the same 0.8x / 1.2x rule as the team
  data). Rows without a factor (no red card in the match) take 1.
- Fixtures: each match's npxG + xA x (that season's mean pre-match opponent Defense_Rating / this opponent's
  pre-match Defense_Rating), from team_ratings_history.csv. Pre-match rather than current ratings because the
  window spans two seasons and includes teams no longer in the league. The home advantage is left in.
Faint lines: the shown players' pooled home and away npxGI/90.

Draws images/home_away/player_mid_home_away.png and player_fwd_home_away.png with the dumbbell of
`home_away_bias.draw`. Exploratory; feeds no model.

Run locally:
    python -m fpl_model.eda.player_home_away
"""
import matplotlib.pyplot as plt
import pandas as pd

from fpl_model import league_rates, paths
from fpl_model.eda.home_away_bias import draw

FIRST_SEASON = 2025
HORIZON_GWS = 5
MIN_MINUTES = 270          # per venue: three full matches
GROUPS = (("M", 30, "Midfielders", "player_mid_home_away.png"), ("F", 20, "Forwards", "player_fwd_home_away.png"))
SOURCE = "Source: FPL / Opta xG and xA, FotMob red-card timings."


def predicted_gi(sim: pd.DataFrame, pens: pd.DataFrame) -> pd.DataFrame:
    """Predicted goals + assists (penalties included) per player over the next HORIZON_GWS forecast gameweeks."""
    s = sim[sim["GW"] <= HORIZON_GWS].copy()
    pen_long = pens.melt(id_vars="Player", value_vars=[f"PenGoals_GW{g}" for g in range(1, HORIZON_GWS + 1)
                                                       if f"PenGoals_GW{g}" in pens.columns],
                         var_name="GW", value_name="Pen")
    pen_long["GW"] = pen_long["GW"].str.replace("PenGoals_GW", "").astype(int)
    frac = s["xMins"] / 90 * s.get("Likelihood", 1.0)  # a fixture counts at its chance of being played (§318)
    s["GI"] = (s["NPG90_scaled"] + s["Ast90_scaled"]) * frac
    gi = s.groupby(["Player", "Web_Name", "Pos", "Team"], as_index=False)["GI"].sum()
    pen = pen_long.groupby("Player")["Pen"].sum()   # a double gameweek's penalties are in its one GW column
    gi["GI"] += gi["Player"].map(pen).fillna(0.0)
    return gi


def adjusted_rows(stats: pd.DataFrame, rc: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Player-match rows from FIRST_SEASON with red-card- and fixture-adjusted npxG + xA."""
    p = stats[(stats["Data_Source"] == "FPL_API") & (stats["Season"] >= FIRST_SEASON) & (stats["Minutes"] > 0)].copy()
    key = ["Season", "Player", "Team", "Opponent", "Venue"]
    f = p[key].merge(rc[key + ["Factor_npxG", "Factor_xAG"]].drop_duplicates(key), on=key, how="left")
    assert len(f) == len(p)
    p["xGI"] = (p["npxG"].fillna(0) * f["Factor_npxG"].fillna(1.0).to_numpy()
                + p["xAG"].fillna(0) * f["Factor_xAG"].fillna(1.0).to_numpy())

    h = hist[hist["Season"] >= FIRST_SEASON]
    opp = pd.concat([
        h[["Season", "Home", "Away", "Away_Defense_Rating"]].rename(
            columns={"Home": "Team", "Away": "Opponent", "Away_Defense_Rating": "Opp_Def"}).assign(Venue="Home"),
        h[["Season", "Away", "Home", "Home_Defense_Rating"]].rename(
            columns={"Away": "Team", "Home": "Opponent", "Home_Defense_Rating": "Opp_Def"}).assign(Venue="Away"),
    ])
    season_mean = opp.groupby("Season")["Opp_Def"].mean()
    n = len(p)
    p = p.merge(opp, on=["Season", "Team", "Opponent", "Venue"], how="left")
    assert len(p) == n, "duplicate fixtures in team_ratings_history.csv"
    if p["Opp_Def"].isna().any():
        bad = p.loc[p["Opp_Def"].isna(), ["Season", "Team", "Opponent", "Venue"]].drop_duplicates().head(3)
        raise ValueError(f"player rows without a rated fixture, e.g.\n{bad}")
    p["xGI_FA"] = p["xGI"] * p["Season"].map(season_mean) / p["Opp_Def"]
    return p


def table(rows: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Home and away npxGI/90 and minutes for each selected player (index: chart label)."""
    out = []
    for r in players.itertuples():
        g = rows[rows["Player"] == r.Player]
        rec = {"Label": f"{r.Web_Name} · {r.Team_Short}", "Player": r.Player, "GI": r.GI}
        for v, side in (("Home", "Home"), ("Away", "Away")):
            gv = g[g["Venue"] == v]
            mins = gv["Minutes"].sum()
            rec[f"{side}_Min"] = mins
            rec[f"{side}_xGI_Sum"] = gv["xGI_FA"].sum()
            rec[f"{side}_xGI90"] = 90 * gv["xGI_FA"].sum() / mins if mins else float("nan")
        out.append(rec)
    df = pd.DataFrame(out).set_index("Label")
    df["Minutes"] = [f"{int(h):,} / {int(a):,}" for h, a in zip(df["Home_Min"], df["Away_Min"])]
    return df


def main():
    season = league_rates.current_season()
    sim = pd.read_csv(paths.current_file("simulation_features.csv"), encoding="utf-8-sig")
    pens = pd.read_csv(paths.current_file("penalty_predictions.csv"), encoding="utf-8-sig")
    pc = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    stats = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    rc = pd.read_csv(paths.current_file("red_card_player_factors.csv"), encoding="utf-8-sig")
    hist = pd.read_csv(paths.current_file("team_ratings_history.csv"), encoding="utf-8-sig")

    gi = predicted_gi(sim, pens).merge(pc[["Player", "Team", "Team_Short"]], on=["Player", "Team"], how="left")
    rows = adjusted_rows(stats, rc, hist)
    dup = pc["Player"].duplicated(keep=False)
    if dup.any():   # history is keyed on the full name; a shared name would merge two players' matches
        clash = set(pc.loc[dup, "Player"]) & set(gi["Player"])
        if clash:
            raise ValueError(f"full names shared by two current players: {sorted(clash)}")

    out_dir = paths.IMAGES / "home_away"
    out_dir.mkdir(parents=True, exist_ok=True)
    first = f"{FIRST_SEASON}/{str(FIRST_SEASON + 1)[-2:]}"
    for pos, top, label, fname in GROUPS:
        ranked = gi[gi["Pos"] == pos].sort_values("GI", ascending=False)
        df = table(rows, ranked)
        enough = (df["Home_Min"] >= MIN_MINUTES) & (df["Away_Min"] >= MIN_MINUTES)
        shown = df[enough].head(top)
        cut = shown["GI"].min()
        skipped = [lab.split(" · ")[0] for lab in df[~enough & (df["GI"] >= cut)].index]
        avg_h = 90 * shown["Home_xGI_Sum"].sum() / shown["Home_Min"].sum()
        avg_a = 90 * shown["Away_xGI_Sum"].sum() / shown["Away_Min"].sum()
        footer = [
            "npxGI/90 = 90 × (npxG + xA) ÷ minutes, every appearance, home and away separately.",
            "Fixture-adjusted: each match × (season's average opponent defence rating ÷ this opponent's pre-match "
            "defence rating).",
            "Red-card adjusted: after a dismissal, a player's npxG and xA count 0.8× while their side has more "
            "players, 1.2× while it has fewer.",
            f"Players: top {top} {label.lower()} by predicted goals + assists (penalties included) over the next "
            f"{HORIZON_GWS} gameweeks, with {MIN_MINUTES}+ minutes both home and away.",
            f"Faint lines: these players' pooled averages, home {avg_h:.2f} and away {avg_a:.2f}. {SOURCE}",
        ]
        if skipped:
            footer.insert(4, f"Not shown, under {MIN_MINUTES} minutes home or away: {', '.join(skipped)}.")
        spec = dict(home="Home_xGI90", away="Away_xGI90", sign=1,
                    title=f"Home/away bias: {label.lower()}' npxGI per 90, fixture-adjusted, since {first}",
                    subtitle="Non-penalty xG + xA per 90 against an average opponent. Gap = home − away "
                             "(positive: more threatening at home).",
                    footer=footer, avg=(avg_h, avg_a), avg_labels=("home avg", "away avg"), even=None, step=0.1,
                    tick=lambda x: f"{x:.1f}", value=lambda v: f"{v:.2f}", gap_fmt="{:+.2f}", gap_head="GAP",
                    bold=0.15, extra="Minutes", extra_head="MINUTES H / A", extra_x=1.345, width=11.5, right=0.74)
        fig = draw(shown, spec)
        path = out_dir / fname
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  Saved {path.relative_to(paths.IMAGES.parent).as_posix()}  ({len(shown)} players; "
              f"skipped {len(skipped)}: {', '.join(skipped) or '-'}; season {season})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
