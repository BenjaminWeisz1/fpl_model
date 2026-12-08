"""EDA charts: each team's home/away bias in red-card-adjusted non-penalty xG this season.

All three read NPxG_Adj from match_results.csv (current season). NPxG_Adj is the red-card-adjusted non-penalty xG
(`fpl_model/team_ratings/red_card_adjust.py`: after a red card the side with more players' shots count 0.8x, the
side with fewer 1.2x). Each draws a dumbbell per team (home dot, away dot) into images/home_away/, sorted by a gap
that is positive when the team is better at home, with the league's home and away averages for reference:

    npxg_share_home_away.png    npxG share = npxG for / (npxG for + npxG against), summed over home and over away
                                matches; gap = home - away (percentage points)
    npxg_attack_home_away.png   npxG for per match; gap = home - away
    npxg_defence_home_away.png  npxG against per match; gap = away - home (lower is better)

Each also has a fixture-adjusted twin (`*_fixture_adjusted.png`) that allows for opponent strength: each match's npxG
for x (mean Defense_Rating / opponent's Defense_Rating) and npxG against x (mean Attack_Rating / opponent's
Attack_Rating), using the current venue-neutral team ratings (team_ratings_current.csv; a higher Defense_Rating is a
weaker defence), then averaged over home and over away matches. The home advantage itself is left in: it is what the
charts show. Current rather than pre-match ratings: the best estimate of each opponent's strength, and one match
moves a rating little (alpha 0.045).

Exploratory; feeds no model.

Run locally:
    python -m fpl_model.eda.home_away_bias
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

from fpl_model import league_rates, paths  # noqa: E402

HOME_C, AWAY_C = "#257de0", "#f47230"          # categorical slots 1-2 (validated pair)
INK, INK_2, MUTED, GRID = "#191919", "#666666", "#8A8A8A", "#EEEEEE"
RED_CARD_LINE = ("Red-card adjusted: after a dismissal, shots by the side with more players count 0.8×, "
                 "by the side with fewer 1.2×.")
SOURCE = "Source: FPL / Opta xG, FotMob red-card timings."


def team_matches(matches: pd.DataFrame, season: int, ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match: venue, npxG for/against, raw and opponent-adjusted.

    Opponent adjustment (venue-neutral current ratings; a higher Defense_Rating is a weaker defence):
    npxG for x (mean Defense_Rating / opponent's Defense_Rating), npxG against x (mean Attack_Rating /
    opponent's Attack_Rating), so each value is what the team did against an average opponent.
    """
    m = matches[matches["Season"] == season]
    rows = [pd.DataFrame({"Team": m[t], "Opponent": m[o], "Venue": v, "For": m[f"{t}_NPxG_Adj"],
                          "Ag": m[f"{o}_NPxG_Adj"]})
            for t, o, v in (("Home", "Away", "H"), ("Away", "Home", "A"))]
    tm = pd.concat(rows, ignore_index=True)
    r = ratings.set_index("Team")
    missing = set(tm["Opponent"]) - set(r.index)
    if missing:
        raise ValueError(f"teams without a current rating: {sorted(missing)}")
    tm["Opp_Att"], tm["Opp_Def"] = tm["Opponent"].map(r["Attack_Rating"]), tm["Opponent"].map(r["Defense_Rating"])
    tm["For_FA"] = tm["For"] * r["Defense_Rating"].mean() / tm["Opp_Def"]
    tm["Ag_FA"] = tm["Ag"] * r["Attack_Rating"].mean() / tm["Opp_Att"]
    return tm


def table(tm: pd.DataFrame, adjusted: bool) -> pd.DataFrame:
    """One row per team: home and away npxG for/against per match and npxG shares (raw or opponent-adjusted)."""
    f, g = ("For_FA", "Ag_FA") if adjusted else ("For", "Ag")
    out = pd.DataFrame(index=sorted(tm["Team"].unique()))
    for v, side in (("H", "Home"), ("A", "Away")):
        per = tm[tm["Venue"] == v].groupby("Team")[[f, g]].mean()
        out[f"{side}_For90"], out[f"{side}_Ag90"] = per[f], per[g]
        out[f"{side}_Share"] = 100 * per[f] / (per[f] + per[g])
    return out


def specs(tm: pd.DataFrame, season: int, adjusted: bool) -> list:
    """The three charts: columns, gap direction, axis and wording (title, one-line subtitle, method footer)."""
    f, g = ("For_FA", "Ag_FA") if adjusted else ("For", "Ag")
    h, a = tm[tm["Venue"] == "H"], tm[tm["Venue"] == "A"]
    h_pm, a_pm = h[f].mean(), a[f].mean()        # home sides' and away sides' npxG per match
    h_ag, a_ag = h[g].mean(), a[g].mean()        # conceded (raw: h_ag == a_pm)
    share_home = 100 * h_pm / (h_pm + h_ag)
    share_away = 100 * a_pm / (a_pm + a_ag)
    tag = f"{season}/{str(season + 1)[-2:]}"
    kind = ", fixture-adjusted" if adjusted else ""
    suffix = "_fixture_adjusted" if adjusted else ""
    vs = " against an average opponent" if adjusted else ""
    tail = f"{len(h)} matches. {SOURCE}"
    ratings_line = "Ratings: current venue-neutral team ratings (80% npxG, 20% goals); a match's value is then "                    "averaged over home and over away matches."
    method = {
        "share": ["Fixture-adjusted: npxG for × (mean defence rating ÷ opponent's), npxG against × (mean attack "
                  "rating ÷ opponent's);", "share = adjusted for / (adjusted for + adjusted against), each averaged over home and over away "
                  "matches.", "Ratings: current venue-neutral team ratings (80% npxG, 20% goals)."]
        if adjusted else ["npxG share = npxG for / (npxG for + npxG against), summed over home and over away matches."],
        "attack": ["Fixture-adjusted: each match's npxG × (mean defence rating ÷ opponent's defence rating).",
                   ratings_line] if adjusted
        else ["npxG per match = non-penalty xG created ÷ matches, home and away separately."],
        "defence": ["Fixture-adjusted: each match's npxG conceded × (mean attack rating ÷ opponent's attack rating).",
                    ratings_line] if adjusted
        else ["npxG conceded per match = opponents' non-penalty xG ÷ matches, home and away separately."],
    }
    return [
        dict(file=f"npxg_share_home_away{suffix}.png", home="Home_Share", away="Away_Share", sign=1,
             title=f"Home/away bias overall{kind}, {tag}",
             subtitle=f"Share of non-penalty xG{vs}, home v away. Gap = home − away, in percentage points.",
             footer=method["share"] + [RED_CARD_LINE,
                     f"League averages (faint lines): home {share_home:.1f}%, away {share_away:.1f}%. {tail}"],
             avg=(share_home, share_away), even=50, step=5, tick=lambda x: f"{x:.0f}%",
             value=lambda v: f"{v:.0f}%", gap_fmt="{:+.1f}", gap_head="GAP", bold=10),
        dict(file=f"npxg_attack_home_away{suffix}.png", home="Home_For90", away="Away_For90", sign=1,
             title=f"Home/away bias in attack{kind}, {tag}",
             subtitle=f"Non-penalty xG created per match{vs}. Gap = home − away (positive: more dangerous at home).",
             footer=method["attack"] + [RED_CARD_LINE,
                     f"League averages (faint lines): home {h_pm:.2f}, away {a_pm:.2f}. {tail}"],
             avg=(h_pm, a_pm), even=None, step=0.25, tick=lambda x: f"{x:.2f}",
             value=lambda v: f"{v:.2f}", gap_fmt="{:+.2f}", gap_head="GAP", bold=0.4),
        dict(file=f"npxg_defence_home_away{suffix}.png", home="Home_Ag90", away="Away_Ag90", sign=-1,
             title=f"Home/away bias in defence{kind}, {tag}",
             subtitle=f"Non-penalty xG conceded per match{vs}; lower is better. Gap = away − home "
                      "(positive: tighter at home).",
             footer=method["defence"] + [RED_CARD_LINE,
                     f"League averages (faint lines): home {h_ag:.2f}, away {a_ag:.2f}. {tail}"],
             avg=(h_ag, a_ag), even=None, step=0.25, tick=lambda x: f"{x:.2f}",
             value=lambda v: f"{v:.2f}", gap_fmt="{:+.2f}", gap_head="GAP", bold=0.4),
    ]


def draw(df: pd.DataFrame, spec: dict):
    h_col, a_col, step = spec["home"], spec["away"], spec["step"]
    df = df.assign(Gap=spec["sign"] * (df[h_col] - df[a_col])).sort_values("Gap", ascending=False)
    n = len(df)
    fig, ax = plt.subplots(figsize=(spec.get("width", 10), 0.42 * n + 2.4 + 0.175 * len(spec['footer'])))
    fig.patch.set_facecolor("white")
    lo = min(df[h_col].min(), df[a_col].min())
    hi = max(df[h_col].max(), df[a_col].max())
    x0, x1 = step * np.floor(lo / step - 0.3), step * np.ceil(hi / step + 0.3)
    ticks = np.arange(x0, x1 + step / 2, step)
    lab = ax.get_yaxis_transform()  # x in axes fraction, y in data: right-hand columns and team names

    for y in range(n):  # zebra bands
        if y % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#F7F7F7", zorder=0, lw=0)
    for x in ticks:
        ax.axvline(x, color=GRID, lw=0.8, zorder=0.5)
    if spec["even"] is not None:
        ax.axvline(spec["even"], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    avg_lo = min(spec["avg"])
    avg_home, avg_away = spec.get("avg_labels", ("avg home", "avg away"))
    for x, c, text in ((spec["avg"][0], HOME_C, avg_home), (spec["avg"][1], AWAY_C, avg_away)):
        ax.axvline(x, color=c, lw=1.0, alpha=0.35, zorder=1)
        left = x == avg_lo  # the lower average's label sits to the left of its line, the other's to the right
        ax.text(x, n - 0.38, f"{text} " if left else f" {text}", ha="right" if left else "left", va="top",
                fontsize=8.5, color=c)

    for y, (team, r) in enumerate(df.iterrows()):
        h, a, gap = r[h_col], r[a_col], r["Gap"]
        ax.plot([a, h], [y, y], color=HOME_C if gap >= 0 else AWAY_C, lw=3.2, alpha=0.30,
                solid_capstyle="round", zorder=2)
        ax.scatter([a], [y], s=95, color=AWAY_C, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter([h], [y], s=95, color=HOME_C, edgecolor="white", linewidth=2, zorder=4)
        ax.text(-0.01, y, team, transform=lab, ha="right", va="center", fontsize=11.5, color=INK)
        ax.text(1.115, y, spec["gap_fmt"].format(gap), transform=lab, ha="right", va="center", fontsize=11.5,
                fontweight="bold", color=INK if abs(gap) >= spec["bold"] else INK_2)
        ax.text(1.13, y, f"{spec['value'](h)} / {spec['value'](a)}", transform=lab, ha="left", va="center",
                fontsize=9.5, color=MUTED)
        if "extra" in spec:  # an optional further column, e.g. minutes home / away
            ax.text(spec["extra_x"], y, r[spec["extra"]], transform=lab, ha="left", va="center", fontsize=9.5,
                    color=MUTED)

    ax.set_xlim(x0, x1)
    ax.set_ylim(n - 0.05, -0.5)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xticklabels([spec["tick"](x) for x in ticks], fontsize=9.5, color=MUTED)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.xaxis.set_ticks_position("top")
    for side in ax.spines.values():
        side.set_visible(False)
    head = offset_copy(ax.transAxes, fig=fig, y=6, units="points")  # level with the tick labels (pad 6)
    ax.text(1.115, 1.0, spec["gap_head"], transform=head, ha="right", va="bottom", fontsize=9.5,
            fontweight="bold", color=MUTED)
    ax.text(1.13, 1.0, "HOME / AWAY", transform=head, ha="left", va="bottom", fontsize=9.5,
            fontweight="bold", color=MUTED)
    if "extra" in spec:
        ax.text(spec["extra_x"], 1.0, spec["extra_head"], transform=head, ha="left", va="bottom", fontsize=9.5,
                fontweight="bold", color=MUTED)

    H = fig.get_figheight()
    fig.text(0.02, 1 - 0.12 / H, spec["title"], ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.02, 1 - 0.50 / H, spec["subtitle"], ha="left", va="top", fontsize=11, color=INK_2)
    handles = [Line2D([], [], marker="o", ls="", ms=9, mfc=HOME_C, mec="white", mew=1.5, label="Home"),
               Line2D([], [], marker="o", ls="", ms=9, mfc=AWAY_C, mec="white", mew=1.5, label="Away")]
    if spec["even"] is not None:
        handles.append(Line2D([], [], color=MUTED, ls=(0, (4, 3)), lw=1.2, label="50% (even)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.74 / H), ncol=3, frameon=False,
               fontsize=10, handletextpad=0.3, columnspacing=1.6, labelcolor=INK_2)
    fig.text(0.02, 0.06 / H, "\n".join(spec["footer"]), ha="left", va="bottom", fontsize=9, color=MUTED,
             linespacing=1.45)
    fig.subplots_adjust(left=0.20, right=spec.get("right", 0.80), top=1 - 1.45 / H, bottom=(0.30 + 0.175 * len(spec['footer'])) / H)
    return fig


def main():
    season = league_rates.current_season()
    matches = pd.read_csv(paths.current_file("match_results.csv"), encoding="utf-8-sig")
    if (matches["Season"] == season).sum() == 0:
        print(f"  [SKIP] home/away bias charts: no {season} matches yet")
        return 0
    ratings = pd.read_csv(paths.current_file("team_ratings_current.csv"), encoding="utf-8-sig")
    tm = team_matches(matches, season, ratings)
    out_dir = paths.IMAGES / "home_away"
    out_dir.mkdir(parents=True, exist_ok=True)
    for adjusted in (False, True):
        df = table(tm, adjusted)
        for spec in specs(tm, season, adjusted):
            fig = draw(df, spec)
            path = out_dir / spec["file"]
            fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"  Saved {path.relative_to(paths.IMAGES.parent).as_posix()}  ({len(df)} teams)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
