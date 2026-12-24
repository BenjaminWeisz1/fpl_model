"""Today's and the candidate's ratings and predicted points, player by player, in one workbook.

Needs preview_ratings.csv and the what-if run's diff.csv.

    python -X utf8 -m research.team_alignment.comparison_workbook
"""
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment

from fpl_model import paths
from research.team_alignment import alignment as al
from research.team_alignment.position_workbook import sheet

FILE = al.ROOT / "ratings_today_v_new.xlsx"
SIGNED = "+0.00;-0.00;0.00"
NOTES = ["Today's goal and assist ratings beside tonight's research version. Nothing here is live.",
         "Ratings are per 90 minutes for a starter against an average opponent, no penalties. Goals include the finishing adjustment.",
         "Points are totals for GW17-GW26 at FPL Review's minutes, from a sandbox run of part 2 on the 22 December inputs.",
         "Teams: each club's player ratings weighted by minutes in its last five matches, divided by the team's own forecast. 1.00 means they agree.",
         "Team sums below 1 are partly expected: players who have since left or are injured still hold some of those minutes."]


def main():
    d = pd.read_csv(al.ROOT / "preview_ratings.csv", encoding="utf-8-sig")
    p = pd.read_csv(paths.DATA / "what_if" / "overnight_candidate_20261224" / "diff.csv", encoding="utf-8-sig")
    code = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig").drop_duplicates("Team").set_index("Team").Team_Short
    d["Short"] = d.Team.map(code)
    d = d.merge(p[["Player", "Team", "Total_base", "Total_new"]].rename(columns={"Player": "name", "Team": "Short"}), on=["name", "Short"], how="left")
    d["pts_diff"] = d.Total_new - d.Total_base
    d = d.sort_values("Total_base", ascending=False)
    wb = Workbook()
    ws = wb.active
    ws.title = "Read me"
    for i, n in enumerate(NOTES, 1):
        ws.cell(i, 1, n).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 110
    three = lambda a, b, c, f="0.00": [("Today", a, f), ("New", b, f), ("Change", c, SIGNED)]      # noqa: E731
    sheet(wb.create_sheet("Players"), [("Player", [("Player", "name", None), ("Club", "Team", None), ("Pos", "Pos", None), ("Price", "Price", "0.0"), ("PL matches", "n_prior", "0")]),
                                       ("Non-penalty goals per 90", three("npg_today", "npg_new", "npg_diff")), ("Assists per 90", three("ast_today", "ast_new", "ast_diff")),
                                       ("Predicted points, GW17-26", three("Total_base", "Total_new", "pts_diff", "0.0"))], d, "B3")
    t = pd.read_csv(al.ROOT / "team_sums.csv", encoding="utf-8-sig")
    sheet(wb.create_sheet("Teams"), [("Club", [("Club", "Team", None), ("Team forecast goals", "team_forecast", "0.00")]), ("Sum of players", [("Today", "a", "0.00"), ("New", "b", "0.00")]),
                                     ("Sum of players / team", [("Today", "today_over_team", "0.00"), ("New", "new_over_team", "0.00")])], t, "B3")
    wb.save(FILE)
    k = d[d.Total_base > 15]
    print(len(d), "players,", d.Total_base.isna().sum(), "without points;", len(k), "above 15 points: mean change", round(k.pts_diff.mean(), 2), "median", round(k.pts_diff.median(), 2), "by position", k.groupby("Pos").pts_diff.mean().round(2).to_dict())
    print("rank correlation", round(k.Total_base.corr(k.Total_new, method="spearman"), 3), "| top 30 kept", len(set(d.nlargest(30, "Total_base").name) & set(d.nlargest(30, "Total_new").name)))
    print(k.nsmallest(8, "pts_diff")[["name", "Team", "Total_base", "Total_new", "pts_diff"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
