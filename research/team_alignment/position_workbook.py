"""Write the position-change case studies to an Excel workbook (Premier League, 2017/18 to now).

    python -X utf8 -m research.team_alignment.position_workbook
"""
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from research.team_alignment import position_changes as pc

FILE = pc.OUT / "position_changes_case_studies.xlsx"
HEAD, GROUP = PatternFill("solid", fgColor="1F3A5F"), PatternFill("solid", fgColor="DCE6F1")
EDGE = Border(bottom=Side(style="thin", color="D9D9D9"))

COLS = [("Player", [("Player", "player", None), ("Club", "team", None), ("Season", "season", "0"), ("First match", "opponent_first", None)]),
        ("The change", [("From", "old_name", None), ("To", "new_name", None), ("Mostly was", "old_pos", None), ("Mostly became", "new_pos", None), ("Direction", "dir", None),
                        ("Starts before", "starts_before", "0"), ("Starts after", "starts_after", "0"), ("...of them in new role", "after_in_new", "0"), ("Went back after (starts)", "starts_until_return", "0")]),
        ("npxG per 90", [("Before", "npxg_before", "0.00"), ("After", "npxg_after", "0.00"), ("Change", "d_npxg", "+0.00;-0.00;0.00"), ("Clear of chance?", "npxg_clear", None)]),
        ("xAG per 90", [("Before", "xag_before", "0.00"), ("After", "xag_after", "0.00"), ("Change", "d_xag", "+0.00;-0.00;0.00"), ("Clear of chance?", "xag_clear", None)]),
        ("Shots, box touches per 90", [("Shots before", "shots_before", "0.0"), ("Shots after", "shots_after", "0.0"), ("Box touches before", "box_before", "0.0"), ("Box touches after", "box_after", "0.0")]),
        ("Goals, assists per 90 (no penalties)", [("Goals before", "goals_before", "0.00"), ("Goals after", "goals_after", "0.00"), ("Assists before", "assists_before", "0.00"), ("Assists after", "assists_after", "0.00")]),
        ("Team forecast goals", [("Before", "team_before", "0.00"), ("After", "team_after", "0.00")]),
        ("Your npxG rating", [("At change", "rate_npxg_0", "0.00"), ("+5 starts", "rate_npxg_5", "0.00"), ("+10", "rate_npxg_10", "0.00"), ("+20", "rate_npxg_20", "0.00")]),
        ("Your xAG rating", [("At change", "rate_xag_0", "0.00"), ("+5 starts", "rate_xag_5", "0.00"), ("+10", "rate_xag_10", "0.00"), ("+20", "rate_xag_20", "0.00")]),
        ("Forecast for the after-matches, per 90", [("npxG, today's model", "fc_npxg_after", "0.00"), ("npxG, new model", "role_npxg_after", "0.00"), ("npxG, happened", "npxg_after", "0.00"),
                                                   ("xAG, today's model", "fc_xag_after", "0.00"), ("xAG, new model", "role_xag_after", "0.00"), ("xAG, happened", "xag_after", "0.00")])]

NOTES = ["What this is", "Every Premier League position change since 2017/18 by an established starter: 15 or more starts, then 5 straight starts in another role at the same club.",
         "", "Sheets", "Summary: what usually happens after each kind of change, from five leagues (1,400 changes).", "Changes: one row per Premier League change. Use the filters on the header row.",
         "", "Reading it", "Before is the last 20 starts in or around the old role (fewer if he changed recently). After is up to the next 20 starts, stopping at another change.",
         "Clear of chance: the change is more than twice its standard error. With about 200 numbers per column, some will look clear by luck.",
         "Your rating is on the starter scale for an average opponent, before that match. +10 means after ten more starts. npxG is before the finishing adjustment.",
         "Shots and box touches come from FotMob for 2025/26 on. A few windows are blank because the figures weren't recorded or a player couldn't be matched.",
         "The new model is tonight's research version: tied to the team forecast and aware of role. It is not live.",
         "In the Summary, expected is what players of the same old role with the same earlier numbers did next without changing role, so ordinary drift towards average is taken out.",
         "Summary figures are shares of the team's forecast npxG or xAG per 90 minutes: 0.10 means a tenth of the team's total while on the pitch."]


def sheet(ws, groups, df, freeze):
    """Write a two-row header and the rows."""
    j = 1
    for title, cols in groups:
        ws.cell(1, j, title)
        if len(cols) > 1:
            ws.merge_cells(start_row=1, start_column=j, end_row=1, end_column=j + len(cols) - 1)
        for label, key, fmt in cols:
            c = ws.cell(2, j, label)
            c.fill, c.font, c.alignment = GROUP, Font(bold=True), Alignment(wrap_text=True, horizontal="center", vertical="center")
            for i, v in enumerate(df[key], 3):
                x = ws.cell(i, j, None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                x.border = EDGE
                if fmt:
                    x.number_format = fmt
                    x.alignment = Alignment(horizontal="center")
            ws.column_dimensions[get_column_letter(j)].width = max(10, min(24, 2 + max([len(str(v)) for v in df[key]] + [0]))) if fmt is None else 10.5
            if "+0" in (fmt or "") and len(df):
                r = f"{get_column_letter(j)}3:{get_column_letter(j)}{len(df) + 2}"
                m = max(.05, float(df[key].abs().quantile(.9)))
                ws.conditional_formatting.add(r, ColorScaleRule(start_type="num", start_value=-m, start_color="F4B183", mid_type="num", mid_value=0, mid_color="FFFFFF", end_type="num", end_value=m, end_color="9BC2E6"))
            j += 1
    for k in range(1, j):
        c = ws.cell(1, k)
        c.fill, c.font, c.alignment = HEAD, Font(bold=True, color="FFFFFF"), Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height, ws.row_dimensions[2].height = 32, 46
    ws.freeze_panes = freeze
    ws.auto_filter.ref = f"A2:{get_column_letter(j - 1)}{len(df) + 2}"


def main():
    d = pd.read_csv(pc.OUT / "cases_all_leagues.csv", encoding="utf-8-sig")
    d = d[d.league == "premier_league"].copy()
    d["old_name"], d["new_name"] = d.old.map(pc.LINE), d.new.map(pc.LINE)
    d["dir"] = ["Forward" if pc.RANK[b] > pc.RANK[a] else "Back" for a, b in zip(d.old, d.new, strict=True)]
    for k in ("npxg", "xag"):
        d["d_" + k] = d[k + "_after"] - d[k + "_before"]
        d[k + "_clear"] = ["Up" if z > 2 else "Down" if z < -2 else "" for z in d[k + "_z"]]
    d = d.sort_values(["season", "player"], ascending=[False, True])
    s = pd.read_csv(pc.OUT / "by_type.csv", encoding="utf-8-sig")
    s = s[s.changes >= 15].sort_values("changes", ascending=False)
    wb = Workbook()
    ws = wb.active
    ws.title = "Read me"
    for i, line in enumerate(NOTES, 1):
        ws.cell(i, 1, line).alignment = Alignment(wrap_text=True, vertical="top")
        if line in ("What this is", "Sheets", "Reading it"):
            ws.cell(i, 1).font = Font(bold=True, size=12)
    ws.column_dimensions["A"].width = 110
    part = lambda k: [("Before", k + " before", "0.000"), ("Expected without a change", k + " expected", "0.000"), ("After", k + " after", "0.000"),      # noqa: E731
                      ("Effect of the change", k + " change", "+0.000;-0.000;0.000"), ("Low (95%)", k + " lo", "+0.000;-0.000;0.000"), ("High (95%)", k + " hi", "+0.000;-0.000;0.000"),
                      ("Gap between the two roles' averages", k + " line gap", "+0.000;-0.000;0.000")]
    sheet(wb.create_sheet("Summary"), [("The change", [("From", "old", None), ("To", "new", None), ("Changes", "changes", "0")]), ("Share of team npxG per 90", part("npxG")), ("Share of team xAG per 90", part("xAG"))], s, "D3")
    sheet(wb.create_sheet("Changes"), COLS, d, "B3")
    wb.save(FILE)
    print(FILE, len(d), "changes,", d.player.nunique(), "players; clear npxG up/down", (d.npxg_z > 2).sum(), (d.npxg_z < -2).sum(), "| forward moves, npxG up:", round((d[d.dir == "Forward"].d_npxg > 0).mean(), 2), "back moves, npxG down:", round((d[d.dir == "Back"].d_npxg < 0).mean(), 2))
    big = d[(d.starts_after >= 15) & (d.old.eq("AW") & d.new.eq("FW") | d.old.eq("FB") & d.new.eq("AW") | d.old.eq("CM") & d.new.eq("AW") | d.old.eq("FW") & d.new.eq("AW"))]
    print(big.sort_values("npxg_z")[["player", "season", "old", "new", "npxg_before", "npxg_after", "rate_npxg_0", "rate_npxg_10", "fc_npxg_after", "role_npxg_after"]].round(2).iloc[[0, 1, 2, 3, -4, -3, -2, -1]].to_string())


if __name__ == "__main__":
    main()
