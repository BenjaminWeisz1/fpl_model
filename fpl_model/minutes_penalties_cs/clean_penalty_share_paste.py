"""Turn a hand-pasted FPL Review penalty-share table into penalty_share.csv.

The fallback when there is no FPL Review capture (fpl_model/fplreview/FPLREVIEW.md writes the same file from it).
Copy FPL Review's penalty-share page into Excel, save it as review_pk_share.xlsx in data/current, then run this
before part 2. Writes penalty_share.csv: Player, Team, Price and one plain decimal share per gameweek (0.94, not
94%), GW1 = the coming gameweek.

Each player takes three rows in the paste: stats (team code, price, gameweek shares), name ("{Name}{Team} • {Pos}")
and a bare number or "-" that nothing here uses. The third row's shape is checked on every run, so a layout change
fails loudly instead of shifting every later player by a row.

    python -m fpl_model.minutes_penalties_cs.clean_penalty_share_paste
"""
import re

import pandas as pd

from fpl_model import paths
from fpl_model.forecast_horizon import GAMEWEEKS, HORIZON  # noqa: E402  (the paste must cover the pipeline's window)

RAW_FILE = paths.current_file("review_pk_share.xlsx", root=paths.CURRENT)
OUT_FILE = paths.current_file("penalty_share.csv", root=paths.CURRENT)

THIRD_ROW_PATTERN = re.compile(r"^(\d+(\.\d+)?|-)$")


def main():
    df = pd.read_excel(RAW_FILE, header=None)

    header_candidates = df[df[1].astype(str).str.contains("Price", na=False)].index
    if len(header_candidates) == 0:
        raise ValueError("Could not find the header row (looking for 'Price' in column B) -- "
                          "check that the paste includes the actual data table, not just the "
                          "page settings panel above it.")
    header_row = header_candidates[0]
    # The gameweek columns follow Price: HORIZON of them (forecast_horizon.py), then "Avg".
    labels = [str(v).strip() for v in df.iloc[header_row, 2:].tolist()]
    if not all(re.fullmatch(r"GW\d+", lab) for lab in labels[:HORIZON]) or labels[HORIZON] != "Avg":
        raise ValueError(f"Expected {HORIZON} gameweek columns then 'Avg' after Price "
                         f"(forecast_horizon.HORIZON), found {labels}")
    print(f"Gameweek columns: {labels[0]}-{labels[HORIZON - 1]} -> GW1-GW{HORIZON}")
    data = df.iloc[header_row + 1:].reset_index(drop=True)

    rows = []
    skipped = []
    third_row_mismatches = 0
    i = 0
    while i < len(data) - 2:
        stats_row = data.iloc[i]
        name_row = data.iloc[i + 1]
        third_row = data.iloc[i + 2]

        if pd.isna(stats_row[0]) or pd.isna(name_row[0]):
            i += 1
            continue

        team = str(stats_row[0]).strip()
        price_raw = str(stats_row[1])
        price = price_raw.split("PP:")[0].replace("£", "").replace("m", "").strip()

        name_pos = str(name_row[0])
        if " • " not in name_pos:
            skipped.append(name_pos)
            i += 3
            continue
        name_and_team, pos = name_pos.split(" • ")

        if name_and_team.endswith(team):
            player = name_and_team[:-len(team)]
        else:
            skipped.append(name_pos)
            i += 3
            continue

        # A third row of another shape means the page layout has changed.
        third_val = third_row[0]
        if pd.isna(third_val) or not THIRD_ROW_PATTERN.match(str(third_val).strip()):
            third_row_mismatches += 1

        gw_values = stats_row[2:2 + HORIZON].tolist()  # Relabelled GW1 to GW<HORIZON>, GW1 = the coming round.
        rows.append({"Player": player, "Team": team, "Price": price,
                     **{f"GW{gw}": v for gw, v in zip(GAMEWEEKS, gw_values)}})
        i += 3

    if skipped:
        print(f"WARNING: {len(skipped)} rows couldn't be parsed cleanly, skipped:")
        for s in skipped:
            print(f"  {s}")

    if third_row_mismatches > 0:
        print(f"\nWARNING: {third_row_mismatches} of {len(rows)} parsed players had a "
              f"third row that didn't match the expected bare-number pattern. This may mean "
              f"the site's layout has changed (e.g. a 4th row added, or the third "
              f"row's content changed) -- results were still written, but verify them "
              f"carefully rather than trusting this run blindly.")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\nWrote {len(out)} players to {OUT_FILE}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
