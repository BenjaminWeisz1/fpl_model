"""One-off build of player_match_stats.csv from the fbref (2017-2024) and FPL-API (2025) raw files.

Already run; never rerun it. It refuses while data/current/sourced/player_match_stats.csv exists, because a rebuild
would delete every row fetched since and every repair made in place; don't delete the file to get past that.
Reads data/raw/all_player_stats.csv and data/raw/player_stats_2025_with_npg.csv. Data_Source marks each row's origin;
a column one source lacks is left blank for the other, never guessed. NPG is Goals - PK for both sources. CBI is the
sum of fbref's clearances, blocks and interceptions and FPL's own combined column; the two are not on one scale (FPL's
midfield and forward CBI runs about 26% below fbref's, its recoveries 14-24% below), and the raw values are kept on
purpose: the defcon model reconciles them at load (_FPL_STAT_SCALE in fpl_model/defcon/predict.py).

    python -m fpl_model.player_ratings.build_player_match_stats
"""

import pandas as pd

from fpl_model import paths

OLD_FILE = paths.RAW / "all_player_stats.csv"      # fbref, 2017-2024
NEW_FILE = paths.RAW / "player_stats_2025_with_npg.csv"  # FPL-API, 2025/26+
OUT_FILE = paths.current_file("player_match_stats.csv", root=paths.CURRENT)


def main():
    # Never overwrite the live file: this rebuild knows only the frozen raw files and would delete every row fetched
    # since, the penalty reconciliation and the repairs made in place (§182, §189).
    if OUT_FILE.exists():
        raise SystemExit(f"{OUT_FILE} exists and this script would overwrite it, losing the current season. "
                         f"Nothing was written. To rebuild on purpose, move the file out first.")
    old = pd.read_csv(OLD_FILE)
    new = pd.read_csv(NEW_FILE, encoding="utf-8-sig")
    new = new.loc[:, ~new.columns.str.startswith("Unnamed")]
    # Never count a row twice. Six exact duplicate rows once reached player_match_stats.csv from elsewhere; this raw
    # file has none, so the check is a guard (§129).
    n_dup = int(new.duplicated().sum())
    if n_dup:
        print(f"Dropping {n_dup} exact duplicate rows from {NEW_FILE.name}")
        new = new.drop_duplicates()

    # fbref rows
    old_out = pd.DataFrame({
        "MatchID": old["MatchID"],
        "Player": old["Player"],
        "Team": old["Team"],
        "Opponent": old["Opponent"],
        "Venue": old["Venue"],
        "Position": old["Pos"],
        "Minutes": old["Min"],
        "PK": old["PK"],
        "PKatt": old["PKatt"],
        "CrdY": old["CrdY"],
        "CrdR": old["CrdR"],
        "Sh": old["Sh"],
        "SoT": old["SoT"],
        "npxG": old["npxG"],
        "xAG": old["xAG"],
        "Goals": old["Goals"],
        "Assists": old["Assists"],
        "Touches_ITB": old["Touches itb"],
        "Fls": old["Fls"],
        "Fld": old["Fld"],
        "Tkl": old["Tkl"],
        "Int": old["Int"],
        "Blocks": old["Blocks"],
        "Clr": old["Clr"],
        "Off": old["Off"],
        "Crs": old["Crs"],
        "TklW": old["TklW"],
        "Recov": old["Recov"],
        "Moved_Club": old["Moved_Club"],
        "CBI": old["Clr"] + old["Blocks"] + old["Int"],
        "Data_Source": "fbref",
    })
    old_out["NPG"] = old_out["Goals"] - old_out["PK"]

    # FPL-API rows, with MatchIDs continuing after fbref's
    MATCHID_OFFSET = old["MatchID"].max() + 1
    new_out = pd.DataFrame({
        "MatchID": MATCHID_OFFSET + new["round"],
        "Player": new["player"],
        "Team": new["Team"],
        "Opponent": new["opponent_team"],
        "Venue": new["Venue"],
        "Position": pd.NA,  # the FPL API has no match positions
        "Minutes": new["minutes"],
        "PK": new["penalty_goals"],
        "PKatt": new["penalty_attempts"],
        "CrdY": new["yellow_cards"],
        "CrdR": new["red_cards"],
        # FPL xG includes penalties: fpl_model/fetch/penalty_reconcile.py later derives npxG from it.
        "npxG": new["expected_goals"],
        "xG": new["expected_goals"],
        "xAG": new["expected_assists"],
        "Goals": new["goals_scored"],
        "Assists": new["assists"],
        "Tkl": new["tackles"],
        "Recov": new["recoveries"],
        "CBI": new["clearances_blocks_interceptions"],
        "Defensive_Contribution": new["defensive_contribution"],
        "Clean_Sheet": new["clean_sheets"],
        "Goals_Conceded": new["goals_conceded"],
        "Own_Goals": new["own_goals"],
        "Saves": new["saves"],
        "Bonus": new["bonus"],
        "BPS": new["bps"],
        "Penalties_Missed": new["penalties_missed"],
        "Penalties_Saved": new["penalties_saved"],
        "Data_Source": "FPL_API",
    })
    new_out["NPG"] = new_out["Goals"] - new_out["PK"]

    combined = pd.concat([old_out, new_out], ignore_index=True, sort=False)
    combined = combined.sort_values(["MatchID", "Team"]).reset_index(drop=True)

    # Checks: row count, and blanks exactly where each source lacks a column.
    expected_rows = len(old) + len(new)
    assert len(combined) == expected_rows, f"Row count mismatch: {len(combined)} vs expected {expected_rows}"

    fbref_rows = combined[combined["Data_Source"] == "fbref"]
    fpl_rows = combined[combined["Data_Source"] == "FPL_API"]
    print(f"Total rows: {len(combined)} ({len(fbref_rows)} fbref + {len(fpl_rows)} FPL_API)")

    # NPG computed as Goals - PK should equal FPL's own non_penalty_goals.
    npg_check = new_out["NPG"].values == new["non_penalty_goals"].values
    print(f"NPG (computed as Goals-PK) matches FPL's own non_penalty_goals column: {npg_check.all()} "
          f"({npg_check.sum()}/{len(npg_check)} rows)")

    print("\nNull counts, fbref-only columns, FPL_API rows (should all equal len(fpl_rows) if truly fbref-only):")
    fbref_only_cols = ["Sh", "SoT", "Touches_ITB", "Fls", "Fld", "Int", "Blocks", "Clr", "Off", "Crs", "TklW", "Moved_Club"]
    print(fpl_rows[fbref_only_cols].isna().sum())

    print("\nNull counts, FPL-only columns, fbref rows (should all equal len(fbref_rows) if truly FPL-only):")
    fpl_only_cols = ["Defensive_Contribution", "Clean_Sheet", "Goals_Conceded", "Own_Goals", "Saves", "Bonus", "BPS", "Penalties_Missed", "Penalties_Saved"]
    print(fbref_rows[fpl_only_cols].isna().sum())

    combined.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\nWrote {OUT_FILE}")


if __name__ == "__main__":
    main()
