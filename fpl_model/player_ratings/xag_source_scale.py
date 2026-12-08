"""Expected-assist factors by match slot, from the 2022-2024 seasons that have both fbref and Opta values.

compute_assist_factors (used by build_player_ratings.py and research/player_ratings/position_rates.py): conventional assists
per expected assist, by slot, on starts; Opta xA undercounts forwards' assists and overcounts centre-backs' (§243).
compute_slot_factors (research, and this module's command): fbref xAG / Opta xA by slot, about 1.46 for forwards and 0.92 for
centre-backs (§242). Opta xA is Sofascore's expectedAssists, which equals FPL's expected assists (ratio 1.00 in every
slot in 2025-26). Both are computed from the data on each run.

    python -m fpl_model.player_ratings.xag_source_scale     # print compute_slot_factors
"""
from pathlib import Path

import pandas as pd

from fpl_model import paths

CANON = {"CB": "CB", "LB": "FB", "RB": "FB", "WB": "WB", "DM": "DM", "CM": "CM", "AM": "AM",
         "LM": "WM", "RM": "WM", "LW": "W", "RW": "W", "FW": "FW", "GK": "GK"}
KEY = ["Season", "Team", "Opponent", "Venue", "Player"]
OVERLAP = (2022, 2024)      # seasons with both fbref xAG and Sofascore expected assists


def compute_slot_factors(data_dir):
    """Return {slot: fbref xAG / Opta xA} on the overlap's starts, plus 'overall'; GK is 1."""
    d = Path(data_dir)
    s = pd.read_csv(paths.current_file("player_match_stats.csv", root=d), encoding="utf-8-sig", low_memory=False,
                    usecols=KEY + ["Minutes", "xAG", "Data_Source"])
    s = s[s["Season"].between(*OVERLAP) & s["Data_Source"].eq("fbref") & s["Minutes"].gt(0)]
    p = pd.read_csv(paths.current_file("player_match_positions.csv", root=d), encoding="utf-8-sig", low_memory=False,
                    usecols=KEY + ["Position_Resolved", "Is_Starter"]).drop_duplicates(KEY)
    sf = pd.read_csv(paths.current_file("sofascore_player_match_stats.csv", root=d), encoding="utf-8-sig", low_memory=False,
                     usecols=["Season", "Team", "Opponent", "Venue", "Local_Player", "Sofascore_minutesPlayed",
                              "Sofascore_expectedAssists"]).rename(columns={"Local_Player": "Player"})
    sf = sf[(sf["Sofascore_minutesPlayed"].fillna(0) > 0) & sf["Sofascore_expectedAssists"].notna()].drop_duplicates(KEY)
    m = s.merge(p, on=KEY).merge(sf, on=KEY)
    m = m[m["Is_Starter"].astype(str).str.lower().eq("true") & m["Sofascore_expectedAssists"].notna()]
    m["Slot"] = m["Position_Resolved"].map(CANON)
    m = m[m["Slot"].notna() & m["Slot"].ne("GK")]
    g = m.groupby("Slot")[["xAG", "Sofascore_expectedAssists"]].sum()
    out = (g["xAG"] / g["Sofascore_expectedAssists"]).to_dict()
    out["overall"] = float(m["xAG"].sum() / m["Sofascore_expectedAssists"].sum())
    out["GK"] = 1.0
    return {k: float(v) for k, v in out.items()}


def _load_sofascore_starts(data_dir, seasons):
    """Return starts in `seasons` with their slot and Sofascore assists and expected assists."""
    d = Path(data_dir)
    s = pd.read_csv(paths.current_file("player_match_stats.csv", root=d), encoding="utf-8-sig", low_memory=False,
                    usecols=KEY + ["Minutes", "xAG", "Data_Source"])
    s = s[s["Season"].between(*seasons) & s["Minutes"].gt(0)]
    p = pd.read_csv(paths.current_file("player_match_positions.csv", root=d), encoding="utf-8-sig", low_memory=False,
                    usecols=KEY + ["Position_Resolved", "Is_Starter"]).drop_duplicates(KEY)
    sf = pd.read_csv(paths.current_file("sofascore_player_match_stats.csv", root=d), encoding="utf-8-sig", low_memory=False,
                     usecols=["Season", "Team", "Opponent", "Venue", "Local_Player", "Sofascore_minutesPlayed",
                              "Sofascore_goalAssist", "Sofascore_expectedAssists"]).rename(columns={"Local_Player": "Player"})
    sf = sf[sf["Sofascore_minutesPlayed"].fillna(0) > 0].drop_duplicates(KEY)
    m = s.merge(p, on=KEY).merge(sf, on=KEY)
    m = m[m["Is_Starter"].astype(str).str.lower().eq("true")]
    m["Slot"] = m["Position_Resolved"].map(CANON)
    m = m[m["Slot"].notna() & m["Slot"].ne("GK")]
    m["assists"] = m["Sofascore_goalAssist"].fillna(0)   # Sofascore leaves zero counts out on played rows
    return m


def compute_assist_factors(data_dir, source):
    """Return {slot: assists / expected assists} on starts, plus 'overall'; GK is 1 (§243).

    Args:
        data_dir: The data/current folder.
        source: 'opta' for Sofascore expected assists (Opta xA, equal to FPL's) on 2022-2024 starts, before the
            FPL-era seasons the calibration was tested on; 'fbref' for fbref xAG on 2017-2024 starts. Assists are
            Sofascore's in both.
    """
    if source == "opta":
        m = _load_sofascore_starts(data_dir, OVERLAP)
        m = m[m["Sofascore_expectedAssists"].notna()]
        x = "Sofascore_expectedAssists"
    elif source == "fbref":
        m = _load_sofascore_starts(data_dir, (2017, 2024))
        m = m[m["Data_Source"].eq("fbref")]
        x = "xAG"
    else:
        raise ValueError(source)
    g = m.groupby("Slot")[["assists", x]].sum()
    out = (g["assists"] / g[x]).to_dict()
    out["overall"] = float(m["assists"].sum() / m[x].sum())
    out["GK"] = 1.0
    return {k: float(v) for k, v in out.items()}


if __name__ == "__main__":
    import json
    root = Path(__file__).resolve().parents[2]
    print(json.dumps({k: round(v, 4) for k, v in compute_slot_factors(root / "data" / "current").items()}, indent=1))
