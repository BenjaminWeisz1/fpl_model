"""Check the results of calibrate_by_type.py by period and against each player's own finishing.

Exploratory, written after those results were read; they held in both checks. Prints its results.

    python -X utf8 -m research.shot_context.check_calibration
"""
import numpy as np
import pandas as pd

from fpl_model import paths
from research.shot_context.calibrate_by_type import TYPES, load, ratio, show


def main():
    s = load()
    print("ERA")
    for t in TYPES:
        for name, era in (("2020-22", s.season <= 2022), ("2023-26", s.season >= 2023)):
            show(f"{t} {name}", ratio(s, s[t] & era))
    print("\nWITHIN PLAYER: xG scaled by the player's shrunk ratio on his other shots")
    g, x = s.groupby("playerId").goal.transform("sum"), s.groupby("playerId").xg.transform("sum")
    known = s.foot != ""
    for t in TYPES:
        og = g - (s.goal * s[t]).groupby(s.playerId).transform("sum")
        ox = x - (s.xg * s[t]).groupby(s.playerId).transform("sum")
        adjusted = s.assign(xg=s.xg * (og + 10) / (ox + 10))
        show(t, ratio(adjusted, s[t]))
    print("\nPLAYERS WITH A KNOWN FOOT ONLY, their overall level")
    show("all shots", ratio(s, known))
    show("everything else", ratio(s, known & ~s[TYPES].any(axis=1)))
    show("outside box, not curler, strong foot", ratio(s, s.strong_foot & ((105 - s.x) > 16.5) & ~s.curler))
    print("\nCURLER VOLUME GROUPS: the same players' other shots, and curlers taken the season after")
    volume = s.curler.groupby(s.playerId).transform("sum")
    for low, high in ((1, 10), (11, 30), (31, 75), (76, 10**6)):
        show(f"other shots, {low}-{high} curlers", ratio(s, ~s.curler & volume.between(low, high)))
    counts = s[s.curler].groupby(["playerId", "season"]).size().rename("before").reset_index()
    counts["season"] += 1
    later = s.merge(counts, on=["playerId", "season"], how="left")
    for name, mask in (("0-4", later.before.fillna(0) < 5), ("5-14", later.before.between(5, 14)),
                       ("15+", later.before >= 15)):
        show(f"curlers after a season with {name}", ratio(later, later.curler & mask))
    show("inverted zone, weak foot", ratio(s, s.weak_foot & (s.y - 34).abs().between(5, 20)
                                           & (105 - s.x).between(8, 25)))

    print("\nPREMIER LEAGUE 2017-2026, the npxG our ratings use, by position")
    pm = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    print([c for c in pm.columns if c.lower() in {"player", "season", "npg", "npxg", "npxg_adj", "position", "pos"}])
    slots = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    print(slots.columns.tolist(), len(slots), len(pm))
    print(slots.head(2).to_string(), np.shape(pm))


if __name__ == "__main__":
    main()
