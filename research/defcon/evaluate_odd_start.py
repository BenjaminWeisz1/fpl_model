"""One odd start after a long run in a slot: serve the old slot instead (protocol: data/validation/defcon_lineup_20261227/protocol.md).

Run (about a minute, D and M can run side by side):
    python -u -X utf8 -m research.defcon.evaluate_odd_start D | M | now
"""
import sys

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.defcon.features import get_pos_dummies
from research.defcon import evaluate_series as ev
from research.defcon import series_frames as sf
from research.defcon.evaluate_lineup_slots import starts_table

RUN = 8


def held_slot(slots):
    """The old slot when the last start is a single odd one after RUN or more in a row, else None."""
    if len(slots) <= RUN or slots[-1] == slots[-2] or len(set(slots[-RUN - 1:-1])) > 1:
        return None
    return slots[-2]


def held_rows(d, starts):
    """The slot to serve in each row of d, from the starts before it; None where the rule doesn't speak."""
    slot = d.merge(starts[[*sf.KEYS, "Slot"]].rename(columns={"Slot": "Start_Slot"}), on=sf.KEYS, how="left", validate="one_to_one")["Start_Slot"]
    out = np.full(len(d), None, dtype=object)
    for idx in d.groupby("Player", sort=False).indices.values():
        seen = []
        for j in idx:
            out[j] = held_slot(seen)
            if isinstance(slot.iloc[j], str):
                seen.append(slot.iloc[j])
    return out


def score(pos):
    frames, starts = sf.load(), starts_table()
    d = frames[pos].reset_index(drop=True)
    held = pd.Series(held_rows(d, starts), index=d.index)
    moved, has = d.copy(), held.notna() & held.ne(d["Last_Slot"])
    moved.loc[has, "Last_Slot"] = held[has]
    moved["Last_Role"] = [sf.role_of(v, pos) for v in moved["Last_Slot"]]
    dummies = pd.DataFrame([get_pos_dummies(v, sf.DETAIL[pos]) for v in held[has]], index=d.index[has])
    moved.loc[has, [f"Last_{c}" for c in dummies]] = dummies.to_numpy()
    moved["plain"] = sf.plain_average(moved, pos)
    seasons, trees = (2022, 2023, 2024, 2025, 2026), 400 if pos == "D" else 100
    old, new = ev.Head(pos, {**frames, pos: d}), ev.Head(pos, {**frames, pos: moved})
    for label, w in (("model alone", 1.0), ("blend", None)):
        rows, a = old.means(seasons, trees=trees, w=w)
        _, b = new.means(seasons, trees=trees, w=w)
        k = rows[sf.KEYS].merge(d.loc[has, sf.KEYS].assign(held=True), on=sf.KEYS, how="left")["held"].eq(True).to_numpy()
        x = rows[k]
        change = ev.compare(x, ev.losses(rows, b)[k], ev.losses(rows, a)[k])
        print(f"{pos} {label}: {k.sum()} rows, {x['Player'].nunique()} players, hits {x['Hit'].sum():.0f}, forecast last slot "
              f"{ev.chance(a, rows)[k].sum():.1f}, old slot {ev.chance(b, rows)[k].sum():.1f}; log loss change %+.4f [%+.4f, %+.4f]" % change)


def now():
    starts = starts_table()
    players = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig").set_index("Player")
    for player, g in starts[starts["Player"].isin(players.index)].groupby("Player"):
        slots = g["Slot"].tolist()
        p = players.loc[player]
        if held_slot(slots) and g["Season"].iloc[-1] == starts["Season"].max() and p["Pos"] in "DM":
            print(f"{p['Web_Name']:<16}{p['Team']:<18}{p['Pos']}  served {slots[-1]:<3} old slot {slots[-2]}")


if __name__ == "__main__":
    now() if sys.argv[1] == "now" else score(sys.argv[1])
