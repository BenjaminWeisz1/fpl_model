"""Follow up validate_position_finishing.py with a matching control and today's players' changes.

Exploratory, written after that test's results were read. Prints its results; no production writes.

    python -X utf8 -m research.player_ratings.preview_position_finishing
"""
import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings.build_player_ratings import _MATCH_GROUP
from research.player_ratings import validate_position_finishing as v

KEYS = ["Season", "Team", "Opponent", "Venue", "Player"]


def matching_control():
    f = v.load()
    v.add_finishing(f)
    level = (f.level30 * (f.x0 + 30) - f.g0) / 30
    f["level100"] = (f.g0 + 100 * level) / (f.x0 + 100)
    pl = f.league.eq("premier_league")
    for name, mask in (("four leagues", ~pl & f.Season.ge(2022)), ("Premier League", pl & f.Season.ge(2020))):
        for form in ("y_n", "live"):
            for base in ("one100", "level100"):
                r = v.compare(f, mask, form, "pos100", base)
                print(f"{name:15s} {form:5s} pos100 v {base:9s} LL {r['ll']*1e5:+.2f}e-5 "
                      f"[{r['ll_ci'][0]*1e5:+.2f}, {r['ll_ci'][1]*1e5:+.2f}]  MSE {r['mse']:+.3f}%")


def today():
    """Print the change in finishing for current players, from the production match table."""
    pm = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    slots = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    d = pm.merge(slots.drop_duplicates(KEYS)[[*KEYS, "Position_Resolved"]], on=KEYS, how="left")
    d["group"] = d.Position_Resolved.map(_MATCH_GROUP)
    totals = d.groupby("group")[["NPG", "npxG"]].sum()
    centre = (totals.NPG + 30) / (totals.npxG + 30)
    print(centre.round(3).to_dict())
    mins = d.pivot_table(index="Player", columns="group", values="Minutes", aggfunc="sum", fill_value=0)
    m = (mins * centre).sum(axis=1) / mins.sum(axis=1)
    c = d.groupby("Player")[["NPG", "npxG"]].sum()
    c["old"], c["new"] = (c.NPG + 30) / (c.npxG + 30), (c.NPG + 100 * m) / (c.npxG + 100)
    c["change"] = c.new / c.old - 1
    players = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig")
    ratings = pd.read_csv(paths.current_file("player_goal_assist_ratings.csv"), encoding="utf-8-sig")
    t = players[["Player", "Web_Name", "Pos", "Team"]].merge(c, left_on="Player", right_index=True)
    t = t.merge(ratings.rename(columns={"Player": "Web_Name"})[["Web_Name", "Team", "NPG/90"]], on=["Web_Name", "Team"])
    t = t[t.Pos.ne("GK") & t.Pos.ne("G") & t.change.notna()]
    goal = t.Pos.map({"D": 6, "M": 5, "F": 4})
    t["pts_per_90"] = t["NPG/90"] * t.change * goal
    regulars = d[d.Season.eq(2026)].groupby("Player").Minutes.sum()
    t = t[t.Player.map(regulars).fillna(0) >= 700]
    print(len(t), "players with 700+ minutes this season")
    print(t.groupby("Pos")[["old", "new", "change", "pts_per_90"]].mean().round(3).to_string())
    t = t.sort_values("pts_per_90")
    show = ["Web_Name", "Pos", "Team", "NPG", "npxG", "old", "new", "NPG/90", "pts_per_90"]
    print(t.iloc[np.r_[0:12, -10:0]][show].round(3).to_string(index=False))


if __name__ == "__main__":
    today()
    matching_control()
