"""
Turns the FotMob history match table into the simplified loop's rows and §169's starts, with positions labelled as
production labels FotMob positions (AGENDA "More match data", step 5).

Slots: production maps (formation, positionId) to Understat's slot labels by a modal map fitted on the 2026 overlap
(fetch_fotmob_matches); its output, fotmob_match_positions.csv, holds those labels, so the same map is rebuilt from it
here, with production's fallbacks (positionId alone, then the fixed line/side rule) and production's back-three and
FBref-style rendering. The check compares the result with our own Premier League positions on the sample pages.

Run (the check):
    python -m research.fotmob_history.adapter
"""
import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.fetch.fetch_fotmob_matches import _modal, apply_slot_map, norm, team_name
from fpl_model.fetch.fetch_understat import _mapped_position
from fpl_model.player_ratings.build_player_ratings import _MATCH_GROUP
from research.fotmob_history.build_match_table import OUT
from research.player_ratings.validate_role_move_error import LINE

KEY = ["Season", "Team", "Opponent", "Venue"]


def slot_maps():
    """(formation, positionId) -> slot and positionId -> slot, as production's 2026 run fitted them."""
    f = pd.read_csv(paths.current_file("fotmob_match_positions.csv"), encoding="utf-8-sig")
    s = f[f.Is_Starter & f.FotMob_Position_ID.notna() & (f.Position_Understat != "Sub")]
    by_form = _modal(zip(zip(s.Formation, s.FotMob_Position_ID.astype(int)), s.Position_Understat, strict=True))
    by_pid = _modal(zip(s.FotMob_Position_ID.astype(int), s.Position_Understat, strict=True))
    return by_form, by_pid


def label_positions(pm, maps=None):
    """Add slot (Understat label), position (FBref-style), group (CB/FB/CM/AW/FW) and line (§169's) to starters."""
    by_form, by_pid = maps or slot_maps()
    pm = pm.copy()
    pm["slot"] = [apply_slot_map(f, p, by_form, by_pid) if s else "Sub"
                  for f, p, s in zip(pm.formation.fillna(""), pm.position_id, pm.starter, strict=True)]
    dc = pm[pm.starter & (pm.slot == "DC")].groupby(["match_id", "team_id"]).size()
    back3 = np.array([dc.get((m, t), 0) >= 3 for m, t in zip(pm.match_id, pm.team_id, strict=True)])
    pm["position"] = [None if s in ("Sub", "GK") else _mapped_position(s, b)
                      for s, b in zip(pm.slot, back3, strict=True)]
    pm["group"] = pm.position.map(_MATCH_GROUP)
    pm["line"] = pm.position.map(LINE)
    return pm


def loop_rows(pm):
    """One league's rows for simple_loop.run_loop, in date order (players keyed by FotMob id)."""
    pm = pm.sort_values(["date", "match_id", "venue"], ascending=[True, True, False], kind="stable")
    rows = pd.DataFrame({"Player": "fm" + pm.player_id.astype(str), "Season": pm.season, "Team": pm.team,
                         "Opponent": pm.opponent, "Venue": pm.venue, "Minutes": pm.minutes, "Starter": pm.starter,
                         "Group": pm.group.where(pm.group.notna(), None), "npxG": pm.npxG, "xA": pm.xA,
                         "Date": pm.date, "match_id": pm.match_id, "line": pm.line,
                         "keeper": pm.slot.eq("GK") | pm.usual_position.eq(0)}).reset_index(drop=True)
    rows["_order"] = np.arange(len(rows))
    return rows


def check_premier_league():
    """FotMob-derived positions against ours (player_match_positions.csv) on the Premier League sample pages."""
    pm = pd.read_csv(OUT / "player_matches.csv", encoding="utf-8-sig")
    pm = label_positions(pm[pm.league == "premier_league"])
    pm["Team"], pm["Opponent"] = pm.team.map(team_name), pm.opponent.map(team_name)
    pm = pm.rename(columns={"season": "Season", "venue": "Venue"})
    ours = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    ours = ours[ours.Season.isin(pm.Season.unique()) & (ours.Is_Starter.astype(str).str.lower() == "true")]
    out = []
    for k, g in pm[pm.starter & pm.position.notna()].groupby(KEY):
        o = ours[(ours[KEY] == pd.Series(k, index=KEY)).all(axis=1)]
        for _, r in g.iterrows():
            toks = set(norm(r.player))
            score = o.Player.map(lambda n, toks=toks: len(toks & set(norm(n))))
            if len(o) and score.max() > 0 and (score == score.max()).sum() == 1:
                m = o.loc[score.idxmax()]
                out.append({**dict(zip(KEY, k, strict=True)), "player": r.player, "fotmob": r.position,
                            "ours": m.Position_Resolved, "source": m.get("Source", "")})
    d = pd.DataFrame(out)
    d["g_fm"], d["g_ours"] = d.fotmob.map(_MATCH_GROUP), d.ours.map(_MATCH_GROUP)
    d["l_fm"], d["l_ours"] = d.fotmob.map(LINE), d.ours.map(LINE)
    d.to_csv(OUT / "premier_league_positions.csv", index=False)
    print(f"starters paired {len(d)}; by season {d.groupby('Season').size().to_dict()}")
    for name, a, b in [("position", "fotmob", "ours"), ("group", "g_fm", "g_ours"), ("line (§169)", "l_fm", "l_ours")]:
        print(f"  {name:12s} agree {(d[a] == d[b]).mean():.1%}")
    print(pd.crosstab(d.l_ours, d.l_fm, margins=True))
    return d


if __name__ == "__main__":
    check_premier_league()
