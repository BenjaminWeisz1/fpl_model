"""Training frames and extra columns for steps 2-7 of the defcon improvement series, built once and kept in cache/.

Runs predict.py's own code up to its model configurations (nothing trained or written there), then adds to each head's
frame: the real hit and count at the minutes played, the slots a forecast could have used, recent rates with other
half-lives, and a plain average of the player's own record. Protocol: data/validation/defcon_series_20261227/protocol.md.

Run (about 5 minutes):
    python -u -X utf8 -m research.defcon.series_frames
"""
import ast
import contextlib
import io
import pickle

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.defcon import recent_defcon
from fpl_model.defcon.defender_model import level_factors
from fpl_model.defcon.features import DEFENDER_DETAILED_POS, MID_FWD_DETAILED_POS, get_pos_dummies

CACHE = paths.CACHE / "defcon_series" / "frames.pkl"
OUT = paths.VALIDATION / "defcon_series_20261227"
KEYS = ["Season", "Team", "Opponent", "Venue", "Player"]
THRESHOLD = {"D": 10, "M": 12, "F": 12}
HALF_LIVES = (8, 16)
USUAL_WINDOW = 10
FBREF_TO_FPL = {"D": 1.0, "M": 1 / 1.198, "F": 1 / 1.198}   # counts; predict.py's paired era comparison
LAST_SEASON_WEIGHT, PRIOR_MATCHES = 0.5, 4
DETAIL = {"D": DEFENDER_DETAILED_POS, "M": MID_FWD_DETAILED_POS, "F": MID_FWD_DETAILED_POS}


def production_scope(constants=None):
    """predict.py's names after it has built its frames, with any module constants replaced ({name: number})."""
    path = paths.ROOT / "fpl_model" / "defcon" / "predict.py"
    body = []
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_MODEL_CONFIGS" for t in node.targets):
            break
        name = node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
        if name in (constants or {}):
            node.value = ast.copy_location(ast.Constant(constants[name]), node.value)
        body.append(node)
    scope = {"__file__": str(path), "__name__": "defcon_series"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(ast.Module(body, []), str(path), "exec"), scope)
    return scope


def role_of(slot, pos):
    """CB / FB for defenders, DM (central) / AM for midfielders, FW for forwards, from a slot text such as "CB,FB"."""
    codes = set() if pd.isna(slot) else {c.strip() for c in str(slot).split(",")}
    if pos == "D":
        return "CB" if "CB" in codes else ("FB" if codes & {"FB", "WB", "LB", "RB"} else "CB")
    if pos == "M":
        return "DM" if codes & {"DM", "CM"} else "AM"
    return "FW"


def served_slots(frame):
    """Slot before each match: that of the last appearance (production) and the usual one of the last ten 60+ minute ones."""
    last, usual = np.empty(len(frame), dtype=object), np.empty(len(frame), dtype=object)
    for _, idx in frame.groupby("Player", sort=False).indices.items():
        seen, previous = [], None
        for j, slot, minutes in zip(idx, frame["Slot"].values[idx], frame["Minutes"].values[idx]):
            last[j] = previous
            recent = seen[-USUAL_WINDOW:]
            # The most common; on a tie the one played most recently.
            usual[j] = max(set(recent), key=lambda s: (recent.count(s), max(i for i, v in enumerate(recent) if v == s))) if recent else previous
            if isinstance(slot, str):
                previous = slot
                if minutes >= 60:
                    seen.append(slot)
    return last, usual


def recent_rate(frame, half_life, priors, max_season):
    original = recent_defcon.RecentRate
    recent_defcon.RecentRate = lambda: original(half_life=float(half_life))
    try:
        return recent_defcon.attach_recent_rates(frame, priors, max_season)[0]
    finally:
        recent_defcon.RecentRate = original


def plain_average(frame, pos):
    """Own rate before each match on that season's count scale: this season, half of last, four matches of the role's mean."""
    q = frame[frame["Minutes"].ge(60)]
    role = q.groupby(["Season", "Role"])[["Count", "Minutes"]].sum()
    role = role["Count"] / role["Minutes"] * 90
    season = q.groupby(["Season", "Player"])[["Count", "Minutes"]].sum()
    qualifying = frame["Minutes"].ge(60).astype(float)
    by = [frame["Season"], frame["Player"]]
    counts = (frame["Count"] * qualifying).groupby(by).cumsum() - frame["Count"] * qualifying
    minutes = (frame["Minutes"] * qualifying).groupby(by).cumsum() - frame["Minutes"] * qualifying
    scale = np.where(frame["Season"].eq(2025), FBREF_TO_FPL[pos], 1.0)
    old = season.reindex(pd.MultiIndex.from_arrays([frame["Season"] - 1, frame["Player"]])).fillna(0).to_numpy()
    mean = role.reindex(pd.MultiIndex.from_arrays([frame["Season"] - 1, frame["Last_Role"]])).to_numpy() * scale
    top = counts + LAST_SEASON_WEIGHT * old[:, 0] * scale + PRIOR_MATCHES * mean
    return top / ((minutes + LAST_SEASON_WEIGHT * old[:, 1]) / 90 + PRIOR_MATCHES)


def build():
    s = production_scope()
    logs = s["matchlogs"]
    extra = logs[[*KEYS, "Position_Detailed", "Data_Source", "Defensive_Contribution"]].rename(columns={"Position_Detailed": "Slot"})
    first = logs.groupby("Player")["Season"].min()
    out = {"cols": {p: s[c] for p, c in (("D", "DEF_FEATURE_COLS"), ("M", "MID_FEATURE_COLS"), ("F", "FWD_FEATURE_COLS"))},
           "priors": s["_PRIORS_BY_PLAYER"], "matches": len(logs)}
    for pos, name in (("D", "df_def"), ("M", "df_mid"), ("F", "df_fwd")):
        d = s[name].merge(extra, on=KEYS, how="left", validate="one_to_one")
        fpl = d["Data_Source"].eq("FPL_API")
        d["Count"] = np.where(fpl, d["Defensive_Contribution"], d["RawStat"]).astype(float)
        if d["Count"].isna().any():
            raise ValueError(f"{name}: {int(d['Count'].isna().sum())} rows without a count")
        d["Hit"] = d["Count"].ge(THRESHOLD[pos]).astype(float)
        d["Role"] = [role_of(v, pos) for v in d["Slot"]]
        d["Last_Slot"], d["Usual_Slot"] = served_slots(d)
        d["Last_Role"] = [role_of(v, pos) for v in d["Last_Slot"]]
        for prefix, column in (("Last", "Last_Slot"), ("Usual", "Usual_Slot")):
            dummies = pd.DataFrame([get_pos_dummies(v if isinstance(v, str) else np.nan, DETAIL[pos]) for v in d[column]], index=d.index)
            d[[f"{prefix}_{c}" for c in dummies]] = dummies
        for h in ((4, *HALF_LIVES) if pos != "D" else HALF_LIVES):
            d[f"EW{h}"] = recent_rate(d, h, out["priors"], int(d["Season"].max()))
            if pos == "D":
                d[f"EW{h}"] *= level_factors(d, s["DEF_LEVELS"], int(d["Season"].max()), h)[1]
        if pos == "D":
            d["EW4"] = d["RecentEWPer90"]
        d["plain"] = plain_average(d, pos)
        d["Arrival"] = d["Player"].map(first).eq(d["Season"])
        out[pos] = d
        print(pos, d.shape, "seasons", d["Season"].min(), d["Season"].max(), "plain missing 2022+", int(d.loc[d["Season"].ge(2022), "plain"].isna().sum()))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out


def load():
    """The saved frames; build() makes them again only when they are missing, so later weeks don't move the results."""
    return pickle.loads(CACHE.read_bytes()) if CACHE.is_file() else build()


if __name__ == "__main__":
    build()
