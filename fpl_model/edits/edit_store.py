"""The user's edits to the model, kept in data/site_edits/<season>/ (local website only).

Edits belong to the gameweek being planned. Once its deadline passes they are put away as GW<nn>.json, as last saved
before the deadline, and the next gameweek starts from the model's own figures; restore() brings the last ones back.

Edits are {"start": {"<FPL id>": {"<gameweek>": chance}},
           "players": {"<FPL id>": {"npg" | "assists" | "defcon" | "share": value}},
           "teams": {"<code>": {"attack" | "defense": goals per match, penalties included}}}.
"""
import json
import math
from pathlib import Path

LIMITS = {"start": (0, 1), "npg": (0, 3), "assists": (0, 3), "defcon": (0, .98), "share": (0, 1),
          "attack": (.1, 6), "defense": (.1, 6)}
PLAYER_STATS, TEAM_STATS = ("npg", "assists", "defcon", "share"), ("attack", "defense")
NAMES = {"start": "Start %", "npg": "NPG", "assists": "Assists", "defcon": "Defcon %", "share": "Penalty share",
         "attack": "Attack", "defense": "Defense"}
PERCENT = ("start", "defcon")


def empty_edits():
    return {"start": {}, "players": {}, "teams": {}}


def count(edits):
    """How many figures are edited; a player's start chances count once, however many weeks."""
    return len(edits["start"]) + sum(len(v) for part in ("players", "teams") for v in edits[part].values())


def checked(stat, value):
    """The value as a number, or None to go back to the model's. Raises ValueError with a message for the page."""
    if value is None:
        return None
    low, high = LIMITS[stat]
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or not low <= value <= high:
        scale = 100 if stat in PERCENT else 1
        raise ValueError(f"{NAMES[stat]} must be between {low * scale:g} and {high * scale:g}.")
    return float(value)


def changed(edits, change):
    """A copy of `edits` with one change: {"stat", "value", and "id" (with "weeks" for start) or "team"}."""
    edits = json.loads(json.dumps(edits))
    stat = change.get("stat")
    if stat not in LIMITS:
        raise ValueError(f"Unknown figure {stat!r}.")
    value = checked(stat, change.get("value"))
    part, owner = ("teams", str(change["team"])) if stat in TEAM_STATS else (
        "start" if stat == "start" else "players", str(int(change["id"])))
    row = edits[part].setdefault(owner, {})
    for key in [str(int(w)) for w in change["weeks"]] if stat == "start" else [stat]:
        if value is None:
            row.pop(key, None)
        else:
            row[key] = value
    if not row:
        del edits[part][owner]
    return edits


class EditStore:
    def __init__(self, folder):
        self.folder = Path(folder)

    def _read(self, name):
        path = self.folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _write(self, name, record):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=1), encoding="utf-8")
        temporary.replace(path)

    def load(self, gameweek):
        """This gameweek's edits; an earlier gameweek's are put away first."""
        record = self._read("current.json")
        if record is None:
            return empty_edits()
        if record["gameweek"] < gameweek:
            if count(record["edits"]):
                self._write(f"GW{record['gameweek']:02d}.json", record)
            (self.folder / "current.json").unlink()
            return empty_edits()
        return record["edits"]

    def save(self, gameweek, edits):
        if not count(edits):
            (self.folder / "current.json").unlink(missing_ok=True)
            return
        self._write("current.json", {"gameweek": gameweek, "edits": edits})

    def previous(self, gameweek):
        """The last put-away record from before `gameweek`, or None."""
        weeks = [int(p.stem[2:]) for p in self.folder.glob("GW*.json")]
        weeks = [w for w in weeks if w < gameweek]
        return self._read(f"GW{max(weeks):02d}.json") if weeks else None
