"""Tests for the weeks the Planner page lets a chip be played in (site/chips.js), run in node; skipped where node isn't
installed."""
import json
import shutil
import subprocess

import pytest

from fpl_model import paths
from fpl_model.optimizer import chips as chip_rules

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node isn't installed")
WINDOWS = {"wildcard": [(2, 19), (20, 38)], "freehit": [(2, 19), (20, 38)], "bboost": [(1, 19), (20, 38)], "3xc": [(1, 19), (20, 38)]}


def owned(**played):
    """FPL's chip list for a team; played: chip name (tc for 3xc) to the gameweeks it was played in."""
    played = {chip_rules.FPL_NAMES[c]: weeks for c, weeks in played.items()}
    out = []
    for name, windows in WINDOWS.items():
        for start, stop in windows:
            events = [gw for gw in played.get(name, []) if start <= gw <= stop]
            out.append({"name": name, "start_event": start, "stop_event": stop, "played_by_entry": events,
                        "status_for_entry": "played" if events else "available"})
    return out


def status(chips, planned=None, played=None):
    """{chip: {gw: status}} for GW1-38, with planned = {gw: chip}."""
    code = (f"const Chips = require({json.dumps(str(paths.SITE / 'chips.js'))});\n"
            f"const [owned, planned, played] = {json.dumps([chips, [{'gw': g, 'chip': c} for g, c in (planned or {}).items()], played])};\n"
            "const out = {}; for (const c of Object.keys(Chips.LABELS)) { out[c] = {};"
            " for (let gw = 1; gw <= 38; gw++) out[c][gw] = Chips.status(owned, c, gw, planned, played); }"
            "console.log(JSON.stringify(out));")
    done = subprocess.run([NODE, "-e", code], capture_output=True, text=True, encoding="utf-8", check=True)
    return {c: {int(gw): s for gw, s in weeks.items()} for c, weeks in json.loads(done.stdout).items()}


def test_open_weeks_match_the_solvers_rules():
    chips = owned(wc=[8], tc=[3])
    fpl = {"chips": [{"name": n, "start_event": a, "stop_event": b} for n, windows in WINDOWS.items() for a, b in windows]}
    for chip, weeks in status(chips).items():
        for gw, got in weeks.items():
            try:
                chip_rules.validate({chip: gw}, list(range(1, 39)), fpl, {"chips": chips})
                legal = True
            except ValueError:
                legal = False
            assert got["can"] == legal, (chip, gw)


def test_a_planned_chip_moves_within_its_half_of_the_season():
    got = status(owned(), {18: "wc"})["wc"]
    assert got[18]["on"] and got[18]["can"]
    assert got[19]["can"] and got[19]["from"] == [18]
    assert got[20]["can"] and got[20]["from"] == []


def test_free_hits_are_never_in_a_row():
    assert status(owned(), {19: "fh"})["fh"][20]["from"] == [19]
    assert status(owned(), {19: "fh"})["fh"][21]["from"] == []
    assert status(owned(), {20: "fh"})["fh"][19]["from"] == [20]
    used = status(owned(fh=[19]))["fh"]
    assert not used[20]["can"] and used[21]["can"]


def test_a_chip_already_played_this_week_is_fixed():
    got = status(owned(), {18: "bb"}, played=18)
    assert got["bb"][18] == {"on": True, "can": False, "from": [], "why": "played"}
    assert not any(got[c][18]["can"] for c in got)
    assert not got["bb"][19]["can"] and got["bb"][20]["can"]
    assert got["wc"][19]["can"]
