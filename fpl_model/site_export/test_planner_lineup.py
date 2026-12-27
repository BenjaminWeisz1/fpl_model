"""Tests for the Planner page's scripts (site/lineup.js, site/kits.js), run in node; skipped where node isn't installed."""
import itertools
import json
import random
import shutil
import subprocess

import pytest

from fpl_model import paths

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node isn't installed")
SQUAD = [{"id": i, "pos": pos} for i, pos in enumerate("GGDDDDDMMMMMFFF")]


def run(script):
    """Run a script with Lineup loaded; returns the JSON it prints."""
    code = f"const Lineup = require({json.dumps(str(paths.SITE / 'lineup.js'))});\n{script}"
    done = subprocess.run([NODE, "-e", code], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def best(cases, chip=None):
    return run(f"const squad = {json.dumps(SQUAD)}, cases = {json.dumps(cases)};\n"
               f"console.log(JSON.stringify(cases.map((c) => Lineup.best(squad, (id) => c[id], {json.dumps(chip)}))))")


def legal(ids):
    counts = [sum(SQUAD[i]["pos"] == pos for i in ids) for pos in "GDMF"]
    return counts[0] == 1 and counts[1] >= 3 and counts[2] >= 2 and counts[3] >= 1


ELEVENS = [ids for ids in itertools.combinations(range(15), 11) if legal(ids)]


def test_the_eleven_is_the_best_of_every_legal_one():
    rng = random.Random(1)
    cases = [[round(rng.uniform(0, 7), 2) for _ in SQUAD] for _ in range(15)] + [[0] * 15]  # a blank week for all
    for points, week in zip(cases, best(cases), strict=True):
        assert legal(week["lineup"])
        assert sum(points[i] for i in week["lineup"]) == pytest.approx(max(sum(points[i] for i in ids) for ids in ELEVENS))
        top = sorted((points[i] for i in week["lineup"]), reverse=True)
        assert [points[week["captain"]], points[week["vice"]]] == top[:2] and week["captain"] != week["vice"]
        assert week["xp"] == pytest.approx(sum(points[i] for i in week["lineup"]) + top[0])
        assert sorted(week["lineup"] + week["bench"]) == list(range(15)) and SQUAD[week["bench"][0]]["pos"] == "G"
        others = [points[i] for i in week["bench"][1:]]
        assert others == sorted(others, reverse=True)


def test_chips_change_the_points_not_the_eleven():
    points = [float(i) for i in range(15)]
    boost, triple = best([points], "bb")[0], best([points], "tc")[0]
    usual = best([points])[0]
    assert (boost["lineup"], boost["bench"]) == (usual["lineup"], usual["bench"]) and boost["xp"] == sum(points) + 14
    assert triple["xp"] == best([points])[0]["xp"] + 14


def test_substitutions_are_exactly_the_legal_ones():
    rng = random.Random(2)
    weeks = best([[rng.random() for _ in SQUAD] for _ in range(12)])
    found = run(f"const squad = {json.dumps(SQUAD)}, weeks = {json.dumps(weeks)}, pos = (id) => squad[id].pos;\n"
                "console.log(JSON.stringify(weeks.map((w) => squad.map((p) => Lineup.partners(w, p.id, pos)))))")
    for week, partners in zip(weeks, found, strict=True):
        lineup, bench = set(week["lineup"]), week["bench"]
        for player in range(15):
            if player in lineup:
                expected = {on for on in bench if legal(lineup - {player} | {on})}
            else:
                expected = {off for off in lineup if legal(lineup - {off} | {player})}
                if SQUAD[player]["pos"] != "G":
                    expected |= set(bench[1:]) - {player}
            assert set(partners[player]) == expected


def test_swap_and_armbands():
    out = run("const week = {lineup: [1, 2, 3], bench: [4, 5, 6]}, points = (id) => id;\nconsole.log(JSON.stringify(["
              "Lineup.swap(week, 2, 5), Lineup.swap(week, 5, 2), Lineup.swap(week, 4, 6), "
              "Lineup.armbands([1, 2, 3], 1, 2, points), Lineup.armbands([5, 2, 3], 1, 2, points), "
              "Lineup.armbands([1, 5, 3], 1, 2, points), Lineup.armbands([3, 4, 5], 1, 2, points)]))")
    dropped = {"lineup": [1, 5, 3], "bench": [4, 2, 6]}
    assert out[:3] == [dropped, dropped, {"lineup": [1, 2, 3], "bench": [6, 5, 4]}]
    assert out[3:] == [{"captain": 1, "vice": 2}, {"captain": 2, "vice": 5}, {"captain": 1, "vice": 5}, {"captain": 5, "vice": 4}]


def test_choosing_an_armband():
    out = run("const now = {captain: 1, vice: 2};\nconsole.log(JSON.stringify([[3, 'captain'], [2, 'captain'], [3, 'vice'], "
              "[1, 'vice']].map(([id, which]) => Object.values(Lineup.giveArmband(now, id, which)))))")
    assert out == [[3, 2], [2, 1], [1, 3], [2, 1]]


def test_a_chosen_line_up_after_transfers():
    """Newcomers take the places of the players of their position who left, on the pitch or the bench."""
    out = run("const pos = (id) => 'GDMF'[Math.floor(id / 10)];\n"
              "console.log(JSON.stringify(Lineup.fit({lineup: [1, 11, 12, 21, 31], bench: [2, 13, 22]}, [1, 2, 11, 14, 13, 23, 22, 31], pos)))")
    assert out == {"lineup": [1, 11, 14, 23, 31], "bench": [2, 13, 22]}
