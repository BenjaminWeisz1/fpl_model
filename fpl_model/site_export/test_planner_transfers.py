"""Tests for the Planner page's transfers (site/transfers.js), run in node; skipped where node isn't installed."""
import json
import random
import shutil
import subprocess
from collections import Counter

import pytest

from fpl_model import paths

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node isn't installed")
POSITIONS = "GGDDDDDMMMMMFFF"
# 0-14 are the squad; everyone else can be bought. Eight clubs, prices in £m.
PLAYERS = {i: {"pos": POSITIONS[i % 15], "team": f"T{i % 8}", "now": 4 + (i * 7 % 50) / 10} for i in range(75)}


def run(script, **values):
    """Run a script with Transfers and the given values loaded; returns the JSON it prints."""
    code = f"const Transfers = require({json.dumps(str(paths.SITE / 'transfers.js'))});\n"
    code += "".join(f"const {name} = {json.dumps(value)};\n" for name, value in values.items())
    done = subprocess.run([NODE, "-e", code + script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def plan(weeks, bank=0, fts=1, held=None):
    """The weeks after a list of transfers; a sold player sells for £0.1m less than his price unless `held` says so."""
    held = held or [[i, round(PLAYERS[i]["now"] * 10) - 1] for i in range(15)]
    return run("console.log(JSON.stringify(Transfers.run({held: new Map(held), bank, fts}, weeks, (id) => players[id])));",
               weeks=weeks, bank=bank, fts=fts, held=held, players=PLAYERS)


def edit(call, moves):
    return run(f"console.log(JSON.stringify(Transfers.{call}));", moves=moves)


def move(out, into):
    return {"out": out, "in": into}


def test_matches_a_separate_count_of_squad_bank_and_free_transfers():
    rng = random.Random(4)
    for _ in range(12):
        held = {i: round(PLAYERS[i]["now"] * 10) - rng.randint(0, 5) for i in range(15)}
        bank, fts = rng.randint(0, 60), rng.randint(1, 5)
        opening, weeks, expected = [list(x) for x in held.items()], [], []
        start_bank, start_fts = bank, fts
        for _ in range(8):
            chip = rng.choice([None, None, None, "wc", "bb", "tc"])
            moves = []
            for out in rng.sample(sorted(held), rng.choice([0, 0, 1, 2, 3])):
                into = rng.choice([p for p in PLAYERS if PLAYERS[p]["pos"] == PLAYERS[out]["pos"] and p not in held
                                   and p not in [m[k] for m in moves for k in ("in", "out")]])
                moves.append(move(out, into))
            for m in moves:
                bank += held.pop(m["out"]) - round(PLAYERS[m["in"]]["now"] * 10)
                held[m["in"]] = round(PLAYERS[m["in"]]["now"] * 10)
            weeks.append({"chip": chip, "moves": moves})
            hits = 0 if chip == "wc" else max(0, len(moves) - fts)
            clubs = Counter(PLAYERS[p]["team"] for p in held)
            expected.append((sorted(held), bank, fts, hits, {t: n for t, n in clubs.items() if n > 3}))
            if chip != "wc":
                fts = min(5, max(1, fts - len(moves) + 1))
        got = plan(weeks, start_bank, start_fts, opening)
        assert [(sorted(w["squad"]), w["bank"], w["fts"], w["hits"], {c["team"]: c["count"] for c in w["crowded"]}) for w in got] == expected


def test_a_free_hit_squad_lasts_one_week():
    target = [15, *range(1, 15)]
    before, during, after = plan([{"moves": []}, {"chip": "fh", "target": target}, {"moves": []}], bank=100)
    assert sorted(during["squad"]) == sorted(target) and during["made"] == [move(0, 15)] and during["hits"] == 0
    assert during["bank"] == 100 + 39 - round(PLAYERS[15]["now"] * 10)  # what the Free Hit leaves
    assert after["squad"] == before["squad"] and after["bank"] == before["bank"] == 100 and after["fts"] == during["fts"] == 2


def test_a_player_taken_out_stays_until_he_is_replaced():
    first, second = plan([{"moves": [move(3, None)]}, {"moves": []}], bank=5)
    sale = round(PLAYERS[3]["now"] * 10) - 1
    assert first["open"] == [3] and 3 in first["squad"] and first["bank"] == 5 + sale and first["hits"] == 0
    assert 3 in second["squad"] and second["bank"] == 5 and second["fts"] == 2


def test_later_transfers_an_edit_made_impossible_are_skipped():
    # 3 -> 18 is no longer made, so 18 can't be sold; and 20 can't be bought twice.
    weeks = plan([{"moves": [move(5, 20)]}, {"moves": [move(18, 33)]}, {"moves": [move(4, 20)]}])
    assert [w["skipped"] for w in weeks] == [[], [move(18, 33)], [move(4, 20)]]
    assert weeks[2]["fts"] == 2 and sorted(weeks[2]["squad"]) == sorted({*range(15), 20} - {5})


def test_editing_a_weeks_transfers():
    assert edit("takeOut(moves, 7)", [move(1, 15)]) == [move(1, 15), move(7, None)]
    assert edit("takeOut(moves, 22)", [move(7, 22)]) == [move(7, None)]  # reopens the transfer that bought him
    assert edit("bringIn(moves, 7, 22)", [move(7, None)]) == [move(7, 22)]
    assert edit("bringIn(moves, 8, 7)", [move(7, 22), move(8, None)]) == [move(8, 22)]  # 7 was never sold
    assert edit("bringIn(moves, 8, 7)", [move(7, None), move(8, None)]) == [move(8, None)]
    assert edit("undo(moves, 7)", [move(7, 22), move(8, 23)]) == [move(8, 23)]
