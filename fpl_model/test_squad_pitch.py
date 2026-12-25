"""Tests for the squad-on-a-pitch chart (squad_pitch.py)."""
import pandas as pd

from fpl_model.squad_pitch import _pattern, draw_squad, load_kits


def test_every_kit_of_the_planner_page_can_be_drawn():
    kits = load_kits()
    assert len(kits) == 22   # twenty clubs, the keeper's shirt and the plain one
    for _body, _sleeves, _trim, *pattern in kits.values():
        assert not pattern or _pattern(pattern[0][0], pattern[0][1:])


def test_a_squad_with_a_double_a_blank_and_an_unknown_club_is_saved(tmp_path):
    fixtures = [["HUL (H)"], [], ["HUL (H)", "MUN (A) 6%"]]
    squad = pd.DataFrame([{"Player": f"P{i}", "Pos": pos, "Team": "XXX" if i == 3 else "CRY", "Points": i / 2,
                           "Armband": "C" if i == 10 else "", "Fixtures": fixtures[i % 3]}
                          for i, pos in enumerate("GDDDMMMMFFFGDDM")])
    path = tmp_path / "squad.png"
    draw_squad(squad[:11], squad[11:], lambda points: "#FFEB84", "Gameweek 1", "Free Hit", [("50.0", "Points")], path)
    assert path.stat().st_size > 10_000
