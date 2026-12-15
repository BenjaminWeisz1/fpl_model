"""Tests for deadlines.py, the deadlines the website reads to drop past gameweeks (no production data):
python -m pytest fpl_model/site_export/test_deadlines.py"""
from fpl_model import paths
from fpl_model.site_export import deadlines


def test_payload_maps_each_gameweek_to_its_deadline_and_skips_blanks(tmp_path):
    file = paths.current_file("gameweek_deadlines.csv", root=tmp_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("﻿Gameweek,Deadline_UTC\n15,2026-12-12T11:00:00Z\n16,2026-12-19T11:00:00Z\n17,\n",
                    encoding="utf-8")
    assert deadlines.payload(tmp_path) == {"deadlines": {"15": "2026-12-12T11:00:00Z", "16": "2026-12-19T11:00:00Z"}}
