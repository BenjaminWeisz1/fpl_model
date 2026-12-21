"""The price logger's snapshot: one row per player, season and gameweek from bootstrap-static, files never replaced."""
import csv
import gzip
import io
from datetime import UTC, datetime

import pytest

from fpl_model.prices import log_prices


def bootstrap(players=log_prices.MIN_PLAYERS):
    events = [{"id": 1, "deadline_time": "2026-08-14T17:30:00Z", "is_current": False},
              {"id": 2, "deadline_time": "2026-08-21T17:30:00Z", "is_current": True}]
    elements = [{f: i if f == "id" else 0 for f in log_prices.PLAYER_FIELDS} for i in range(1, players + 1)]
    return {"events": events, "elements": elements, "total_players": 11_000_000}


FETCHED = datetime(2026, 12, 21, 1, 5, tzinfo=UTC)


def test_rows_carry_the_run_and_every_player():
    rows = log_prices.snapshot_rows(bootstrap(), FETCHED)
    assert len(rows) == log_prices.MIN_PLAYERS
    assert rows[0]["season"] == 2026 and rows[0]["current_event"] == 2 and rows[0]["fetched_utc"] == "2026-12-21T01:05:00Z"
    assert list(rows[0]) == [*log_prices.RUN_FIELDS, *log_prices.PLAYER_FIELDS, *log_prices.PROJECTION_FIELDS]


def test_projections_spread_by_offset():
    element = {"price_change_projections": [{"offset": 1, "projected_percent": "-101.0", "likelihood": -5},
                                            {"offset": 0, "projected_percent": "-97.0", "likelihood": -4}]}
    columns = log_prices.projection_columns(element)
    assert columns["proj0_percent"] == "-97.0" and columns["proj1_likelihood"] == -5 and columns["proj2_percent"] is None


def test_a_short_answer_is_refused():
    with pytest.raises(ValueError):
        log_prices.snapshot_rows(bootstrap(players=10), FETCHED)


def test_file_round_trips_and_is_never_replaced(tmp_path):
    target = log_prices.write_snapshot(tmp_path, bootstrap(), FETCHED)
    assert target == tmp_path / "2026" / "20261221T010500Z.csv.gz"
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(target.read_bytes()).decode("utf-8"))))
    assert len(rows) == log_prices.MIN_PLAYERS and rows[-1]["id"] == str(log_prices.MIN_PLAYERS)
    with pytest.raises(FileExistsError):
        log_prices.write_snapshot(tmp_path, bootstrap(), FETCHED)
