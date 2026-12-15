"""Tests for the FotMob re-pull (fetch_fotmob_matches.repull, repull_page; §290): pages of provisional gameweeks are
fetched again, replaced only when their parsed rows change, and a gameweek leaves the list after its first re-pull
once FPL has checked it. No network: downloads are faked from a saved page.
python -m pytest fpl_model/fetch/test_fotmob_repull.py"""
import json
import re
import shutil

import pytest

from fpl_model.fetch import fetch_fotmob_matches as fm

SEASON = 2026
PAGE = next(iter(sorted((fm.RAW / str(SEASON)).glob("*.html"))), None) if (fm.RAW / str(SEASON)).exists() else None
pytestmark = pytest.mark.skipif(PAGE is None, reason="needs a saved FotMob page")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A one-page FotMob cache in tmp_path; downloads return what `served` holds."""
    monkeypatch.setattr(fm, "RAW", tmp_path)
    folder = tmp_path / str(SEASON)
    folder.mkdir()
    shutil.copy2(PAGE, folder / PAGE.name)
    served = {"html": PAGE.read_text(encoding="utf-8")}
    monkeypatch.setattr(fm, "download_page", lambda match_id, score: served["html"])
    return folder, served


def with_first_shot_xg(html, xg):
    """The page with its first shot-map shot's xG set to xg."""
    m = re.search(r'(<script id="__NEXT_DATA__"[^>]*>)(.*?)(</script>)', html, re.S)
    data = json.loads(m.group(2))
    shots = data["props"]["pageProps"]["content"]["shotmap"]["shots"]
    if not shots:
        pytest.skip("page has no shot to alter")
    shots[0]["expectedGoals"] = xg
    return html[:m.start(2)] + json.dumps(data) + html[m.end(2):]


def test_an_unchanged_page_is_not_saved_again(cache):
    folder, _ = cache
    assert fm.repull_page(PAGE.stem, SEASON, None, "20261214T000000Z") is None
    assert sorted(p.name for p in folder.rglob("*")) == [PAGE.name]


def test_a_corrected_page_replaces_the_cache_and_the_old_one_is_kept(cache):
    folder, served = cache
    old = PAGE.read_text(encoding="utf-8")
    served["html"] = with_first_shot_xg(old, 0.123)  # FotMob revises one shot's xG
    change = fm.repull_page(PAGE.stem, SEASON, None, "20261214T000000Z")
    assert change and "shots: 1 changed or removed, 1 changed or added" in change
    assert (folder / PAGE.name).read_text(encoding="utf-8") == served["html"]
    assert (folder / fm.SUPERSEDED / f"{PAGE.stem}_20261214T000000Z.html").read_text(encoding="utf-8") == old
    assert not list(folder.glob("*.part"))


def run_repull(tmp_path, monkeypatch, listed, fpl_listed, checked, fetched_pairs=()):
    """repull() over two matches (GW14, GW15) with a fake page re-fetch; returns the pages re-pulled and the list."""
    own, fpl = tmp_path / "own.json", tmp_path / "fpl.json"
    for path, gws in ((own, listed), (fpl, fpl_listed)):
        path.write_text(json.dumps({"season": SEASON, "gameweeks": gws}), encoding="utf-8")
    monkeypatch.setattr(fm, "match_rounds", lambda season: {("A", "B"): 14, ("C", "D"): 15})
    monkeypatch.setattr(fm.time, "sleep", lambda s: None)
    pulled = []
    monkeypatch.setattr(fm, "repull_page", lambda match_id, season, score, stamp: pulled.append(match_id))
    ids = {("A", "B"): "1", ("C", "D"): "2"}
    fm.repull(SEASON, ids, {p: "1 - 0" for p in ids}, set(fetched_pairs), throttle=False, checked=checked,
              provisional_file=own, fpl_file=fpl)
    return pulled, json.loads(own.read_text(encoding="utf-8"))["gameweeks"]


def test_fpl_provisional_gameweeks_are_re_pulled_and_listed(tmp_path, monkeypatch):
    pulled, listed = run_repull(tmp_path, monkeypatch, [], [15], {14: True, 15: False})
    assert pulled == ["2"] and listed == [15]


def test_a_checked_gameweek_gets_one_last_re_pull_then_leaves(tmp_path, monkeypatch):
    pulled, listed = run_repull(tmp_path, monkeypatch, [15], [], {14: True, 15: True})
    assert pulled == ["2"] and listed == []


def test_a_page_fetched_this_run_is_listed_but_not_re_pulled(tmp_path, monkeypatch):
    pulled, listed = run_repull(tmp_path, monkeypatch, [], [], {14: True, 15: False}, fetched_pairs=[("C", "D")])
    assert pulled == [] and listed == [15]


def test_a_failed_re_pull_keeps_the_gameweek_listed(tmp_path, monkeypatch):
    def fail(match_id, season, score, stamp):
        raise ValueError("FotMob down")
    own, fpl = tmp_path / "own.json", tmp_path / "fpl.json"
    own.write_text(json.dumps({"season": SEASON, "gameweeks": [15]}), encoding="utf-8")
    monkeypatch.setattr(fm, "match_rounds", lambda season: {("C", "D"): 15})
    monkeypatch.setattr(fm.time, "sleep", lambda s: None)
    monkeypatch.setattr(fm, "repull_page", fail)
    fm.repull(SEASON, {("C", "D"): "2"}, {("C", "D"): "1 - 0"}, set(), throttle=False, checked={15: True},
              provisional_file=own, fpl_file=fpl)
    assert json.loads(own.read_text(encoding="utf-8"))["gameweeks"] == [15]
