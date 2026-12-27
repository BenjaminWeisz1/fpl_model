import re

import pytest

from fpl_model import paths
from fpl_model.site_export.build_public_site import ASSETS, SOLVER_ASSETS, add_solver_api, strip_edits, strip_solver

API = {"api": "https://fpl-solver-api-abc.europe-west1.run.app/", "solve": "https://fpl-solver-run-abc.europe-west1.run.app",
       "solves_at_once": 2}


def test_strip_solver_removes_every_solver_piece():
    html = (paths.SITE / "index.html").read_text(encoding="utf-8")
    out = strip_solver(html)
    assert "solver" not in out.lower() and "planner" not in out.lower()
    assert "lineup.js" not in out and "transfers.js" not in out and "kits.js" not in out
    assert 'id="view-fixtures"' in out and '<script src="app.js"></script>' in out


def test_add_solver_api_sets_the_addresses_before_solver_js():
    html = (paths.SITE / "index.html").read_text(encoding="utf-8")
    out = add_solver_api(html, API)
    config = '<script>window.SOLVER_API = {"api": "https://fpl-solver-api-abc.europe-west1.run.app", ' \
             '"solve": "https://fpl-solver-run-abc.europe-west1.run.app", "solves_at_once": 2};</script>'
    assert out.index(config) < out.index('<script src="solver.js"></script>')
    assert 'id="view-solver"' in out and out.count("window.SOLVER_API") == 1


def test_add_solver_api_refuses_plain_http():
    html = (paths.SITE / "index.html").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        add_solver_api(html, {**API, "solve": "http://localhost:8080"})


def test_the_public_copy_has_no_editing():
    html = (paths.SITE / "index.html").read_text(encoding="utf-8")
    assert "edits.js" in html and "edits.js" not in strip_edits(html)
    assert "edits.js" not in ASSETS + SOLVER_ASSETS


def test_the_font_is_served_from_the_site():
    html = (paths.SITE / "index.html").read_text(encoding="utf-8")
    css = (paths.SITE / "style.css").read_text(encoding="utf-8")
    used = set(re.findall(r'url\("(fonts/[^"]+)"\)', css)) | set(re.findall(r'href="(fonts/[^"]+)"', html))
    assert used and used <= set(ASSETS)
    assert all((paths.SITE / name).exists() for name in ASSETS)
    assert "googleapis" not in html + css and "gstatic" not in html + css
