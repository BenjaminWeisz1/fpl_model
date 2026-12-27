"""Part 3, optional: build the public copy of the website for Cloudflare Pages.

    python -m fpl_model.site_export.build_public_site [--no-solver]

Run after run_site_export.py (it reads site/data/*.json, which part 3 writes). Writes data/site_public/, a plain
static folder: index.html, the assets, data/*.json, plus _headers (no caching of the data, no search indexing;
the format Cloudflare Pages reads) and robots.txt. Upload that folder as the Cloudflare Pages project's new
deployment, served at https://benjamins-fpl-model.pages.dev/ (or `npx wrangler pages deploy data/site_public
--project-name benjamins-fpl-model --branch main`). The site moved there from Netlify on 2026-12-14 (§291).

The Solver tab is kept when the Solver is on Google Cloud Run (§283): tools/deploy_solver.py writes the two services'
addresses and how many solves can run at once to data/cloud/solver_api.json, and this build puts them in the page as
window.SOLVER_API, which solver.js
calls instead of site/server.py. Without that file, or with --no-solver, the Solver and Planner tabs (the Planner loads
teams through the same services), sections and scripts are removed,
and the build fails loudly if index.html no longer has the pieces it removes, so a layout change can't ship them
silently.
"""
import json
import re
import shutil
import sys

from fpl_model import paths
from fpl_model.site_export import deadlines

OUT = paths.DATA / "site_public"
FONTS = ["fonts/inter-latin.woff2", "fonts/inter-latin-ext.woff2", "fonts/inter-OFL.txt"]
ASSETS = ["style.css", "heatmap.js", "app.js", *FONTS]
SOLVER_ASSETS = ["lineup.js", "transfers.js", "chips.js", "kits.js", "planner.js", "solver.js"]
# The local site's editable figures need its server, so their script never goes up; the pages then have none.
EDITS_SCRIPT = re.compile(r'[ \t]*<script src="edits\.js"></script>\n')
SOLVER_API_FILE = paths.CLOUD / "solver_api.json"

# (label, pattern) pairs; each must match exactly once in index.html.
SOLVER_PARTS = [
    ("navbar link", re.compile(r'[ \t]*<a href="#solver"[^>]*>Solver</a>\n')),
    ("view section", re.compile(r'[ \t]*<section id="view-solver".*?</section>\n', re.S)),
    ("Planner navbar link", re.compile(r'[ \t]*<a href="#planner"[^>]*>Planner</a>\n')),
    ("Planner view section", re.compile(r'[ \t]*<section id="view-planner".*?</section>\n', re.S)),
    *((f"script tag ({name})", re.compile(rf'[ \t]*<script src="{re.escape(name)}"></script>\n')) for name in SOLVER_ASSETS),
]
SOLVER_SCRIPT = re.compile(r'([ \t]*)<script src="solver\.js"></script>\n')

HEADERS = """/data/*
  Cache-Control: no-cache
/*
  X-Robots-Tag: noindex, nofollow
"""

ROBOTS = "User-agent: *\nDisallow: /\n"


def strip_solver(html):
    """Return index.html without the Solver and Planner tabs, sections and scripts."""
    for label, pattern in SOLVER_PARTS:
        html, n = pattern.subn("", html)
        if n != 1:
            raise SystemExit(f"index.html: expected one Solver {label}, found {n}; update SOLVER_PARTS")
    return html


def strip_edits(html):
    """Return index.html without the local site's editing script."""
    html, n = EDITS_SCRIPT.subn("", html)
    if n != 1:
        raise SystemExit(f"index.html: expected one edits.js script tag, found {n}")
    return html


def add_solver_api(html, api):
    """Return index.html with window.SOLVER_API (the cloud services' addresses and how many solves can run at once) set
    just before solver.js loads."""
    urls = [api.get("api"), api.get("solve")]
    if set(api) != {"api", "solve", "solves_at_once"} or not all(str(u).startswith("https://") for u in urls) \
            or not isinstance(api["solves_at_once"], int) or api["solves_at_once"] < 1:
        raise SystemExit(f"{SOLVER_API_FILE}: expected https 'api' and 'solve' addresses and 'solves_at_once', found {api}")
    config = json.dumps({"api": api["api"].rstrip("/"), "solve": api["solve"].rstrip("/"),
                         "solves_at_once": api["solves_at_once"]})
    html, n = SOLVER_SCRIPT.subn(lambda m: f"{m.group(1)}<script>window.SOLVER_API = {config};</script>\n{m.group(0)}", html)
    if n != 1:
        raise SystemExit(f"index.html: expected one solver.js script tag, found {n}")
    return html


def solver_api():
    """The deployed services' addresses, or None when the Solver isn't on Cloud Run."""
    if not SOLVER_API_FILE.exists():
        return None
    record = json.loads(SOLVER_API_FILE.read_text(encoding="utf-8"))
    if "solves_at_once" not in record:
        raise SystemExit(f"{SOLVER_API_FILE} predates solves_at_once: rerun python -m tools.deploy_solver")
    return {"api": record["api"], "solve": record["solve"], "solves_at_once": record["solves_at_once"]}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    src = paths.SITE
    data_files = sorted((src / "data").glob("*.json"))
    if not data_files:
        raise SystemExit("site/data has no JSON: run `python run_site_export.py --no-serve` first")
    api = None if "--no-solver" in argv else solver_api()
    assets = ASSETS + (SOLVER_ASSETS if api else [])
    # Overwrite in place: the repo sits in OneDrive, which locks a just-emptied folder while it syncs, so
    # deleting the tree fails (WinError 5). Only files left over from an earlier build are removed.
    for folder in ("data", "fonts"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    keep = {"index.html", "_headers", "robots.txt", *assets, *(f"data/{f.name}" for f in data_files), "data/deadlines.json"}
    for old in OUT.rglob("*"):
        if old.is_file() and old.relative_to(OUT).as_posix() not in keep:
            old.unlink()
    html = (src / "index.html").read_text(encoding="utf-8")
    html = strip_edits(html)
    html = add_solver_api(html, api) if api else strip_solver(html)
    (OUT / "index.html").write_text(html, encoding="utf-8", newline="\n")
    for name in assets:
        shutil.copy2(src / name, OUT / name)
    for f in data_files:
        shutil.copy2(f, OUT / "data" / f.name)
    # Fresh each build, so the pages drop a week whose deadline passed after part 3 ran.
    (OUT / "data" / "deadlines.json").write_text(json.dumps(deadlines.payload(), separators=(",", ":")), encoding="utf-8")
    (OUT / "_headers").write_text(HEADERS, encoding="utf-8", newline="\n")
    (OUT / "robots.txt").write_text(ROBOTS, encoding="utf-8", newline="\n")
    solver = f"with the Solver ({api['solve']})" if api else "without the Solver"
    print(f"Wrote {OUT} ({len(data_files)} data files), {solver}. Upload that folder to Cloudflare Pages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
