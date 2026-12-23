"""Preview the site from the planner branch with the main folder's data, before the branch is merged.

    cd C:\\Users\\bdwei\\fpl_planner
    python -u -X utf8 -m tools.preview_planner          # this computer: http://127.0.0.1:8768/
    python -u -X utf8 -m tools.preview_planner --lan    # also your phone, on the same Wi-Fi

This folder is a git worktree without data. The pages (site/) come from here; the weekly data and the solver come from
the main folder, which git names. The site data is exported afresh into this folder's site/data at each start, so
nothing in the main folder changes, except that a solve writes data/optimizer/site there as the local site does: don't
solve here and on the local site at the same time. Delete this module when the branch is merged.
"""
import contextlib
import importlib.util
import subprocess
import sys
import webbrowser
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from tools.preview_public_site import lan_address

HERE = Path(__file__).resolve().parents[1]
PORT = 8768


def main_folder():
    """The folder on the main branch: git lists it first."""
    listed = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout
    return Path(listed.splitlines()[0].removeprefix("worktree "))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    root = main_folder()
    if root == HERE:
        raise SystemExit("Run this from the planner folder, not the main one.")
    for name in [m for m in sys.modules if m.split(".")[0] == "fpl_model"]:  # this folder's copy, which has no data
        del sys.modules[name]
    sys.path.insert(0, str(root))
    from fpl_model.site_export import export_site_data
    export_site_data.OUT = HERE / "site" / "data"
    export_site_data.main()
    handler = load(root / "site" / "server.py", "main_site_server").Handler
    lan = "--lan" in sys.argv
    server = ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", PORT), partial(handler, directory=str(HERE / "site")))
    url = f"http://127.0.0.1:{PORT}/#planner"
    print(f"Planner preview: {url}  (Ctrl+C to stop)", flush=True)
    if lan:
        print(f"On your phone (same Wi-Fi): http://{lan_address()}:{PORT}/#planner", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
