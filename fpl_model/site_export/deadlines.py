"""The gameweek deadlines the website reads (site/data/deadlines.json), so its pages drop weeks whose deadline has
passed and say how old their data is (user request 2026-12-14, §289).

Written by part 3 (export_site_data.py) and again by every public build (build_public_site.py) from
gameweek_deadlines.csv, which part 1 refreshes. A build after a deadline therefore hides that week even when part 3
hasn't run since.
"""
import pandas as pd

from fpl_model import paths


def payload(data=None):
    """{"deadlines": {"<gameweek>": "<ISO UTC>"}} for every gameweek with a deadline."""
    data = paths.CURRENT if data is None else data
    table = pd.read_csv(paths.current_file("gameweek_deadlines.csv", root=data), encoding="utf-8-sig", dtype=str,
                        keep_default_na=False)
    table = table[table["Deadline_UTC"].str.strip().ne("")]
    return {"deadlines": {str(int(g)): d.strip() for g, d in zip(table["Gameweek"], table["Deadline_UTC"], strict=True)}}
