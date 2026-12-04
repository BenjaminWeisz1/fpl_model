"""
EDA charts, on demand -- not part of the weekly pipeline (CHANGELOG §267).

Rebuilds the EDA-only Sofascore tables from the frozen cache (keeper seasons,
finishing seasons, set-piece events and on-pitch minutes), then draws:

    images/set_pieces/     set-piece xA/90 top 30; teams by set-piece xG conceded
    images/goalkeepers/    starting keepers' shot-stopping
    images/finishing/      finishing top 30, midfielders, forwards

None of it feeds a model. The charts pick players with minutes.csv and
predicted_points.csv, so run it after part 2 for an up-to-date selection, and
after the Sofascore player pages you want are imported (`sofascore_keepers plan`,
`sofascore_finishing plan`; SOFASCORE.md).

Run locally (from anywhere -- paths are resolved relative to this file):
    python run_eda.py
"""
import sys

from pipeline_stages import SCRIPTS, run_pipeline

STAGES = [
    {
        "label": "Sofascore EDA tables (keepers, finishing, set pieces)",
        "script": SCRIPTS / "fetch" / "sofascore_weekly.py",
        "args": ["eda-tables"],
        "summary_files": ["sofascore_keeper_seasons.csv", "sofascore_player_finishing_seasons.csv",
                          "sofascore_set_piece_events.csv"],
    },
    {
        "label": "Set-piece creators chart",
        "script": SCRIPTS / "eda" / "set_piece_takers.py",
        "summary_files": [],
    },
    {
        "label": "Goalkeeper shot-stopping chart",
        "script": SCRIPTS / "eda" / "keeper_shot_stopping.py",
        "summary_files": [],
    },
    {
        "label": "Finishing charts",
        "script": SCRIPTS / "eda" / "player_finishing.py",
        "summary_files": [],
    },
]


if __name__ == "__main__":
    sys.exit(run_pipeline("FPL EDA charts (on demand)", STAGES))
