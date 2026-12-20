"""Append every league penalty that penalty_log.csv lacks, from Understat (to 2025/26) and FotMob (from 2026/27).

A penalty is a shot with situation "Penalty", scored when it ended in a goal. Understat's cached match pages are
mapped to project names through understat_match_positions.csv and player_match_positions.csv; FotMob's shots
(fotmob_shots.csv) are already keyed to project names. Additions are audited in penalty_log_understat_additions.csv
and penalty_log_fotmob_additions.csv; then penalty_reconcile rewrites PK, PKatt and NPG in player_match_stats.csv
and match_results.csv from the log. Part-1 stage, after fetch_fotmob_matches and build_position_crosswalk.

The log is the single source of truth and is only ever appended to: a log row the source lacks is kept and
reported, an unmappable penalty is reported and skipped, and a changed taker or outcome is held for a hand fix
(§73, §75, §197, §290).

    python -m fpl_model.fetch.penalty_log_understat [--dry-run]
"""
import argparse
import json
from datetime import UTC, datetime

import pandas as pd

from fpl_model import paths
from fpl_model.fetch import penalty_reconcile
from fpl_model.fetch.fetch_fotmob_matches import FIRST_SEASON as FOTMOB_FIRST_SEASON
from fpl_model.fetch.fetch_fotmob_matches import SHOTS_OUT as FOTMOB_SHOTS

MATCH_CACHE = paths.RAW / "understat" / "matches"
POSITIONS_FILE = paths.current_file("understat_match_positions.csv", root=paths.CURRENT)
CROSSWALK_FILE = paths.current_file("player_match_positions.csv", root=paths.CURRENT)
ADDITIONS_FILE = paths.current_file("penalty_log_understat_additions.csv", root=paths.CURRENT)
FOTMOB_ADDITIONS_FILE = paths.current_file("penalty_log_fotmob_additions.csv", root=paths.CURRENT)
KEY = ["Season", "Team", "Opponent", "Venue", "Player", "Scored"]
MATCH = ["Season", "Team", "Opponent", "Venue"]


def understat_penalties(first_season=penalty_reconcile.FIRST_FPL_SEASON):
    """Return every Understat penalty from first_season until FotMob takes over, with project names where mappable."""
    positions = pd.read_csv(POSITIONS_FILE, encoding="utf-8-sig", low_memory=False)
    positions = positions[(positions["Season"] >= first_season) & (positions["Season"] < FOTMOB_FIRST_SEASON)]
    sides = positions[["Season", "MatchID_Understat", "Player_ID_Understat", "Team", "Opponent", "Venue"]] \
        .drop_duplicates(["MatchID_Understat", "Player_ID_Understat"])
    rows = []
    for match_id in sorted(positions["MatchID_Understat"].unique()):
        path = MATCH_CACHE / f"{match_id}.json"
        if not path.exists():
            continue
        shots = json.loads(path.read_text(encoding="utf-8"))["shots"]
        for s in shots["h"] + shots["a"]:
            if s["situation"] == "Penalty":
                rows.append({"MatchID_Understat": int(match_id), "Player_ID_Understat": int(s["player_id"]),
                             "Understat_Player": s["player"], "Minute": int(s["minute"]),
                             "Scored": s["result"] == "Goal"})
    pens = pd.DataFrame(rows, columns=["MatchID_Understat", "Player_ID_Understat", "Understat_Player", "Minute", "Scored"])
    pens = pens.merge(sides, on=["MatchID_Understat", "Player_ID_Understat"], how="left")
    crosswalk = pd.read_csv(CROSSWALK_FILE, encoding="utf-8-sig", low_memory=False)
    crosswalk = crosswalk[["Season", "Team", "Opponent", "Venue", "Player_ID_Understat", "Player"]] \
        .drop_duplicates(["Season", "Team", "Opponent", "Venue", "Player_ID_Understat"])
    return pens.merge(crosswalk, on=["Season", "Team", "Opponent", "Venue", "Player_ID_Understat"], how="left")


def fotmob_penalties():
    """Return every FotMob penalty from FOTMOB_FIRST_SEASON on; fetch_fotmob_matches already keys players to project names."""
    s = pd.read_csv(FOTMOB_SHOTS, encoding="utf-8-sig", low_memory=False)
    s = s[(s["Season"] >= FOTMOB_FIRST_SEASON) & (s["Situation"] == "Penalty")]
    return pd.DataFrame({"MatchID_FotMob": s["MatchID_FotMob"].astype(int), "FotMob_Player": s["Player_FotMob"],
                         "Minute": s["Minute"].astype(float).astype(int), "Scored": s["Event_Type"] == "Goal",
                         "Season": s["Season"], "Team": s["Team"], "Opponent": s["Opponent"], "Venue": s["Venue"],
                         "Player": s["Player"]})


def compare(log, pens, id_col="MatchID_Understat", name_col="Understat_Player"):
    """Compare the log with a source's penalties, counting repeats of the same key.

    Args:
        log: penalty_log.csv with Venue and a boolean Scored.
        pens: The source's penalties (understat_penalties or fotmob_penalties).
        id_col: The source's match id column.
        name_col: The source's player name column.

    Returns:
        (rows to append, log rows the source lacks, penalties with no project player).
    """
    log = log.copy()
    log["Player"] = log["Player"].replace(penalty_reconcile.ALIASES)
    seasons = set(pens["Season"].dropna())
    log = log[log["Season"].isin(seasons)]
    unmapped = pens[pens["Player"].isna()]
    pens = pens.dropna(subset=["Player"]).copy()
    pens["Season"] = pens["Season"].astype(int)
    have = log.groupby(KEY).size()
    want = pens.groupby(KEY).size()
    counts = pd.concat([have.rename("log"), want.rename("source")], axis=1).fillna(0).astype(int)
    add, extra = [], []
    for key, row in counts.iterrows():
        source = pens.set_index(KEY).loc[[key]] if row["source"] else None
        for i in range(row["source"] - row["log"]):
            add.append(dict(zip(KEY, key)) | {id_col: int(source[id_col].iloc[i]),
                                               "Minute": int(source["Minute"].iloc[i]),
                                               name_col: source[name_col].iloc[i]})
        if row["log"] > row["source"]:
            extra.append(dict(zip(KEY, key)) | {"log": int(row["log"]), "source": int(row["source"])})
    return pd.DataFrame(add), extra, unmapped



def hold_corrections(add, extra):
    """Split additions into those to make and those held for a hand fix.

    An addition in a match where the log also has a penalty the source no longer shows is a correction (the taker or
    outcome changed, for example in FotMob's re-pull). Appending it would count the penalty twice (§290).

    Args:
        add: Rows to append, from compare.
        extra: Log rows the source lacks, from compare.

    Returns:
        (additions to make, additions held).
    """
    if not len(add) or not extra:
        return add, add.iloc[0:0]
    changed = {tuple(r[k] for k in MATCH) for r in extra}
    held = add.apply(lambda r: tuple(r[k] for k in MATCH) in changed, axis=1)
    return add[~held], add[held]


def append_to_log(add, path=penalty_reconcile.PENALTY_LOG_FILE, id_col="MatchID_Understat"):
    """Append rows to penalty_log.csv as text, in its own line endings, so no existing row is rewritten."""
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    if not raw.endswith(newline.encode()):
        raw += newline.encode()
        path.write_bytes(raw)
    lines = "".join(f"{int(r.Season)},{r.Venue},{r.Player},{r.Team},{r.Opponent},{'TRUE' if r.Scored else 'FALSE'}{newline}"
                    for r in add.sort_values(["Season", id_col, "Minute"]).itertuples())
    with open(path, "ab") as h:
        h.write(lines.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    log = pd.read_csv(penalty_reconcile.PENALTY_LOG_FILE, encoding="utf-8-sig").rename(columns={"HomeAway": "Venue"})
    log["Scored"] = log["Scored"].astype(str).str.strip().str.upper() == "TRUE"
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for source, pens, id_col, name_col, audit_file in (
            ("Understat", understat_penalties(), "MatchID_Understat", "Understat_Player", ADDITIONS_FILE),
            ("FotMob", fotmob_penalties(), "MatchID_FotMob", "FotMob_Player", FOTMOB_ADDITIONS_FILE)):
        add, extra, unmapped = compare(log, pens, id_col, name_col)
        add, held = hold_corrections(add, extra)
        for r in held.itertuples():
            print(f"WARNING: {source} now has {r.Season} {r.Venue} {r.Player} ({r.Team} v {r.Opponent}), "
                  f"{'scored' if r.Scored else 'missed'}, {r.Minute}', where penalty_log.csv has a penalty it no longer "
                  f"shows (below): not appended; correct penalty_log.csv by hand")
        print(f"{source} penalties found: {len(pens)}; to append to penalty_log.csv: {len(add)}")
        for r in add.itertuples():
            print(f"  + {r.Season} {r.Venue} {r.Player} ({r.Team} v {r.Opponent}), {'scored' if r.Scored else 'missed'}, {r.Minute}'")
        for r in extra:
            print(f"WARNING: penalty_log row not in {source} (kept): {r}")
        for r in unmapped.itertuples():
            print(f"WARNING: {source} penalty with no project player mapping (skipped): "
                  f"{getattr(r, name_col)}, match {getattr(r, id_col)}, {r.Minute}'")
        if args.dry_run or not len(add):
            continue
        append_to_log(add, id_col=id_col)
        add.assign(Added_UTC=stamp).to_csv(audit_file, mode="a", header=not audit_file.exists(), index=False,
                                           encoding="utf-8-sig")
    if args.dry_run:
        return
    penalty_reconcile.reconcile_files(apply=True)


if __name__ == "__main__":
    main()
