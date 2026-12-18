"""
The goal/assist loop's npxG learning-rate floors on other leagues' FotMob matches: does 0.035 beat 0.025 for everyone
(§233), and does a slower 0.018 floor help centre-backs (§235, adopted post hoc)? (protocol:
data/validation/fotmob_npxg_floors_20261217/protocol.md; AGENDA "More match data", step 7a)

Both floors were chosen on Premier League seasons used several times; the Bundesliga, LaLiga, Serie A and Ligue 1 have
never been used for them, so this is a fresh replication. It adds evidence and never replaces the frozen Premier League
season-end checks.

Arms (xA floor 0.025 throughout; only npxG columns are scored, since the npxG rating's update reads only npxG):
    Q1: everyone at 0.035 v everyone at 0.025 (centre-backs follow the shared floor, as §233 tested it);
    Q2: centre-back rows at 0.018, everyone else at 0.035 v everyone at 0.035;
    descriptive only: shared floors 0.03-0.05 and centre-back floors 0.0125 and 0.025.

    python -m research.fotmob_history.npxg_floors size     # Premier League, in sample: sizing only
    python -m research.fotmob_history.npxg_floors test     # the four FotMob leagues, 2021-2025: the test (once)
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpl_model import paths
from research.fotmob_history import simple_loop as sl
from research.fotmob_history.adapter import label_positions, loop_rows
from research.fotmob_history.build_match_table import OUT as TABLE_DIR
from research.player_ratings.group_scoring import holm, score_by_group

OUT = paths.VALIDATION / "fotmob_npxg_floors_20261217"
LEAGUES = ["bundesliga", "laliga", "serie_a", "ligue_1"]
TEST_SEASONS = (2021, 2025)
PL_SEASONS = (2018, 2026)
XA_FLOOR = 0.025
# name -> (shared npxG floor, centre-back npxG floor or None to follow the shared one)
ARMS = {
    "shared_0.025": (0.025, None),
    "shared_0.035": (0.035, None),
    "cb_0.018": (0.035, 0.018),
    "shared_0.03": (0.03, None),
    "shared_0.04": (0.04, None),
    "shared_0.045": (0.045, None),
    "shared_0.05": (0.05, None),
    "cb_0.0125": (0.035, 0.0125),
    "cb_0.025": (0.035, 0.025),
}
QUESTIONS = {"Q1": ("shared_0.025", "shared_0.035"), "Q2": ("shared_0.035", "cb_0.018")}
DESCRIPTIVE = {"shared": ["shared_0.03", "shared_0.035", "shared_0.04", "shared_0.045", "shared_0.05"],
               "cb": ["cb_0.0125", "cb_0.018", "cb_0.025"]}
GROUPS = sl.GROUPS


def run_arms(rows):
    """{arm: pre-match log} for every arm on one league's rows, all logs row-aligned."""
    opp, priors = sl.opponent_ratios(rows), sl.group_priors(rows)
    logs = {a: sl.run_loop(rows, fn, XA_FLOOR, npxg_floor_cb=fcb, opp=opp, priors=priors) for a, (fn, fcb) in ARMS.items()}
    first = next(iter(logs.values()))
    for a, lg in logs.items():
        assert (lg["_order"].to_numpy() == first["_order"].to_numpy()).all(), f"{a}: rows not aligned"
        assert np.array_equal(lg.pred_ast_90.to_numpy(), first.pred_ast_90.to_numpy()), f"{a}: xA moved"
    # A centre-back floor equal to the shared one is the shared arm exactly.
    same = sl.run_loop(rows, 0.035, XA_FLOOR, npxg_floor_cb=0.035, opp=opp, priors=priors)
    assert np.array_equal(same.pred_goals_90.to_numpy(), logs["shared_0.035"].pred_goals_90.to_numpy())
    return logs


def npxg_errors(log):
    return ((log.npxg90 - log.pred_goals_90) * log.weight) ** 2


def compare(base, arm, mask, players):
    """MSE change of arm v base on the masked rows, with a player-cluster interval."""
    se_b, se_a = npxg_errors(base)[mask], npxg_errors(arm)[mask]
    change, ci = sl.cluster_change(se_b, se_a, players[mask])
    return {"rows": int(mask.sum()), "players": int(players[mask].nunique()), "change_pct": change, "ci": ci}


def score(logs, seasons, label):
    """Both questions, the descriptive curves and the §288 position split for one set of logs."""
    base = logs["shared_0.035"]
    in_s = base.Season.between(*seasons).to_numpy()
    cb = in_s & (base.Group_Used == "CB").to_numpy()
    players = base.Player
    out = {"label": label, "test_rows": int(in_s.sum()), "cb_rows": int(cb.sum()),
           "cb_error_share": round(float(npxg_errors(base)[cb].sum() / npxg_errors(base)[in_s].sum()), 4)}
    b1, a1 = (logs[x] for x in QUESTIONS["Q1"])
    out["Q1_all"] = compare(b1, a1, in_s, players)
    out["Q1_by_season"] = {int(s): compare(b1, a1, in_s & (base.Season == s).to_numpy(), players)["change_pct"]
                           for s in range(seasons[0], seasons[1] + 1)}
    b2, a2 = (logs[x] for x in QUESTIONS["Q2"])
    out["Q2_cb"] = compare(b2, a2, cb, players)
    out["Q2_all"] = compare(b2, a2, in_s, players)
    out["Q2_fb"] = compare(b2, a2, in_s & (base.Group_Used == "FB").to_numpy(), players)
    out["Q2_cb_by_season"] = {int(s): compare(b2, a2, cb & (base.Season == s).to_numpy(), players)["change_pct"]
                              for s in range(seasons[0], seasons[1] + 1)}
    ref = logs["shared_0.025"]
    out["curve_shared_v_0.025"] = {a: {"all": round(100 * (npxg_errors(logs[a])[in_s].sum() /
                                                            npxg_errors(ref)[in_s].sum() - 1), 3),
                                       **{g: round(100 * (npxg_errors(logs[a])[in_s & (base.Group_Used == g).to_numpy()].sum()
                                                          / npxg_errors(ref)[in_s & (base.Group_Used == g).to_numpy()].sum()
                                                          - 1), 3) for g in GROUPS}}
                                   for a in DESCRIPTIVE["shared"]}
    out["curve_cb_v_0.035"] = {a: {"cb": round(100 * (npxg_errors(logs[a])[cb].sum() / npxg_errors(base)[cb].sum() - 1), 3),
                                   "all": round(100 * (npxg_errors(logs[a])[in_s].sum() / npxg_errors(base)[in_s].sum()
                                                       - 1), 3)}
                               for a in DESCRIPTIVE["cb"]}
    # §288 position split (the row's group, known from the line-up), Holm-corrected across both questions.
    labels = np.where(in_s, base.Group_Used.to_numpy(dtype=object), None)
    split = {}
    for q, (b, a) in QUESTIONS.items():
        split[q] = score_by_group(npxg_errors(logs[b]).to_numpy(), npxg_errors(logs[a]).to_numpy(),
                                  players.to_numpy(), labels, seed=sl.SEED)
    flat = [r for q in split for r in split[q] if r["p_diff"] is not None]
    for r, adj in zip(flat, holm([r["p_diff"] for r in flat]), strict=True):
        r["p_diff_holm"] = round(float(adj), 4)
        r["differs"] = bool(adj < 0.05)
    out["position_split"] = split
    print(json.dumps({k: v for k, v in out.items() if k != "position_split"}))
    return out


def league_logs(league):
    pm = pd.read_csv(TABLE_DIR / "player_matches.csv", encoding="utf-8-sig")
    rows = loop_rows(label_positions(pm[pm.league == league]))
    rows["Player"] = league + ":" + rows.Player
    logs = run_arms(rows)
    keep = ["_order", "Player", "Season", "Group_Used", "npxg90", "pred_goals_90", "weight"]
    return league, {a: lg[keep] for a, lg in logs.items()}


def pl_rows():
    rows = sl.premier_league_rows()
    return rows.assign(Season=rows.NativeSeason)


def size():
    """Premier League, in sample (both floors were chosen on these seasons): the expected sizes."""
    OUT.mkdir(parents=True, exist_ok=True)
    logs = run_arms(pl_rows())
    res = score(logs, PL_SEASONS, "Premier League 2018-2026, in sample")
    (OUT / "sizing_premier_league.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def concat(per_league):
    out = {}
    for a in ARMS:
        parts = []
        for i, lg in enumerate(LEAGUES):
            x = per_league[lg][a].copy()
            x["_order"] = x["_order"] + i * 10**7
            parts.append(x)
        out[a] = pd.concat(parts, ignore_index=True)
    return out


def checks(pooled):
    q1, q2c, q2a = pooled["Q1_all"], pooled["Q2_cb"], pooled["Q2_all"]
    return {"Q1_confirmed": bool(q1["ci"][1] < 0),
            "Q2_cb_gain": bool(q2c["ci"][1] < 0),
            "Q2_all_rows_guard": bool(q2a["change_pct"] <= 0.05),
            "Q2_confirmed": bool(q2c["ci"][1] < 0 and q2a["change_pct"] <= 0.05)}


def test():
    if not (OUT / "protocol.md").exists():
        sys.exit("protocol.md missing: the test runs only after the protocol is frozen")
    if (OUT / "results.json").exists():
        sys.exit("results.json exists: the test has run; a rerun must be labelled and saved under another name")
    pm = pd.read_csv(TABLE_DIR / "player_matches.csv", encoding="utf-8-sig", usecols=["league", "season", "match_id"])
    have = pm.groupby(["league", "season"]).match_id.nunique()
    for lg in LEAGUES:
        for season in range(2020, 2026):
            if have.get((lg, season), 0) < 300:
                sys.exit(f"{lg} {season}: {have.get((lg, season), 0)} matches in the table")
    with ProcessPoolExecutor(max_workers=4) as ex:
        per_league = dict(ex.map(league_logs, LEAGUES))
    results = {lg: score(per_league[lg], TEST_SEASONS, lg) for lg in LEAGUES}
    results["pooled"] = score(concat(per_league), TEST_SEASONS, "pooled")
    results["checks"] = checks(results["pooled"])
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results["checks"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["size", "test"])
    {"size": size, "test": test}[ap.parse_args().mode]()
