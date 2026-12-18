"""
§234's cameo-aware single-rate filter (K1) in the simplified loop, checked on the Premier League, then tested on other
leagues' FotMob matches. (protocol: data/validation/fotmob_single_rate_filter_20261217/protocol.md; AGENDA "More match
data", step 7c)

The filter replaces the loop's update. Per player and target, the rating θ is a random walk read through each match:
reading z = actual per 90 ÷ f (f = the prediction per unit rating: venue x opponent^β x substitute uplift). In units
of the reading noise r: the start θ = the group prior with P0 = 1/16 (worth 16 full matches, as production's K); before
each later match P += λ; gain G = P / (P + 90 / minutes); θ += G (z − θ); P *= 1 − G. Only λ = q / r matters to the
forecasts, so §234's Premier League fit (`kalman_smoothing_20261112/fits.json`) carries over with nothing fitted on
FotMob. Two things differ from production's max(1 / (n + 16), floor) x minutes / 90: a cameo is a noisy reading that
barely uses up the schedule, and the early schedule follows the filter rather than the count of appearances.

    python -m research.fotmob_history.single_rate_filter port   # Premier League 2024-2026 v §234 (the port check)
    python -m research.fotmob_history.single_rate_filter test   # the four FotMob leagues, 2021-2025 (once)
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.player_ratings import build_player_ratings as bpr
from fpl_model.player_ratings.rating_core import predict_per90, venue_coefficient
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE
from research.fotmob_history import simple_loop as sl
from research.fotmob_history.adapter import label_positions, loop_rows
from research.fotmob_history.build_match_table import OUT as TABLE_DIR
from research.player_ratings.group_scoring import holm, score_by_group

OUT = paths.VALIDATION / "fotmob_single_rate_filter_20261217"
FITS = paths.VALIDATION / "kalman_smoothing_20261112" / "fits.json"
LEAGUES = ["bundesliga", "laliga", "serie_a", "ligue_1"]
TEST_SEASONS = (2021, 2025)
PORT_SEASONS = (2024, 2026)
PORT_TARGET = {"npxG": -0.1154, "xA": 0.0484}      # §234's K1 test changes, %
PORT_TOLERANCE = 0.10                              # percentage points
CB_GAIN = 0.018                                    # production's centre-back npxG floor (§235, confirmed §306)
TARGETS = {"npxG": ("npxg90", "pred_goals_90"), "xA": ("xag90", "pred_ast_90")}


def pl_lambdas():
    """{target: λ} from §234's K1 fit on the Premier League (2018-2023)."""
    f = json.loads(FITS.read_text(encoding="utf-8"))
    return {"npxG": f["K1_npxG"]["q"][0] / f["K1_npxG"]["r"][0], "xA": f["K1_xAG"]["q"][0] / f["K1_xAG"]["r"][0]}


def lambda_for_gain(g):
    """λ whose steady full-match gain is g: g^2 / (1 - g)."""
    return g * g / (1 - g)


def steady_gain(lam):
    return (-lam + math.sqrt(lam * lam + 4 * lam)) / 2


def run_filter_loop(rows, lam_n, lam_x, lam_n_cb=None, opp=None, priors=None):
    """Replay the rows as simple_loop.run_loop does, with the filter in place of the update.

    lam_n_cb: λ for npxG on centre-back rows (None: lam_n for everyone).
    """
    opp = sl.opponent_ratios(rows) if opp is None else opp
    priors = sl.group_priors(rows) if priors is None else priors
    modal = rows[rows.Group.isin(sl.GROUPS)].groupby("Player")["Group"].agg(lambda s: s.value_counts().index[0])
    state, last_group, log = {}, {}, []
    cols = list(rows.columns)
    for vals in rows.itertuples(index=False, name=None):
        r = dict(zip(cols, vals, strict=True))
        minutes = r["Minutes"]
        if not minutes or minutes <= 0:
            continue
        player = r["Player"]
        grp = r["Group"] if r["Group"] in sl.GROUPS else last_group.get(player, modal.get(player))
        if grp is None:
            continue
        last_group[player] = grp
        ln = lam_n_cb if (lam_n_cb is not None and grp == "CB") else lam_n
        if player not in state:
            rn, rx = priors[r["Season"]][grp]
            pn = px = 1.0 / sl.K
        else:
            rn, pn, rx, px = state[player]
            pn += ln
            px += lam_x
        vc = venue_coefficient(r["Venue"], HOME_ADVANTAGE)
        ratio = opp.get((r["Season"], r["Team"], r["Opponent"], r["Venue"]), 1.0)
        fn = predict_per90(1.0, vc, ratio, sl.BETA_NPXG, bpr.sub_uplift("npxG", r["Starter"], minutes))
        fx = predict_per90(1.0, vc, ratio, sl.BETA_XA, bpr.sub_uplift("xAG", r["Starter"], minutes))
        act_n = (r["npxG"] or 0.0) * 90.0 / minutes
        act_x = (r["xA"] or 0.0) * 90.0 / minutes
        log.append({**r, "Group_Used": grp, "NPG_Rating_Pre": rn, "Assist_Rating_Pre": rx, "npxg90": act_n,
                    "pred_goals_90": rn * fn, "xag90": act_x, "pred_ast_90": rx * fx, "weight": minutes / 90.0})
        noise = 90.0 / minutes
        gn, gx = pn / (pn + noise), px / (px + noise)
        if fn > 0 and rn > 0:
            rn, pn = rn + gn * (act_n / fn - rn), (1 - gn) * pn
        if fx > 0 and rx > 0:
            rx, px = rx + gx * (act_x / fx - rx), (1 - gx) * px
        state[player] = (rn, pn, rx, px)
    return pd.DataFrame(log)


def errors(log, target):
    act, pred = TARGETS[target]
    return ((log[act] - log[pred]) * log.weight) ** 2


def arms(rows):
    """{arm: log}: the production rule (shared and with the CB floor) and the filter (shared and with the CB rate)."""
    lam = pl_lambdas()
    opp, priors = sl.opponent_ratios(rows), sl.group_priors(rows)
    logs = {"rule_shared": sl.run_loop(rows, 0.035, 0.025, opp=opp, priors=priors),
            "rule_cb": sl.run_loop(rows, 0.035, 0.025, npxg_floor_cb=CB_GAIN, opp=opp, priors=priors),
            "filter_shared": run_filter_loop(rows, lam["npxG"], lam["xA"], opp=opp, priors=priors),
            "filter_cb": run_filter_loop(rows, lam["npxG"], lam["xA"], lam_n_cb=lambda_for_gain(CB_GAIN),
                                         opp=opp, priors=priors)}
    first = logs["rule_shared"]
    for a, lg in logs.items():
        assert (lg["_order"].to_numpy() == first["_order"].to_numpy()).all(), f"{a}: rows not aligned"
        assert np.allclose(lg.npxg90, first.npxg90) and np.allclose(lg.weight, first.weight), f"{a}: actuals differ"
    keep = ["_order", "Player", "Season", "Group_Used", "npxg90", "pred_goals_90", "xag90", "pred_ast_90", "weight"]
    return {a: lg[keep] for a, lg in logs.items()}


def compare(logs, base, arm, mask):
    out = {}
    players = logs[base].Player
    for t in TARGETS:
        eb, ea = errors(logs[base], t)[mask], errors(logs[arm], t)[mask]
        ch, ci = sl.cluster_change(eb, ea, players[mask])
        out[t] = {"change_pct": ch, "ci": ci}
    return out


def score(logs, seasons, label, questions):
    base = logs["rule_shared"]
    in_s = base.Season.between(*seasons).to_numpy()
    out = {"label": label, "rows": int(in_s.sum()), "players": int(base.Player[in_s].nunique())}
    for q, (b, a) in questions.items():
        out[q] = compare(logs, b, a, in_s)
        out[q]["by_season"] = {int(s): compare(logs, b, a, in_s & (base.Season == s).to_numpy())["npxG"]["change_pct"]
                               for s in range(seasons[0], seasons[1] + 1)}
        out[q]["calibration"] = {t: round(float((logs[a][TARGETS[t][1]] * logs[a].weight)[in_s].sum()
                                                / (logs[a][TARGETS[t][0]] * logs[a].weight)[in_s].sum()), 4)
                                 for t in TARGETS}
    labels = np.where(in_s, base.Group_Used.to_numpy(dtype=object), None)
    split = {f"{q} {t}": score_by_group(errors(logs[b], t).to_numpy(), errors(logs[a], t).to_numpy(),
                                        base.Player.to_numpy(), labels, seed=sl.SEED)
             for q, (b, a) in questions.items() for t in TARGETS}
    flat = [r for k in split for r in split[k] if r["p_diff"] is not None]
    for r, adj in zip(flat, holm([r["p_diff"] for r in flat]), strict=True):
        r["p_diff_holm"] = round(float(adj), 4)
        r["differs"] = bool(adj < 0.05)
    out["position_split"] = split
    print(json.dumps({k: v for k, v in out.items() if k != "position_split"}), flush=True)
    return out


QUESTIONS = {"A": ("rule_shared", "filter_shared"), "B": ("rule_cb", "filter_cb")}


def port():
    """Premier League, production's prepared rows, 2024-2026: does the port reproduce §234's K1 numbers?"""
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "protocol.md").exists():
        sys.exit("protocol.md missing: the port check runs only after the protocol is frozen")
    rows = sl.premier_league_rows()
    rows = rows.assign(Season=rows.NativeSeason)
    res = score(arms(rows), PORT_SEASONS, "Premier League 2024-2026 (§234's test seasons)", QUESTIONS)
    res["lambdas"] = pl_lambdas()
    res["steady_gains"] = {t: steady_gain(v) for t, v in res["lambdas"].items()}
    res["port_pass"] = bool(all(abs(res["A"][t]["change_pct"] - PORT_TARGET[t]) <= PORT_TOLERANCE for t in TARGETS))
    (OUT / "port_premier_league.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("PORT", "PASS" if res["port_pass"] else "FAIL")


def league_logs(league):
    pm = pd.read_csv(TABLE_DIR / "player_matches.csv", encoding="utf-8-sig")
    rows = loop_rows(label_positions(pm[pm.league == league]))
    rows["Player"] = league + ":" + rows.Player
    return league, arms(rows)


def test():
    if not (OUT / "port_premier_league.json").exists():
        sys.exit("run the port check first")
    if not json.loads((OUT / "port_premier_league.json").read_text(encoding="utf-8"))["port_pass"]:
        sys.exit("the port check failed: the test doesn't run (protocol)")
    if (OUT / "results.json").exists():
        sys.exit("results.json exists: the test has run; a rerun must be labelled and saved under another name")
    with ProcessPoolExecutor(max_workers=4) as ex:
        per = dict(ex.map(league_logs, LEAGUES))
    results = {lg: score(per[lg], TEST_SEASONS, lg, QUESTIONS) for lg in LEAGUES}
    pooled = {}
    for a in per[LEAGUES[0]]:
        parts = []
        for i, lg in enumerate(LEAGUES):
            x = per[lg][a].copy()
            x["_order"] += i * 10**7
            parts.append(x)
        pooled[a] = pd.concat(parts, ignore_index=True)
    p = results["pooled"] = score(pooled, TEST_SEASONS, "pooled", QUESTIONS)
    results["checks"] = {
        "A_npxG_replicates": bool(p["A"]["npxG"]["ci"][1] < 0),
        "A_xA_not_worse": bool(p["A"]["xA"]["change_pct"] <= 0.05),
        "B_npxG_gain": bool(p["B"]["npxG"]["ci"][1] < 0),
        "B_xA_gain": bool(p["B"]["xA"]["change_pct"] < 0),
    }
    results["B_candidate_for_season_end"] = results["checks"]["B_npxG_gain"] and results["checks"]["B_xA_gain"]
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results["checks"], "B candidate:", results["B_candidate_for_season_end"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["port", "test"])
    {"port": port, "test": test}[ap.parse_args().mode]()
