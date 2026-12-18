"""
Role moves on other leagues' FotMob matches: does a one-off npxG rating factor after a big-gap move improve the
simplified loop's forecasts? (protocol: data/validation/fotmob_role_moves_20261216/protocol.md)

The candidate is §173's form, big-gap moves only, npxG only: after a player's 5th straight start in a new line (§169's
move finder), his npxG rating is multiplied by a forward or back factor; his next move divides it out. The factors come
from the Premier League, the simplified loop's §169 ratios (§303's results.json) shrunk as §173 did (log x 0.5), so no
FotMob season is spent on fitting.

    python -m research.fotmob_history.role_moves size     # Premier League 2018-2024, in sample: sizing only
    python -m research.fotmob_history.role_moves test     # the four FotMob leagues, 2021-2025: the test (once)
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

import research.player_ratings.validate_role_move_error as rm
from fpl_model import paths
from research.fotmob_history import simple_loop as sl
from research.fotmob_history.adapter import label_positions, loop_rows
from research.fotmob_history.build_match_table import OUT as TABLE_DIR

OUT = paths.VALIDATION / "fotmob_role_moves_20261216"
LEAGUES = ["bundesliga", "laliga", "serie_a", "ligue_1"]
TEST_SEASONS = (2021, 2025)
PL_SEASONS = (2018, 2024)
SHRINK = 0.5
POST = 20                       # appearances scored after each trigger, up to the player's next trigger
FLOORS = (0.035, 0.025)
SENSITIVITY = [(0.03, 0.025), (0.04, 0.025)]


def pl_factors():
    """{True: forward factor, False: back factor} from §303's big-gap npxG ratios, shrunk."""
    v3 = json.loads((sl.OUT / "results.json").read_text(encoding="utf-8"))["V3"]["big_gap_primary"]["npxG"]
    return {True: float(np.exp(SHRINK * np.log(v3["forward"]))), False: float(np.exp(SHRINK * np.log(v3["back"])))}


def starts(rows):
    """Starters with a line, in player then match order, in the columns §169's move finder reads."""
    s = rows[(rows.Starter.astype(str).str.lower() == "true") & rows.line.notna()]
    s = s.rename(columns={"Player": "Player_ID_Understat", "line": "Line"})
    return s.sort_values(["Player_ID_Understat", "_order"], kind="stable").reset_index(drop=True)


def triggers(rows, factors):
    """Return ({row _order: npxG multiplier}, windows) for every move in the rows, any season.

    Each move's trigger is the player's first start after its 5-start window. A big-gap move sets the active factor,
    any later move ends it (dividing it out). windows: one per big-gap move, the trigger row and the player's next
    POST appearances before his next trigger, with the move's direction and season.
    """
    s = starts(rows)
    _, allm = rm.find_moves(s)
    by_player = rows.groupby("Player")["_order"].apply(np.sort).to_dict()
    mult, windows = {}, []
    for pid, g in allm.groupby("pid", sort=False):
        g = g.sort_values("pos")
        idx = s.index[s.Player_ID_Understat == pid]
        trig = [int(s.at[idx[p + rm.W], "_order"]) if p + rm.W < len(idx) else None for p in g.pos]
        active = 1.0
        orders = by_player[pid]
        for k, (m, t) in enumerate(zip(g.itertuples(), trig, strict=True)):
            if t is None:
                continue
            f = factors[bool(m.fwd)] if m.big else 1.0
            if f / active != 1.0:
                mult[t] = mult.get(t, 1.0) * f / active
            active = f
            if m.big:
                nxt = next((x for x in trig[k + 1:] if x is not None), None)
                after = orders[orders >= t]
                if nxt is not None:
                    after = after[after < nxt]
                windows.append({"pid": pid, "fwd": bool(m.fwd), "season": int(m.season), "rows": after[:POST].tolist()})
    return mult, windows


def score(base, cand, windows, seasons, label):
    """Post-trigger and all-row npxG MSE changes (player-cluster intervals) and forward / back bias ratios."""
    keep = [w for w in windows if seasons[0] <= w["season"] <= seasons[1]]
    post = {o: w["fwd"] for w in keep for o in w["rows"]}
    b = base.set_index("_order")
    c = cand.set_index("_order").loc[b.index]
    se_b, _ = sl.sq_errors(b)
    se_c, _ = sl.sq_errors(c)
    in_s = b.Season.between(*seasons)
    p = b.index.isin(list(post)) & in_s
    out = {"label": label, "moves": len(keep), "players": len({w["pid"] for w in keep}), "post_rows": int(p.sum()),
           "post_rows_fwd": int(sum(post[o] for o in b.index[p])), "all_rows": int(in_s.sum())}
    out["post_change_pct"], out["post_ci"] = sl.cluster_change(se_b[p], se_c[p], b.Player[p])
    out["all_change_pct"], out["all_ci"] = sl.cluster_change(se_b[in_s], se_c[in_s], b.Player[in_s])
    fwd = np.array([post.get(o, False) for o in b.index[p]])
    t = pd.DataFrame({"player": b.Player[p].to_numpy(), "fwd": fwd, "act": (b.npxg90 * b.weight)[p].to_numpy(),
                      "base": (b.pred_goals_90 * b.weight)[p].to_numpy(),
                      "cand": (c.pred_goals_90 * c.weight)[p].to_numpy()})
    # Per player and direction sums, resampled by player: ratio of sums, forward / back, for both arms.
    s = t.groupby(["player", "fwd"])[["act", "base", "cand"]].sum().unstack("fwd", fill_value=0.0)
    arr = {(k, d): s[(k, d)].to_numpy() if (k, d) in s.columns else np.zeros(len(s))
           for k in ("act", "base", "cand") for d in (True, False)}
    idx = np.random.default_rng(sl.SEED).integers(0, len(s), (sl.DRAWS, len(s)))

    def ratio(arm, ix=None):
        get = (lambda v: v.sum()) if ix is None else (lambda v: v[ix].sum(1))
        return (get(arr[("act", True)]) / get(arr[(arm, True)])) / (get(arr[("act", False)]) / get(arr[(arm, False)]))

    for arm in ("base", "cand"):
        f = arr[("act", True)].sum() / arr[(arm, True)].sum()
        bk = arr[("act", False)].sum() / arr[(arm, False)].sum()
        out[f"{arm}_forward"], out[f"{arm}_back"] = round(float(f), 3), round(float(bk), 3)
        out[f"{arm}_fwd_over_back"] = round(float(ratio(arm)), 3)
        out[f"{arm}_fwd_over_back_ci"] = [round(float(x), 3) for x in np.percentile(ratio(arm, idx), [2.5, 97.5])]
    # With the base ratio above 1, the candidate's ratio is nearer 1 (on the log scale) exactly when base x cand > 1.
    out["base_times_cand"] = round(float(ratio("base") * ratio("cand")), 3)
    out["base_times_cand_ci"] = [round(float(x), 3)
                                 for x in np.percentile(ratio("base", idx) * ratio("cand", idx), [2.5, 97.5])]
    print(json.dumps(out))
    return out


def run(rows, factors, seasons, label, floors=FLOORS):
    opp, priors = sl.opponent_ratios(rows), sl.group_priors(rows)
    mult, windows = triggers(rows, factors)
    base = sl.run_loop(rows, *floors, opp=opp, priors=priors)
    cand = sl.run_loop(rows, *floors, opp=opp, priors=priors, npxg_multipliers=mult)
    if factors[True] == factors[False] == 1.0:
        assert np.array_equal(base.pred_goals_90.to_numpy(), cand.pred_goals_90.to_numpy())
    return score(base, cand, windows, seasons, label), base, cand, windows


def pl_rows():
    rows = sl.premier_league_rows()
    inp_line = rows.Group.map({"CB": "CB", "FB": "WD", "CM": "CM", "AW": "ATT", "FW": "FW"})
    return rows.assign(line=inp_line, Season=rows.NativeSeason)


def size():
    """Premier League, in sample (the factors come from these seasons): the expected size, and a no-op check."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows, factors = pl_rows(), pl_factors()
    print("factors", factors)
    run(rows, {True: 1.0, False: 1.0}, PL_SEASONS, "PL no-op (factors 1)")
    res, *_ = run(rows, factors, PL_SEASONS, "PL 2018-2024, in sample")
    (OUT / "sizing_premier_league.json").write_text(json.dumps({"factors": factors, **res}, indent=2), encoding="utf-8")


def test():
    if not (OUT / "protocol.md").exists():
        sys.exit("protocol.md missing: the test runs only after the protocol is frozen")
    if (OUT / "results.json").exists():
        sys.exit("results.json exists: the test has run; a rerun must be labelled and saved under another name")
    pm = pd.read_csv(TABLE_DIR / "player_matches.csv", encoding="utf-8-sig")
    have = pm.groupby(["league", "season"]).match_id.nunique()
    for lg in LEAGUES:
        for season in range(2020, 2026):
            if have.get((lg, season), 0) < 300:
                sys.exit(f"{lg} {season}: {have.get((lg, season), 0)} matches in the table; finish the fetch and "
                         "rebuild the table (build_match_table) first")
    factors = pl_factors()
    results, bases, cands, wins = {"factors": factors}, [], [], []
    for lg in LEAGUES:
        rows = loop_rows(label_positions(pm[pm.league == lg]))
        rows["Player"] = lg + ":" + rows.Player
        res, base, cand, w = run(rows, factors, TEST_SEASONS, lg)
        results[lg] = res
        base["_order"] = cand["_order"] = base["_order"] + len(bases) * 10**7
        for x in w:
            x["rows"] = [o + len(bases) * 10**7 for o in x["rows"]]
        bases.append(base), cands.append(cand), wins.extend(w)
        for floors in SENSITIVITY:
            results[f"{lg}_floors_{floors[0]}"] = run(rows, factors, TEST_SEASONS, f"{lg} floors {floors}", floors)[0]
    pooled = score(pd.concat(bases), pd.concat(cands), wins, TEST_SEASONS, "pooled")
    results["pooled"] = pooled
    results["checks"] = {
        "A_bias_exists": bool(pooled["base_fwd_over_back_ci"][0] > 1),
        "B_bias_reduced": bool(pooled["base_times_cand_ci"][0] > 1),
        "C_post_mse_guard": bool(pooled["post_ci"][1] < 1.0),
        "D_all_rows_guard": bool(pooled["all_change_pct"] <= 0.05),
    }
    results["pass"] = all(results["checks"].values())
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("PASS" if results["pass"] else "FAIL", results["checks"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["size", "test"])
    {"size": size, "test": test}[ap.parse_args().mode]()
