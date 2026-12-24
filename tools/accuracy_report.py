"""
Accuracy tables for the model READMEs: how well each model predicts matches it has not seen, next to a simple baseline.

Every number is computed here from local data, so the READMEs never carry hand-typed results:

  team ratings       research/team_ratings/evaluate_team_ratings_oot.py's sequential loop. For each held-out season,
                     every match is predicted before its result updates the ratings (as the weekly pipeline runs);
                     baseline: every team at the training seasons' average home or away non-penalty goals.
  goal/assist        build_player_ratings.py run with GOAL_MODEL_PREMATCH_LOG (production files untouched): each
                     row's npxG and xAG predicted before the match, x minutes played. Baseline: the player's own
                     average per 90 from his earlier matches (the league's, for his first), x minutes played. The live
                     model's forecasts: the log's, tied to the team forecasts (team_linked_ratings.pre_match_forecasts).
  defcon             data/validation/accuracy/defcon_oot.json, which every run of fpl_model/defcon/predict.py writes:
                     each classifier trained on earlier seasons and scored on a held-out one. Baseline: every row at
                     the training seasons' hit rate.

Refresh at season end and after a model change, not weekly (held-out scores barely move week to week):

    python -u -X utf8 tools/accuracy_report.py            # print the tables
    python -u -X utf8 tools/accuracy_report.py --write    # also replace each README's block between its markers
    python -u -X utf8 tools/accuracy_report.py --write --only team   # one table only

The defcon numbers are as fresh as the last part 1 (or defcon run).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script from anywhere
    sys.path.insert(0, str(ROOT))

from fpl_model import config, paths  # noqa: E402
from fpl_model.player_ratings import team_linked_ratings as tl  # noqa: E402
from fpl_model.player_ratings.build_player_ratings import _MATCH_GROUP, OPP_BETA_AST, OPP_BETA_NPG  # noqa: E402

START, END = "<!-- accuracy:start (tools/accuracy_report.py) -->", "<!-- accuracy:end -->"
READMES = {
    "team": paths.ROOT / "fpl_model" / "team_ratings" / "README.md",
    "player": paths.ROOT / "fpl_model" / "player_ratings" / "README.md",
    "defcon": paths.ROOT / "fpl_model" / "defcon" / "README.md",
}
TEAM_SEASONS = (2023, 2024, 2025, 2026)
PLAYER_SEASONS = (2025, 2026)


def season_label(s):
    return f"{s}/{str(s + 1)[-2:]}"


def pct_better(model, base):
    return f"{(1 - model / base) * 100:.1f}%"


# Team ratings

def team_table():
    from research.team_ratings import evaluate_team_ratings_oot as oot

    params = {"alpha": oot.alpha, "beta": oot.beta, "home_advantage": oot.HOME_ADVANTAGE,
              "money_weight": oot.money_weight}
    df, prior_map, _ = oot.load_inputs()
    rows, pooled = [], {"m_ll": [], "b_ll": [], "m_ae": [], "b_ae": []}
    for c in TEAM_SEASONS:
        train = df[df["Season"] < c]
        ave = float(pd.concat([train["Home_NPG"], train["Away_NPG"]]).mean())
        res, _ = oot.run_sequential(df[df["Season"] <= c], ave, params, prior_map)
        val = res[res["Season"] == c]
        pred = np.concatenate([val["Home_Prediction"], val["Away_Prediction"]]).astype(float)
        base = np.concatenate([np.full(len(val), train["Home_NPG"].mean()),
                               np.full(len(val), train["Away_NPG"].mean())])
        act = np.concatenate([val["Home_NPG"], val["Away_NPG"]]).astype(float)
        # Full Poisson log loss, ln(actual!) included: dropping it leaves differences unchanged but makes the
        # "better by" percentage, a ratio, depend on that missing term.
        m_ll = pred - act * np.log(np.maximum(pred, 1e-9)) + gammaln(act + 1)
        b_ll = base - act * np.log(base) + gammaln(act + 1)
        m_ae, b_ae = np.abs(pred - act), np.abs(base - act)
        for k, v in (("m_ll", m_ll), ("b_ll", b_ll), ("m_ae", m_ae), ("b_ae", b_ae)):
            pooled[k].append(v)
        rows.append((season_label(c) + (" (to date)" if c == TEAM_SEASONS[-1] else ""), len(val),
                     m_ae.mean(), b_ae.mean(), m_ll.mean(), b_ll.mean()))
    p = {k: np.concatenate(v) for k, v in pooled.items()}
    rows.append(("All four", len(p["m_ae"]) // 2, p["m_ae"].mean(), p["b_ae"].mean(),
                 p["m_ll"].mean(), p["b_ll"].mean()))
    lines = ["| Held-out season | Matches | Log loss, model | Log loss, baseline | Better by | MAE, model | MAE, baseline |",
             "|---|---|---|---|---|---|---|"]
    for name, n, mae_m, mae_b, ll_m, ll_b in rows:
        lines.append(f"| {name} | {n} | {ll_m:.4f} | {ll_b:.4f} | {pct_better(ll_m, ll_b)} | {mae_m:.3f} | {mae_b:.3f} |")
    note = ("Non-penalty goals per team-match. Each season is predicted match by match from earlier results only, as "
            "the weekly pipeline runs. Baseline: every team at the earlier seasons' average home or away goals. Log "
            "loss, the measure the model is judged by, is the Poisson log loss of the goal counts per team-match "
            "(lower is better); it scores the whole predicted distribution of goals, which clean-sheet chances come "
            "from. MAE, the average miss in goals, is shown because it is easier to picture. The model's four settings "
            "(smoothing, xG weight, home advantage, money weight) are today's and were chosen with these seasons "
            "available, so the gain is a little flattering.")
    return lines, note


# Goal/assist ratings

def player_table(log_path=None):
    if log_path is None:
        tmp = Path(tempfile.mkdtemp(prefix="fpl_accuracy_"))
        log_path = tmp / "prematch.csv"
        env = dict(os.environ, GOAL_MODEL_PREMATCH_LOG=str(log_path))
        print("Running build_player_ratings.py with a pre-match log (about 2 minutes; production files untouched)")
        subprocess.run([sys.executable, "-u", "-X", "utf8", "-m", "fpl_model.player_ratings.build_player_ratings"],
                       cwd=paths.ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    d = pd.read_csv(log_path, encoding="utf-8-sig", low_memory=False)
    if config.get("GOAL_MODEL_TEAM_LINK"):
        rows = tl.build_match_rows(d, *(pd.read_csv(paths.current_file(n), encoding="utf-8-sig", low_memory=False) for n in (
            "player_match_stats.csv", "player_match_positions.csv", "team_ratings_history.csv", "fotmob_player_stats.csv")), _MATCH_GROUP)
        live = tl.pre_match_forecasts(rows, {"n": OPP_BETA_NPG, "x": OPP_BETA_AST})
        for col, c in (("pred_goals_90", "n"), ("pred_ast_90", "x")):        # keepers keep the loop's
            d.loc[rows["order"], col] = live[c].to_numpy() / rows["weight"].to_numpy()
    w = d["weight"]                                             # minutes / 90, rows in match order
    lines = ["| Held-out season | Rows | Target | Squared error, model | Squared error, baseline | Better by |",
             "|---|---|---|---|---|---|"]
    for target, a90, p90 in (("npxG", "npxg90", "pred_goals_90"), ("xAG", "xag90", "pred_ast_90")):
        act, pred = d[a90] * w, d[p90] * w
        own = (act.groupby(d["Player"]).cumsum() - act) / (w.groupby(d["Player"]).cumsum() - w).replace(0, np.nan)
        league = (act.cumsum() - act) / (w.cumsum() - w).replace(0, np.nan)
        base = own.fillna(league) * w
        for s in PLAYER_SEASONS:
            m = d["Season"] == s
            e_m, e_b = float(((pred - act)[m] ** 2).mean()), float(((base - act)[m] ** 2).mean())
            name = season_label(s) + (" (to date)" if s == PLAYER_SEASONS[-1] else "")
            lines.append(f"| {name} | {int(m.sum())} | {target} | {e_m:.4f} | {e_b:.4f} | {pct_better(e_m, e_b)} |")
    note = ("Per player-match: the match's npxG or xAG against the rating's prediction made before the match, times "
            "the minutes played. Baseline: the player's own average per 90 from his earlier matches (the league's, "
            "for his first), times the minutes played. The model's settings were chosen with these seasons "
            "available, so the gain is a little flattering.")
    return lines, note


# Defcon

def defcon_table():
    src = paths.VALIDATION / "accuracy" / "defcon_oot.json"
    if not src.exists():
        raise SystemExit(f"{src} missing: run fpl_model/defcon/predict.py (part 1) first")
    data = json.loads(src.read_text(encoding="utf-8"))
    last, cur = data["season_last_full"], data["season_current"]
    shipped = data["forward_model_shipped"]   # otherwise forwards use the shared midfielder/forward classifier
    mid = "Midfielders" if shipped else "Midfielders and forwards"
    heads = {f"Defender (Season {last})": ("Defenders", season_label(last)),
             f"Midfielder/Forward (Season {last})": (mid, season_label(last)),
             f"Forward-only (Season {last})": ("Forwards", season_label(last)),
             f"Defender (Season {cur}, priors ON)": ("Defenders", season_label(cur) + " (to date)"),
             f"Midfielder/Forward (Season {cur}, priors ON)": (mid, season_label(cur) + " (to date)"),
             f"Forward-only (Season {cur}, priors ON)": ("Forwards", season_label(cur) + " (to date)")}
    lines = ["| Classifier | Held-out season | Rows | Hit rate | Log loss, model | Log loss, baseline | Better by | AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for r in data["splits"]:
        if r["label"] not in heads or (r["label"].startswith("Forward-only") and not shipped):
            continue
        head, season = heads[r["label"]]
        auc = "" if r["auc"] != r["auc"] else f"{r['auc']:.3f}"
        lines.append(f"| {head} | {season} | {r['n']} | {r['hit_rate']:.3f} | {r['log_loss']:.4f} | "
                     f"{r['base_log_loss']:.4f} | {pct_better(r['log_loss'], r['base_log_loss'])} | {auc} |")
    note = ("Each classifier is trained on the seasons before the held-out one and scored on every appearance in it "
            "(the probability of clearing the threshold per 90 minutes; appearances under 60 minutes count as misses). "
            "Baseline: every row at the training seasons' hit rate. AUC 0.5 is a coin toss, 1 perfect ranking.")
    return lines, note


# README blocks

def block(lines, note):
    return "\n".join([START, f"*Computed {date.today().isoformat()} by `tools/accuracy_report.py`.*", "",
                      *lines, "", note, END])


def write_block(readme, text):
    raw = readme.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    body = raw.replace("\r\n", "\n")
    if body.count(START) != 1 or body.count(END) != 1:
        raise SystemExit(f"{readme}: needs exactly one '{START}' ... '{END}' block")
    head, rest = body.split(START)
    _, tail = rest.split(END)
    body = head + text + tail
    readme.write_bytes((body.replace("\n", "\r\n") if crlf else body).encode("utf-8"))
    print(f"  updated {readme.relative_to(paths.ROOT).as_posix()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="replace the accuracy block in each README")
    ap.add_argument("--prematch-log", type=Path, help="reuse an existing GOAL_MODEL_PREMATCH_LOG file")
    ap.add_argument("--only", choices=sorted(READMES), action="append",
                    help="build only this table (repeatable); default all three")
    args = ap.parse_args()
    builders = {"team": team_table, "player": lambda: player_table(args.prematch_log), "defcon": defcon_table}
    blocks = {key: block(*builders[key]()) for key in builders if not args.only or key in args.only}
    for key, text in blocks.items():
        print(f"\n== {READMES[key].relative_to(paths.ROOT).as_posix()}\n{text}")
        if args.write:
            write_block(READMES[key], text)


if __name__ == "__main__":
    main()
