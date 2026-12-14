"""Score a goal/assist candidate by group of players, alongside its all-rows result (§288).

The all-rows change decides whether a mechanism applied to everyone is adopted. One overall number can hide a group
that gains and another that loses, so every test also reports the same change within fixed groups: what each group
gains or loses, its share of the error (how much it could move the total), the smallest effect its sample can detect,
and whether its change differs from the other groups'. The differences are Holm-corrected across every group, split
and target reported together. A difference that survives is a lead for a new, pre-registered conditional candidate,
never an adoption by itself (rules: CLAUDE.md §5.4).

Default splits, built only from information known before the match:
    position: first listed position of the player's latest transfers.csv row up to the row's season (CB, FB, CM, AW,
              FW; keepers and unlisted players are left out of this split);
    era:      fbref (2017-2024, fbref xAG) v FPL (2025 on, FPL expected assists, a different scale);
    stage:    entrant (a player's first two logged seasons, for players first logged in 2018 or later) v established.

    python -m research.player_ratings.group_scoring <base log> <arm log> [--xag-base LOG] [--xag-arm LOG]
                                                    [--seasons 2023 2026] [--out results.json]

The logs are GOAL_MODEL_PREMATCH_LOG outputs of the same rows in the same order (control first, candidate second).
"""
import argparse
import json

import numpy as np
import pandas as pd

from fpl_model import paths

TARGETS = {"npxG": ("npxg90", "pred_goals_90"), "xAG": ("xag90", "pred_ast_90")}
KEY = ["Player", "Team", "Opponent", "Venue", "MatchID", "Season"]
# Position groups as the floor tests used them (§196, §233).
POSITION_GROUP = {"CB": "CB", "FB": "FB", "WB": "FB", "DM": "CM", "CM": "CM", "AM": "AW", "W": "AW", "WM": "AW",
                  "FW": "FW"}
SPLITS = ("position", "era", "stage")
N_BOOT, SEED = 2000, 42
POWER_Z = 2.8          # 1.96 + 0.84: the effect detected 80% of the time by a two-sided 5% test


def row_errors(log, target):
    """Squared error of the match value per row: ((pred per 90 - actual per 90) x minutes / 90)^2."""
    actual, pred = TARGETS[target]
    w = log["weight"].to_numpy()
    return ((log[pred].to_numpy() - log[actual].to_numpy()) * w) ** 2


def position_groups(log, transfers):
    """Position group per row from the player's latest transfers.csv row with Season <= the row's season."""
    t = transfers[["Player", "Season", "Pos"]].dropna().copy()
    t["g"] = t["Pos"].str.split(",").str[0].str.strip().map(POSITION_GROUP)
    t = t.sort_values("Season", kind="stable")
    by = {p: (g["Season"].to_numpy(), g["g"].to_numpy()) for p, g in t.groupby("Player")}
    out = []
    for p, s in zip(log["Player"].to_numpy(), log["Season"].to_numpy()):
        v = by.get(p)
        i = np.searchsorted(v[0], s, side="right") - 1 if v is not None else -1
        out.append(v[1][i] if i >= 0 and isinstance(v[1][i], str) else None)
    return np.array(out, dtype=object)


def era_groups(log):
    return np.where(log["Data_Source"].to_numpy() == "fbref", "fbref", "FPL").astype(object)


def stage_groups(log, first_season=2018):
    """Entrant for a player's first two logged seasons when he is first logged in first_season or later.

    Players first logged in 2017 count as established: the data starts then, so their entry is unknown.
    """
    s0 = log.groupby("Player")["Season"].transform("min").to_numpy()
    season = log["Season"].to_numpy()
    return np.where((s0 >= first_season) & (season <= s0 + 1), "entrant", "established").astype(object)


def default_groups(log, transfers=None):
    if transfers is None:
        transfers = pd.read_csv(paths.current_file("transfers.csv"), encoding="utf-8-sig")
    return {"position": position_groups(log, transfers), "era": era_groups(log), "stage": stage_groups(log)}


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def score_by_group(err_base, err_arm, players, labels, n_boot=N_BOOT, seed=SEED):
    """Per-group change (arm v base), its interval, detectable effect and difference from the other groups.

    Rows whose label is None are left out. Bootstrap resamples players (all of a player's rows move together), the
    same draws for every group, so each group's difference from the rest is paired.
    """
    keep = np.array([lab is not None for lab in labels])
    pl, lab = np.asarray(players)[keep], np.asarray(labels, dtype=object)[keep]
    eb, ea = np.asarray(err_base)[keep], np.asarray(err_arm)[keep]
    p_codes, p_index = pd.factorize(pl)
    groups = sorted(set(lab))
    g_codes = np.array([groups.index(x) for x in lab])
    P, G = len(p_index), len(groups)
    mb, ma = np.zeros((P, G)), np.zeros((P, G))
    np.add.at(mb, (p_codes, g_codes), eb)
    np.add.at(ma, (p_codes, g_codes), ea)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(n_boot)]).astype(float)
    sb, sa = w @ mb, w @ ma
    with np.errstate(divide="ignore", invalid="ignore"):
        change = sa / sb - 1
        rest = (sa.sum(1, keepdims=True) - sa) / (sb.sum(1, keepdims=True) - sb) - 1
    diff = change - rest
    out = []
    for j, g in enumerate(groups):
        b_g, a_g = mb[:, j].sum(), ma[:, j].sum()
        b_r, a_r = mb.sum() - b_g, ma.sum() - a_g
        point = a_g / b_g - 1 if b_g > 0 else np.nan
        point_rest = a_r / b_r - 1 if b_r > 0 else np.nan
        c, d = change[:, j], diff[:, j]
        c, d = c[np.isfinite(c)], d[np.isfinite(d)]
        p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) and G > 1 else np.nan
        out.append({
            "group": g, "rows": int((g_codes == j).sum()), "players": int((mb[:, j] > 0).sum()),
            "error_share": round(float(b_g / mb.sum()), 4),
            "change_pct": round(float(point) * 100, 4),
            "ci95_pct": [round(float(x) * 100, 4) for x in np.percentile(c, [2.5, 97.5])],
            "detectable_pct": round(float(POWER_Z * c.std()) * 100, 4),
            "diff_v_rest_pct": round(float(point - point_rest) * 100, 4) if G > 1 else None,
            "diff_ci95_pct": [round(float(x) * 100, 4) for x in np.percentile(d, [2.5, 97.5])] if G > 1 else None,
            "p_diff": max(float(p), 1 / n_boot) if np.isfinite(p) else None,
        })
    return out


def report(base, arms, mask, groups=None, n_boot=N_BOOT, seed=SEED):
    """Group tables for each target and split, with Holm-adjusted p-values across all of them.

    Args:
        base: {target: control log} (the same log for every target is fine).
        arms: {target: candidate log}, aligned with its base row for row.
        mask: rows to score (e.g. the test seasons), a boolean array over the logs' rows.
        groups: {split: label per row}; default_groups of the first base log if None.
    """
    first = next(iter(base.values()))
    for t in arms:
        assert len(base[t]) == len(arms[t]) and all(
            (base[t][c].to_numpy() == arms[t][c].to_numpy()).all() for c in KEY), f"{t}: logs not aligned"
        assert all((base[t][c].to_numpy() == first[c].to_numpy()).all() for c in KEY), f"{t}: base rows differ"
    groups = default_groups(first) if groups is None else groups
    players = first["Player"].to_numpy()
    res = {"rows": int(mask.sum()), "targets": {}}
    flat = []
    for t in arms:
        eb, ea = row_errors(base[t], t), row_errors(arms[t], t)
        total = {"change_pct": round(float(ea[mask].sum() / eb[mask].sum() - 1) * 100, 4)}
        res["targets"][t] = {"all_rows": total, "splits": {}}
        for split, labels in groups.items():
            lab = np.where(mask, labels, None)
            rows = score_by_group(eb, ea, players, lab, n_boot, seed)
            res["targets"][t]["splits"][split] = rows
            flat += [r for r in rows if r["p_diff"] is not None]
    for r, adj in zip(flat, holm([r["p_diff"] for r in flat]) if flat else []):
        r["p_diff_holm"] = round(float(adj), 4)
        r["differs"] = bool(adj < 0.05)
    res["tests_corrected"] = len(flat)
    res["any_difference"] = any(r["differs"] for r in flat)
    return res


def table(res):
    """The report as plain text, one block per target and split."""
    lines = [f"{res['rows']} rows scored; {res['tests_corrected']} group differences Holm-corrected; "
             f"any difference: {res['any_difference']}"]
    for t, tr in res["targets"].items():
        lines.append(f"\n{t}: all rows {tr['all_rows']['change_pct']:+.3f}%")
        for split, rows in tr["splits"].items():
            lines.append(f"  {split}")
            lines.append(f"    {'group':12} {'rows':>7} {'players':>7} {'share':>6} {'change %':>9} {'95% CI':>18} "
                         f"{'detect %':>8} {'diff v rest':>11} {'p Holm':>7}")
            for r in rows:
                ci = f"[{r['ci95_pct'][0]:+.2f}, {r['ci95_pct'][1]:+.2f}]"
                diff = f"{r['diff_v_rest_pct']:+.3f}" if r["diff_v_rest_pct"] is not None else "-"
                ph = f"{r['p_diff_holm']:.3f}" if "p_diff_holm" in r else "-"
                lines.append(f"    {r['group']:12} {r['rows']:7d} {r['players']:7d} {r['error_share']:6.3f} "
                             f"{r['change_pct']:+9.3f} {ci:>18} {r['detectable_pct']:8.2f} {diff:>11} {ph:>7}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("arm")
    ap.add_argument("--xag-base", help="control log for xAG when it differs from the npxG one")
    ap.add_argument("--xag-arm", help="candidate log for xAG when it differs from the npxG one")
    ap.add_argument("--seasons", nargs=2, type=int, default=[2023, 2026], help="first and last scored season")
    ap.add_argument("--out", help="write the report here as JSON")
    a = ap.parse_args()
    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", low_memory=False)  # noqa: E731
    base_n, arm_n = read(a.base), read(a.arm)
    base = {"npxG": base_n, "xAG": read(a.xag_base) if a.xag_base else base_n}
    arms = {"npxG": arm_n, "xAG": read(a.xag_arm) if a.xag_arm else arm_n}
    season = base_n["Season"].to_numpy()
    res = report(base, arms, (season >= a.seasons[0]) & (season <= a.seasons[1]))
    print(table(res))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
