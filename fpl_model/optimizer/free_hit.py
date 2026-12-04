"""The optimal one-gameweek Free Hit squad, for the next-gameweek chart (export_weekly_heatmaps.py).

A Free Hit is a one-week decision, so this is a small mixed-integer problem over one gameweek's predicted points,
solved with HiGHS through scipy (no multi-week optimizer). It picks 15 players (2 GK, 5 DEF, 5 MID, 3 FWD, at most
three per club, within £100.0m) and maximises

    points of a legal starting XI + the captain's points once more
    + bench keeper's points x BENCH_WEIGHTS["0"] + outfield bench slot k's points x BENCH_WEIGHTS[k], k = 1..3

with the transfer optimizer's bench weights (squad_rules.py). A tiny price term breaks ties toward the cheaper squad,
so the same inputs always give the same team.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from fpl_model.optimizer.squad_rules import (
    BENCH_WEIGHTS,
    BUDGET,
    MAX_PER_TEAM,
    SQUAD,
    STARTERS,
    STARTING_MAX,
    STARTING_MIN,
)

_TIE_BREAK = 1e-4   # points per £1m: far below any real points difference
ROLES = ("squad", "start", "captain", "bench1", "bench2", "bench3")


def solve_free_hit(players: pd.DataFrame, budget: float = BUDGET) -> pd.DataFrame:
    """Best Free Hit squad from *players* (columns Player, Pos in G/D/M/F, Team, Price in £m, Points).

    Returns the 15 chosen rows with Role ("captain", "start" or "bench"), Bench_Order (0 = bench keeper, 1-3 the
    outfield order, NaN for starters) and Score (the points the objective credits each player with).
    """
    df = players.reset_index(drop=True)
    n = len(df)
    pts = df["Points"].fillna(0.0).to_numpy(float)
    price = df["Price"].to_numpy(float)
    pos = df["Pos"].to_numpy()
    gk = (pos == "G").astype(float)
    outfield = 1.0 - gk
    block = {r: slice(i * n, (i + 1) * n) for i, r in enumerate(ROLES)}
    nv = len(ROLES) * n

    c = np.zeros(nv)   # milp minimises: negate the points
    c[block["squad"]] = -(BENCH_WEIGHTS["0"] * pts * gk) + _TIE_BREAK * price
    c[block["start"]] = -(pts - BENCH_WEIGHTS["0"] * pts * gk)   # a starting keeper is not also the bench keeper
    c[block["captain"]] = -pts
    for k in (1, 2, 3):
        c[block[f"bench{k}"]] = -BENCH_WEIGHTS[str(k)] * pts

    rows, lo, hi = [], [], []

    def add(coefs, low, high):
        row = np.zeros(nv)
        for role, vec in coefs.items():
            row[block[role]] += vec
        rows.append(row)
        lo.append(low)
        hi.append(high)

    for p, count in SQUAD.items():
        mask = (pos == p).astype(float)
        add({"squad": mask}, count, count)
        add({"start": mask}, STARTING_MIN[p], STARTING_MAX[p])
    add({"start": np.ones(n)}, STARTERS, STARTERS)
    add({"captain": np.ones(n)}, 1, 1)
    add({"squad": price}, 0, budget)
    for team in df["Team"].unique():
        add({"squad": (df["Team"] == team).to_numpy(float)}, 0, MAX_PER_TEAM)
    for k in (1, 2, 3):
        add({f"bench{k}": outfield}, 1, 1)                          # each outfield bench slot is filled once
    # Per-player links, as sparse blocks [squad | start | captain | bench1 | bench2 | bench3]:
    eye, zero, of = sparse.identity(n), sparse.csr_matrix((n, n)), sparse.diags(outfield)
    links = sparse.vstack([
        sparse.hstack([-eye, eye, zero, zero, zero, zero]),   # a starter is in the squad
        sparse.hstack([zero, -eye, eye, zero, zero, zero]),   # the captain starts
        sparse.hstack([-of, of, zero, eye, eye, eye]),        # an outfield squad player starts or fills one slot
    ])
    ub = np.ones(nv)
    for k in (1, 2, 3):
        ub[block[f"bench{k}"]] = outfield                             # keepers never fill an outfield bench slot
    constraints = [LinearConstraint(sparse.csr_matrix(np.array(rows)), lo, hi),
                   LinearConstraint(links.tocsr(), -np.inf, 0)]
    res = milp(c, constraints=constraints, integrality=np.ones(nv),
               bounds=Bounds(np.zeros(nv), ub))
    if not res.success:
        raise RuntimeError(f"Free Hit solve failed: {res.message}")
    x = np.round(res.x).astype(int)
    take = {r: x[block[r]] for r in ROLES}

    out = df.copy()
    out["Role"] = np.where(take["captain"] == 1, "captain", np.where(take["start"] == 1, "start", "bench"))
    order = np.full(n, np.nan)
    order[(take["squad"] == 1) & (take["start"] == 0) & (gk == 1)] = 0
    for k in (1, 2, 3):
        order[take[f"bench{k}"] == 1] = k
    out["Bench_Order"] = order
    out = out[take["squad"] == 1].copy()
    weight = out["Bench_Order"].map(lambda b: BENCH_WEIGHTS[str(int(b))] if pd.notna(b) else np.nan)
    out["Score"] = np.where(out["Role"] == "captain", 2 * out["Points"],
                            np.where(out["Role"] == "start", out["Points"], out["Points"] * weight))
    return out.reset_index(drop=True)


def formation(squad: pd.DataFrame) -> str:
    """'3-5-2'-style formation of the starting XI."""
    starters = squad[squad["Role"] != "bench"]
    return "-".join(str(int((starters["Pos"] == p).sum())) for p in ("D", "M", "F"))
