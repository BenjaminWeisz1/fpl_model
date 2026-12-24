"""Which extra stats add to the combined forecast, against a control fitted the same way (protocol addendum 1).

    python -u -X utf8 -m research.team_alignment.extras
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from fpl_model import paths
from research.team_alignment import alignment as al
from research.team_alignment import combined as cb

SETS = {"X0": [], "touch": ["touch"], "shots": ["shots"], "touch+shots": ["touch", "shots"], "cross": ["cross"],
        "corner": ["corner"], "f3": ["f3"], "bigc": ["bigc"], "keypass": ["kp"], "cross+corner": ["cross", "corner"],
        "cross+corner+kp": ["cross", "corner", "kp"], "cross+corner+kp+f3": ["cross", "corner", "kp", "f3"],
        "all": ["touch", "shots", "xgot", "goals", "assists", "f3", "cross", "corner", "bigc", "kp"]}


def load():
    """Frame, team table and features, with chances created added as a stream."""
    path = cb.OUT / "features_past.parquet"
    f = pd.read_parquet(al.OUT / "frame_ctx.parquet")
    t = pd.read_parquet(al.OUT / "teams.parquet")
    if not path.exists():
        pm = pd.read_csv(paths.VALIDATION / "fotmob_history_20261216" / "player_matches.csv", low_memory=False,
                         usecols=["match_id", "player_id", "chances_created"])
        key = pd.Series(pm.chances_created.to_numpy(), index=pm.match_id.astype(str) + "_fm" + pm.player_id.astype(str))
        if "kp" not in f:
            f["kp"] = np.nan
        f["kp"] = (f.match_id + "_" + f.Player).map(key)
        assert f.kp[~f.league.eq("premier_league")].notna().all()
        f.to_parquet(al.OUT / "frame_ctx.parquet")
        cb.EXTRA["kp"] = "kp"
        with ProcessPoolExecutor(4, initializer=_init) as pool:
            pd.concat(pool.map(cb.features, ["premier_league", *["bundesliga", "ligue_1", "laliga", "serie_a"]])).sort_index().to_parquet(path)
    return f, t, pd.read_parquet(path)


def _init():
    cb.EXTRA["kp"] = "kp"


def columns(f, t, x, c, names):
    """C3's columns plus each named extra at three memories."""
    X = cb.design(f, t, x, c, "C3")
    use = x["use_t_" + c].to_numpy()
    more = [x[f"e_{e}_{j}"].fillna(0).to_numpy() * use for e in names for j in (0, 2, 3)]
    return np.column_stack([X, *more]) if more else X


def ridge(X, y):
    G = X.T @ X
    return np.linalg.solve(G + 1e-3 * np.diag(np.diag(G) + 1e-9), X.T @ y)


def walk(f, X, y, m, fitter=ridge):
    """Expanding-season forecasts."""
    q, s = np.full(len(f), np.nan), f.Season.to_numpy()
    for yr in sorted(set(s[m])):
        tr, te = m & (s < yr), m & (s == yr)
        if tr.sum() > 5000:
            q[te] = X[te] @ fitter(X[tr], y[tr])
    return q


def trees(f, x, c, y, m, names):
    """Gradient-boosted trees on the per-unit features, weighted to the match-value squared error."""
    use = x["use_t_" + c].to_numpy()
    cols = [k for k in x.columns if k.startswith((f"t_{c}", f"r_{c}", "mix_")) or any(k.startswith(f"e_{e}_") for e in names)]
    Z = x[cols].assign(n=f.n_prior, start=f.Starter, prod=f["p_" + c] / use).to_numpy("float32")
    q, s = np.full(len(f), np.nan), f.Season.to_numpy()
    for yr in sorted(set(s[m])):
        tr, te = m & (s < yr), m & (s == yr)
        if tr.sum() > 5000:
            g = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=800, l2_regularization=50, random_state=1)
            q[te] = g.fit(Z[tr], (y / use)[tr], sample_weight=use[tr] ** 2).predict(Z[te]) * use[te]
    return q


def main():
    f, t, x = load()
    m = al.mask(f, al.CHOOSE) & ~f.league.eq("premier_league").to_numpy()
    pl = (f.league + f.Player).to_numpy()
    for name, c in (("npxG", "n"), ("xAG", "x")):
        y = f["y_" + c].to_numpy()
        c3 = cb.walk(f, cb.design(f, t, x, c, "C3"), y, m, "C3")
        k = ~np.isnan(c3)
        q0 = walk(f, columns(f, t, x, c, []), y, m)
        print(name, "X0 v C3", [float(v) for v in al.boot(((y - c3) ** 2)[k], ((y - q0) ** 2)[k], pl[k])])
        for s, names in SETS.items():
            if s == "X0":
                continue
            q = walk(f, columns(f, t, x, c, names), y, m)
            print(f"  {s:20s} v X0", [float(v) for v in al.boot(((y - q0) ** 2)[k], ((y - q) ** 2)[k], pl[k])])
        q = trees(f, x, c, y, m, SETS["all"])
        qa = walk(f, columns(f, t, x, c, SETS["all"]), y, m)
        print("  trees v linear, all features", [float(v) for v in al.boot(((y - qa) ** 2)[k], ((y - q) ** 2)[k], pl[k])])
        b = .5 * q + .5 * qa
        print("  half trees, half linear v linear", [float(v) for v in al.boot(((y - qa) ** 2)[k], ((y - b) ** 2)[k], pl[k])])


if __name__ == "__main__":
    main()
