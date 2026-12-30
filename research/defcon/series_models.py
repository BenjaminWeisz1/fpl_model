"""Refits of the production defcon heads with changed features, forecast out of time as serving would, with cached fits.

Used by evaluate_series.py (steps 2-7 of the improvement series). A forecast trains on earlier seasons with the slot each
player filled and is served the one of his last appearance, as production does (step 2 found the usual slot worse).
"""
import hashlib
import pickle
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from fpl_model import paths
from fpl_model.assemble.build_simulation_features import DEFCON_P90_MAX
from fpl_model.defcon.defender_model import POSITIVE_EVIDENCE, CenteredIsotonic, monotonic_params
from fpl_model.defcon_scaling import DEFENDER_POINTS_FACTOR, nb_sf
from research.defcon.series_frames import THRESHOLD

FITS = paths.CACHE / "defcon_series" / "fits"
RF_MID = {"max_depth": 10, "min_samples_leaf": 3, "max_features": "sqrt"}
DEVELOPMENT, CONFIRMATION = (2022, 2023, 2024), (2025, 2026)
SERVED = {"played": "", "last": "Last_", "usual": "Usual_"}
_GRID = np.linspace(1e-6, 60, 60_001)


def implied_mean(prob, pos):
    """90-minute mean behind a 90-minute chance, before any points factor."""
    prob = np.minimum(np.asarray(prob, dtype=float), DEFCON_P90_MAX)
    return np.where(prob <= 1e-9, 0.0, np.interp(prob, nb_sf(_GRID, THRESHOLD[pos] - 1), _GRID))


def _matrix(d, cols, served="", **fixed):
    x = np.column_stack([d[f"{served}{c}" if c.startswith("Pos_") else c].to_numpy(dtype=float) for c in cols])
    for name, value in fixed.items():
        if name in cols:
            x[:, cols.index(name)] = value
    return x


def forecast(d, pos, cols, season, trees=400, seed=42):
    """Held-out 90-minute means of one season: {"played", "last", "usual"} slots and "neutral" (last slot, neutral fixture)."""
    cols = list(cols)
    train, val = d[d["Season"].lt(season)], d[d["Season"].eq(season)]
    x, y = _matrix(train, cols), train["Target"].to_numpy()
    key = hashlib.md5(repr((pos, cols, season, trees if pos == "M" else 0, seed)).encode() + x.tobytes() + y.tobytes()
                      + b"last" + _matrix(val, cols, "Last_").tobytes()).hexdigest()
    path = FITS / f"{pos}_{season}_{key}.pkl"
    if path.is_file():
        return pickle.loads(path.read_bytes())
    start = time.time()
    if pos == "D":
        params = monotonic_params(cols)
        params["monotonic_cst"] = [int(c in POSITIVE_EVIDENCE or c.startswith("EW")) for c in cols]
        model, calibrator = HistGradientBoostingClassifier(random_state=seed, **params), CenteredIsotonic()
    else:
        model = RandomForestClassifier(random_state=seed, n_jobs=-1, n_estimators=trees, **RF_MID)
        calibrator = IsotonicRegression(out_of_bounds="clip")
    scaler = StandardScaler().fit(x)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(model, scaler.transform(x), y, cv=folds, method="predict_proba")[:, 1]
    calibrator.fit(np.clip(oof, 1e-6, 1 - 1e-6), y)
    model.fit(scaler.transform(x), y)

    def mean(matrix):
        return implied_mean(calibrator.predict(model.predict_proba(scaler.transform(matrix))[:, 1]), pos)

    out = {name: mean(_matrix(val, cols, prefix)) for name, prefix in SERVED.items()}
    venue = val.groupby("IsHome")["VenueAvg"].mean()
    out["neutral"] = np.mean([mean(_matrix(val, cols, "Last_", OppFactor=1.0, IsHome=h, VenueAvg=venue[h])) for h in (0, 1)], axis=0)
    FITS.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    print(f"  fitted {pos} {season} {trees if pos == 'M' else ''} {time.time() - start:.0f}s", flush=True)
    return out


def points_factor(d):
    """Production's defender factor, which puts the model's mean on FPL's own count (2025/26 on); 1 elsewhere."""
    return np.where(d["_pos"].eq("D") & d["Season"].ge(2025), DEFENDER_POINTS_FACTOR, 1.0)
