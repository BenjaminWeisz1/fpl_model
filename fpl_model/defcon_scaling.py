"""
Minutes-scaling of defcon threshold probabilities -- the one copy.

The defcon model predicts P(defensive contribution >= threshold | 90 minutes).
To use that for a player expected to play fewer than 90 minutes, invert the
probability back to an implied mean defcon rate through the NB(r=3*mu, p=0.75)
relationship used throughout this project, scale the mean by xMins/90, then
recompute the probability at the scaled mean.

``fpl_model/defcon/predict.py`` does the inversion itself and writes both the
unscaled probability (``Probability_at_90min``) and its own scaled column; the
inverted mean is then carried through ``simulation_features.csv`` as
``Defcon_Mu90``. Anything in part 2 of the pipeline that needs a point-estimate
probability should re-scale that mu with the CURRENT expected minutes through
``prob_at_minutes`` here (or over the minutes he may get, ``hit_chance``), because predict.py runs in part 1, a day or more
before the minutes forecast is refreshed.
"""
import functools

import numpy as np
from scipy import stats

from fpl_model import config
from fpl_model.clean_sheet_exposure import SUB_OFF_SPREAD
from fpl_model.league_rates import minute_bands

__all__ = ["DEFCON_P90_MAX", "DEFENDER_POINTS_FACTOR", "MINUTE_COLUMNS", "hit_chance", "mean_at_chance", "nb_sf", "points_mu90",
           "points_prob_at_90", "prob_at_minutes"]

# A 90-minute chance above this is clipped before it is turned into a mean: near 1 the mean runs away (§97, §98).
DEFCON_P90_MAX = 0.98
FPLREVIEW_MATCH = 95     # FPL Review counts a full match as 95 minutes
# simulation_features.csv: FPL Review's chances that a player plays the whole match, starts and is taken off, and is
# brought on, with the mean minute he goes off and the mean minutes after coming on. Blank without a capture.
MINUTE_COLUMNS = ["Full", "Taken_Off", "Off_Minute", "Brought_On", "On_Minutes"]

# CHANGELOG §153/§159: defender forecasts run under FPL's real Defensive_Contribution hits. Fitted on all FPL-era
# held-out rows; refit when a season ends. Defcon points, charts and player_ratings.csv: bonus keeps the raw Defcon_Mu90.
DEFENDER_POINTS_FACTOR = 1.083
_POINTS_CALIBRATION = config.get("DEFCON_POINTS_CALIBRATION")


def nb_sf(mu, k, p: float = 0.75):
    """P(X > k) for X ~ NB(r=3*mu, p); vectorised over *mu* and *k*."""
    r = np.maximum(3 * np.asarray(mu, dtype=float), 1e-9)
    return 1.0 - stats.nbinom.cdf(k, r, p)


def points_mu90(mu90, pos):
    """*mu90* on FPL's real defcon scale, for points: defenders (Pos "D") times the §153 factor, others unchanged."""
    mu = np.asarray(mu90, dtype=float)
    if not _POINTS_CALIBRATION:
        return mu
    return np.where(np.asarray(pos) == "D", mu * DEFENDER_POINTS_FACTOR, mu)


def points_prob_at_90(prob90, pos, threshold=10):
    """A 90-minute defcon probability on FPL's real scale: through the implied mean for defenders, others unchanged."""
    prob = np.asarray(prob90, dtype=float)
    grid = np.linspace(0.01, 40, 8000)
    mu = np.interp(prob, nb_sf(grid, threshold - 1), grid)
    return np.where(np.isnan(prob), np.nan, np.where(np.asarray(pos) == "D", nb_sf(points_mu90(mu, "D"), threshold - 1), prob))


def prob_at_minutes(mu90, xmins, threshold):
    """P(defcon stat >= threshold) for a player expected to play *xmins*.

    *mu90* is the 90-minute mean defcon rate (``Defcon_Mu90`` in
    simulation_features.csv), *threshold* the position's defcon threshold.
    Vectorised: all three arguments may be arrays or Series.
    """
    mu_scaled = np.asarray(mu90, dtype=float) * np.asarray(xmins, dtype=float) / 90.0
    return nb_sf(mu_scaled, np.asarray(threshold) - 1)


_MEANS = np.linspace(1e-6, 60, 60_001)


@functools.cache
def _chances(threshold):
    return nb_sf(_MEANS, threshold - 1)


def mean_at_chance(prob, threshold):
    """The 90-minute mean behind each 90-minute chance of reaching *threshold* (one number); 0 for a chance of 0."""
    prob = np.minimum(np.asarray(prob, dtype=float), DEFCON_P90_MAX)
    return np.where(prob <= 1e-9, 0.0, np.interp(prob, _chances(int(threshold)), _MEANS))


def _over_review_minutes(mu90, rows, threshold):
    """Chance over playing the whole match, being taken off (a spread of minutes around the mean one) and being brought on."""
    out = (rows["Full"].to_numpy(dtype=float) * prob_at_minutes(mu90, 90.0, threshold)
           + rows["Brought_On"].to_numpy(dtype=float)
           * prob_at_minutes(mu90, rows["On_Minutes"].fillna(0.0).to_numpy() * 90 / FPLREVIEW_MATCH, threshold))
    off = rows["Taken_Off"].gt(0).to_numpy()
    minute = np.arange(1, 90)
    weight = np.exp(-0.5 * ((minute - rows["Off_Minute"].to_numpy(dtype=float)[off][:, None]) / SUB_OFF_SPREAD) ** 2)
    weight = weight / weight.sum(axis=1, keepdims=True)
    chance = prob_at_minutes(mu90[off][:, None], minute[None, :], threshold[off][:, None])
    out[off] += rows["Taken_Off"].to_numpy(dtype=float)[off] * (weight * chance).sum(axis=1)
    return out


def _over_usual_minutes(mu90, rows, threshold):
    """Chance over 60+ minutes, a cameo or nothing, from P1 and P60; 60+ minutes are set to keep his expected minutes."""
    p60 = rows["P60"].to_numpy(dtype=float)
    p_cameo = np.clip(rows["P1"].to_numpy(dtype=float) - p60, 0, None)
    cameo = minute_bands()[1]
    long = np.divide(rows["xMins"].to_numpy(dtype=float) - p_cameo * cameo, p60, out=np.full(len(p60), 60.0), where=p60 > 0)
    return p60 * prob_at_minutes(mu90, np.clip(long, 60, 90), threshold) + p_cameo * prob_at_minutes(mu90, cameo, threshold)


def hit_chance(rows):
    """Chance of defcon points in each row of simulation_features.csv, averaged over the minutes the player may get.

    A chance isn't linear in minutes: 63 expected minutes that mean 88 or nothing are worth far more than a sure 63. On
    two sets of matches this forecast defcon points better than the chance at expected minutes (§337), which
    DEFCON_OVER_MINUTES=0 restores.
    """
    mu90 = points_mu90(rows["Defcon_Mu90"].fillna(0.0), rows["Pos"])
    threshold = rows["Threshold"].to_numpy()
    if not config.get("DEFCON_OVER_MINUTES"):
        return prob_at_minutes(mu90, rows["xMins"], threshold)
    review = (rows[["Full", "Taken_Off", "Brought_On"]].notna().all(axis=1).to_numpy() if "Full" in rows
              else np.zeros(len(rows), dtype=bool))
    out = np.zeros(len(rows))
    for at, chance in ((review, _over_review_minutes), (~review, _over_usual_minutes)):
        if at.any():
            out[at] = chance(mu90[at], rows[at], threshold[at])
    return out
