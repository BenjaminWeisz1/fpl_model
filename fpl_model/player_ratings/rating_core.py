"""The goal/assist rating loop's core arithmetic: the per-90 prediction, the learning rate and the update.

Shared by build_player_ratings.smooth_ratings (production, Premier League) and the simplified loop that replays other
leagues' FotMob matches (research/fotmob_history), so a research answer uses the same update as production. Only
league-neutral steps live here; priors from transfers.csv, the returner blend and the entrant position update stay in
build_player_ratings. Keep each product's order: regrouping changes the floating-point result and the regression check.
"""
from __future__ import annotations


def venue_coefficient(venue: str, home_advantage: float) -> float:
    """Return the venue multiplier: home_advantage at home, 2 - home_advantage away, so the two average 1."""
    return home_advantage if venue == "Home" else (2 - home_advantage)


def predict_per90(rating: float, venue_coef: float, opp_ratio: float, beta: float, uplift: float) -> float:
    """Return the per-90 prediction of one match.

    Args:
        rating: The player's per-90 rating on the starter scale before the match.
        venue_coef: venue_coefficient()'s value.
        opp_ratio: The opponent's expected goals conceded over the league mean.
        beta: The exponent damping the opponent factor.
        uplift: The substitute uplift for the row's minutes band (1 for a starter).
    """
    return rating * venue_coef * opp_ratio ** beta * uplift


def learning_rate(prior_matches: int, k_prior: float, floor: float, minutes: float) -> float:
    """Return the update's weight: 1 / (matches + K), never below the floor, scaled by minutes / 90.

    The starting rating counts as K matches of evidence; after enough matches the floor keeps the rating responsive.
    """
    return max(1 / (prior_matches + k_prior), floor) * (minutes / 90.0)


def update_rating(rating: float, actual_per90: float, pred_per90: float, alpha: float) -> float:
    """Return the rating moved a share alpha of the way from its prediction towards the actual, multiplicatively.

    A prediction of 0 or less leaves the rating unchanged (the ratio is undefined).
    """
    if pred_per90 > 0:
        ratio = actual_per90 / pred_per90
        rating *= 1 + alpha * (ratio - 1)
    return rating
