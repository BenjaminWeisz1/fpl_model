"""Clean sheets of midfielders taken off after 60 minutes.

A player taken off at 60-89 minutes keeps his clean sheet if his team concedes nothing while he is on. On 2018-2026 matches
this improved midfielders' clean-sheet forecasts and not defenders', who tend to be taken off when their team is behind, so
only midfielders get it (§334, §335).
"""
import numpy as np
from scipy.stats import norm

# Both from research/minutes_penalties_cs/validate_clean_sheet_exposure.py's rows: the share of his team's goals conceded
# while a midfielder taken off at 60-89 is on (2017-2024), and how many midfielders reaching 60 go off by 89 (2025-26),
# for a week without an FPL Review capture.
GOAL_SHARE = 0.78
USUAL_OFF_AFTER_60 = 0.46
# Standard deviation of the minute a starting midfielder is taken off, 2022/23-2024/25 (vaastav's minutes, starts = 1).
SUB_OFF_SPREAD = 13.4


def off_after_60(full, sub_off, sub_off_minute):
    """Chance that a player who reaches 60 minutes is taken off before the end.

    Args:
        full: FPL Review's chance that he plays the whole match.
        sub_off: Its chance that he starts and is taken off.
        sub_off_minute: The mean minute he is taken off.
    """
    full, sub_off = np.asarray(full, dtype=float), np.asarray(sub_off, dtype=float)
    late = sub_off * norm.sf((59.5 - np.asarray(sub_off_minute, dtype=float)) / SUB_OFF_SPREAD)
    reaching = full + late
    return np.divide(late, reaching, out=np.zeros_like(reaching), where=reaching > 0)


def clean_sheet_given_60(team_clean_sheet, off, position):
    """Chance of a clean sheet for a player who reaches 60 minutes: the team's, or for midfielders the mix of staying on
    and going off."""
    team = np.asarray(team_clean_sheet, dtype=float)
    off = np.where(np.asarray(position) == "M", np.asarray(off, dtype=float), 0.0)
    return (1 - off) * team + off * team ** GOAL_SHARE  # goals are Poisson: exp(-share x expected) = team ** share
