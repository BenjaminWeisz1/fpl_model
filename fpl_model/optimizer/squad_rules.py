"""FPL squad rules and the bench weights, declared once for the transfer optimizer and the Free Hit pick.

BENCH_WEIGHTS is the share of a bench player's points a squad is credited with, by bench slot ("0" is the bench
keeper, "1"-"3" the outfield order); the transfer optimizer passes it to the solver as `bench_weights` (§148).
"""

BUDGET = 100.0                                    # a new squad's budget, £m
SQUAD = {"G": 2, "D": 5, "M": 5, "F": 3}          # players per position in a 15-man squad
STARTING_MIN = {"G": 1, "D": 3, "M": 2, "F": 1}   # fewest starters per position in a legal formation
STARTING_MAX = {"G": 1, "D": 5, "M": 5, "F": 3}
STARTERS = 11
MAX_PER_TEAM = 3
BENCH_WEIGHTS = {"0": 0.03, "1": 0.21, "2": 0.06, "3": 0.002}
