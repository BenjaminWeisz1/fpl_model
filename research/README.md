# Research

The experiments behind the model, kept apart from the production package (`fpl_model/`).
Nothing in the weekly pipeline imports this folder.

Every change to a production model was tested here first. Each test was pre-registered with an
expected direction and size of effect, scored out of time against the incumbent model, and
reported whether it passed or failed. Most candidates failed and were not adopted. Their scripts
stay here as the record of what was tried.

| Folder | What it tests |
|---|---|
| `team_ratings/` | Alternative team-rating models (Kalman filter, Elo and odds priors, promoted-team learning, Dixon-Coles), money priors, red-card factors, manager tenures, and the out-of-time harness `evaluate_team_ratings_oot.py` that the others share |
| `player_ratings/` | The goal/assist rating loop: learning rates, priors for new arrivals, youth and returning players, position effects, opponent adjustments, calibration of FPL-era expected assists. `group_scoring.py` scores any candidate by position, era and career stage, so a gain in one group can't hide a loss in another |
| `defcon/` | The defensive-contribution classifiers: monotonic constraints, feature sets, recency, opponent effects, calibration |
| `bonus/` | The bonus-points simulation: accounting checks, pass bands, FPL-only assists, team-goal coherence, keeper bonus |
| `assemble/` | Points assembly: keeper saves and shots, team coherence, error breakdowns by player and component |
| `absence/` | Effects of fixture congestion and key-player absence |
| `optimizer/` | Solver speed benchmarks; FPL Review's chances of not playing checked against history; the bench and vice-captain cover terms, tested on squads drawn at random from the overall league (adopted for Deep solves) |
| `solio/` | Our projections and Solio's scored against outcomes, overall and for defensive contributions; attacking defenders' forecasts compared with Solio's and FPL Review's |
| `fotmob_history/` | A simplified goal/assist rating loop run on four other European leagues (2020/21–2025/26, FotMob match pages), for questions the Premier League alone has too few matches to answer; first used to show that the Premier League's under-forecast after big role moves does not replicate elsewhere, then that the npxG learning-rate floors (0.035, and 0.018 for centre-backs) do, that Opta xA undercounts forwards' assists in every league, and that a rating filter which treats cameos as noisy readings improves forecasts there |
| `team_alignment/` | Tying goal and assist ratings to the team forecasts: a player's share of his team's expected goals, role changes, box touches, set pieces and passing stats, scored on five leagues. The combined version forecast better on held-out data, narrowed the gap between strong and weak teams and was adopted; `compare_versions.py` scores it against the previous model each gameweek |
| `shot_context/` | Whether Opta's xG is right on average for weak-foot shots, headers, fast breaks, set pieces and cut-inside curlers, on five leagues: curlers score more than their xG and the other four less |
| `general/` | Card-point models (exposure, suspensions) |

## Running a script

From the repository root, as a module:

```
python -m research.player_ratings.validate_npxg_floor
```

Scripts read the local `data/` folder, which is not published. Results go to
`data/validation/<experiment>_<date>/`.

## Re-checks scheduled for the end of the 2026/27 season

These scripts stay runnable because a decision depends on rerunning them on a full new season:
`team_ratings/promoted_learning_team_ratings.py`, `team_ratings/validate_promoted_learning_other_leagues.py`,
`team_ratings/validate_kalman_other_leagues.py`, `team_ratings/evaluate_team_ratings_oot.py`,
`player_ratings/validate_npxg_floor.py`, `player_ratings/validate_defender_npxg.py`,
`player_ratings/validate_position_forms.py`, `player_ratings/diagnose_source_club.py`,
`assemble/validate_keeper_shots_later.py`, `assemble/validate_keeper_saves_later.py`.

## Experiments whose hooks were removed from production

The rating loop no longer carries switches for experiments that failed: the role factor, same-player move
factors, a fitted youth multiplier, a fitted prior for returning players and position rates from match slots.
Their scripts still score the logs already saved, but regenerating those logs stops with a message: check out
commit `50f87f4` to rerun them. `player_ratings/position_rates.py` and `player_ratings/role_shares.py`, the
tables those experiments used, live here now.
