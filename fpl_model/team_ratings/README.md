# Team ratings

Exponential-smoothing attack and defence ratings for every Premier League
team, updated match by match from a blend of non-penalty xG (80%, red-card adjusted) and non-penalty goals (20%),
and used to forecast non-penalty goals in upcoming fixtures.

## Accuracy

<!-- accuracy:start (tools/accuracy_report.py) -->
*Computed 2026-12-07 by `tools/accuracy_report.py`.*

| Held-out season | Matches | Log loss, model | Log loss, baseline | Better by | MAE, model | MAE, baseline |
|---|---|---|---|---|---|---|
| 2023/24 | 380 | 1.4831 | 1.5825 | 6.3% | 0.919 | 1.003 |
| 2024/25 | 380 | 1.4462 | 1.5073 | 4.1% | 0.904 | 0.956 |
| 2025/26 | 380 | 1.4053 | 1.4333 | 2.0% | 0.869 | 0.908 |
| 2026/27 (to date) | 130 | 1.4293 | 1.4710 | 2.8% | 0.914 | 0.956 |
| All four | 1270 | 1.4433 | 1.5040 | 4.0% | 0.899 | 0.955 |

Non-penalty goals per team-match. Each season is predicted match by match from earlier results only, as the weekly pipeline runs. Baseline: every team at the earlier seasons' average home or away goals. Log loss, the measure the model is judged by, is the Poisson log loss of the goal counts per team-match (lower is better); it scores the whole predicted distribution of goals, which clean-sheet chances come from. MAE, the average miss in goals, is shown because it is easier to picture. The model's four settings (smoothing, xG weight, home advantage, money weight) are today's and were chosen with these seasons available, so the gain is a little flattering.
<!-- accuracy:end -->

## Production scripts

### red_card_adjust.py

Part-1 stage (`--apply`) before the ratings update. Using shot timing (the frozen Understat cache up to 2025/26,
FotMob shots and dismissal minutes from 2026/27), it writes `NPxG_Adj` for every red-card match: base npxG × a
shot-weighted mix of 0.8 for the side with more players and 1.2 for the side with fewer. It recomputes from the base
every run and leaves matches without a red card untouched; factors go to `red_card_factors.csv`. Non-penalty goals
are not adjusted.

Checks behind 0.8 / 1.2:
- `estimate_red_card_factors.py`: a man advantage raises a side's npxG per minute about 1.5× and a man down halves
  it (allowing for team strength, score and time); fully undoing that would take 0.66 / 1.95.
- `research/team_ratings/validate_red_card_variants.py`: out of time, no adjustment, 0.8 / 1.2, the stronger factors
  and ignoring post-red minutes all predict goals within 0.03% of each other; none beat 0.8 / 1.2.
- `research/team_ratings/diagnose_red_card_info.py`: a team that had a player sent off, or whose opponent did, does
  no better or worse than its ratings predict in its following match.

### update_team_ratings.py

The production ratings engine. Replays every match in
`data/current/sourced/match_results.csv` (2017–present) in chronological order,
updating each team's attack and defence rating with exponential smoothing
after every match:

```
alpha = 0.045          # smoothing weight per match
beta = 0.8             # weight of NPxG_Adj in the match target; 1 - beta goes to non-penalty goals
home_advantage ≈ 1.084 # multiplicative factor on the home side's expected goals; the away side gets 2 - it
money_weight = 0.3     # weight of the money prior when blended in at each season start
```

Expected non-penalty goals = attack × (opponent defence ÷ league mean NPG) × venue factor. After the match, attack
moves toward target ÷ expected (target = 0.8 × NPxG_Adj + 0.2 × NPG of goals scored) and defence the same way on goals
conceded: rating × (1 − alpha + alpha × target ÷ expected). The printed error is the MAE against actual NPG over every season; held-out accuracy is under Accuracy above.

Money priors (`data/current/lookups/money_priors_by_season.csv`) are team-strength anchors blended
into the ratings at each season start (promoted teams start at 100% money).
They come from `data/current/sourced/historical_money.csv`: each club's Transfermarkt squad value at
the 15 August cut-off (the club market-value page with `?stichtag=`, which
leaves out later signings) and its fbref wage bill. Each season's prior is a
regression of season goals for and against on the clubs' wage and value
shares, fitted on earlier seasons only. Outputs:

- `data/current/state/team_ratings_history.csv` — ratings snapshot after every match
- `data/current/state/team_ratings_current.csv` — the latest per-team ratings

### compute_preseason_ratings.py

Season-start only (the `--preseason` flag of `run_post_gameweek.py`). Blends
end-of-season ratings with next-season money priors for continuing teams and
uses money-only priors for newly promoted teams. Output: `data/current/state/team_ratings_preseason_2026.csv`.

### predict_fixture_goals.py

Forecasts non-penalty goals for and against each team for the next ten
rounds (the forecast window (`fpl_model/forecast_horizon.py`, 10 gameweeks since GW11 of 2026/27)) of `fixtures.csv` from the current ratings and home advantage.
Output: `data/current/forecasts/fixture_goal_predictions.csv` — the fixture-strength input every
downstream facet (penalties, clean sheets, bonus simulation) consumes.

### get_next_round.py

Small helper (imported by the defcon model and others) that determines the
next round to predict from `match_results.csv` and `fixtures.csv`.

### predicted_scores.py and predicted_table.py

Part-1 charts from `team_ratings_current.csv`: next gameweek's expected score of every fixture
(`images/next_gameweek/next_gw_predicted_scores.png`) and the predicted final table
(`images/team_ratings/predicted_table.png`, `data/current/forecasts/predicted_table.csv`). Both add penalties at the
league rate (`league_rates.penalty_rates()`) to the non-penalty goals; the table adds expected points from every
remaining fixture (independent Poisson goals) to the points already won.

## Periodic utilities

- `build_money_priors_lookup.py` — the original one-time extraction of money
  priors. Superseded: never rerun it (it fits in-sample).
- `rebuild_money_priors_past_only.py` — rewrites the completed seasons'
  priors (2017–2025; extend its `REBUILD` range each season) from earlier
  seasons only; dry run by default,
  `--apply` writes. Rerun `update_team_ratings.py` afterwards.
- `update_money_priors.py` — refreshes the current season's priors when
  `historical_money.csv` changes (ridge regression, via a companion script
  kept in `data/archive/`, outside this repo). It rewrites the whole priors
  file through pandas, which reformats the other seasons' numbers.

## Experiment and diagnostic scripts

These live in `research/team_ratings/` (see `research/README.md`), not in this folder. They are measuring tools, not
part of the weekly pipeline; none of them modifies the production ratings. The main ones:

- `ratings_fast.py` — a dict-based port of the production sequential loop
  (~800x faster), with `verify_against_reference()` fidelity checks.
  Imported as a module by the scripts below.
- `evaluate_team_ratings_oot.py` — out-of-time evaluation harness with
  rolling-origin cutoffs (2023–2026), frozen and walk-forward modes.
- `tune_team_ratings.py` — grid search over (alpha, beta, money_weight)
  scored by pooled Poisson log-loss on the held-out seasons; report-only,
  shipping a new parameter set is a separate manual decision.
- `kalman_team_ratings.py` — state-space (Kalman filter) reformulation
  experiment.
- `symmetric_update_team_ratings.py` — symmetric log-space update
  experiment.
- `discount_team_ratings.py` — promoted-team entry-discount experiment.
- `rebalance_team_ratings.py` — season-boundary rebalancing experiment.
