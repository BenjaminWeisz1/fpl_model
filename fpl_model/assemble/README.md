# Predicted points assembly

The final stage of the pipeline: combines every facet into per-player,
per-gameweek predicted FPL points for the forecast window (`fpl_model/forecast_horizon.py`, 10 gameweeks since GW11 of 2026/27).

## Fixtures and their likelihood

Every fixture is forecast on its own, as if it is played, and counts in its gameweek at its likelihood: FPL Review's
chance that it is played that gameweek. A scheduled match usually has likelihood 1. A match FPL Review thinks may move
into a gameweek (a possible double) is added there with its likelihood, 0.06 for example, and still counts in the
gameweek FPL has it in at its own likelihood there. A gameweek's points, and each component of them, are the sum over
its fixtures of likelihood × the fixture's value, clean sheets, appearance points and bonus included (user decision).
A real double counts both matches in full.

### build_fixture_slate.py

Writes `data/current/forecasts/fixture_slate.csv`: one row per fixture and gameweek of the forecast window
(MatchID, Round, Home, Away, Likelihood, Scheduled). Scheduled fixtures come from `fixtures.csv` with their likelihood
from FPL Review's capture; unscheduled ones FPL Review lists are added with the season's MatchID for that pairing.
Without a capture for the window every scheduled fixture counts 1. Every later stage of part 2 forecasts these rows.

## Scripts

### build_simulation_features.py

Assembles the consolidated per-player, per-fixture feature table
`data/current/forecasts/simulation_features.csv` (one row per player and fixture of the slate, with its MatchID and
Likelihood), joining:

- appearance and 60+-minute probabilities per fixture (`minutes_probabilities_fixtures.csv`),
- goal/assist ratings (`player_goal_assist_ratings.csv`),
- fixture-level defcon probabilities (`predictions_defensive.csv`, and `predictions_defensive_later.csv` for a
  possible match scheduled after the window),
- penalty predictions per fixture (`penalty_predictions_fixtures.csv`),
- clean-sheet probabilities (`fixture_goal_predictions.csv` via team
  ratings), and
- the residual BPS baseline and position defaults
  (`residual_bps_baseline.csv`, `residual_bps_position_defaults.csv`).

Each row also carries its fixture opponent and venue for the next-gameweek
leaderboards.

The bonus simulation (`fpl_model/bonus/simulate_bonus.py`) consumes this table
— that is why this stage runs before it in the orchestrator.

### build_predicted_points.py

The assembly step. Reads `simulation_features.csv` plus the bonus
predictions and sums every facet into FPL points: appearance points,
non-penalty goals, assists, clean sheets (where position-eligible), penalty
outcomes, defcon threshold hits, bonus points, and goalkeeper saves.

Goalkeeper save rates are pooled from played FPL API goalkeeper history,
identified through `player_match_positions.csv`, scaled by expected minutes and
by the fixture: (expected goals conceded)^0.66, normalised to keep the pooled
level; this cut save-point squared error by 9% on 2019–2024. The bonus simulation uses
the same multiplier (`BONUS_SAVE_FIXTURE=0` reverts). Save points use the expected Poisson value of one point per three saves. The
separate five-point penalty-save award is not forecast because its observed rate
does not improve held-out point error over predicting zero.
Goals-conceded deductions use the Poisson expectation of one point per two goals,
with keeper exposure scaled by expected minutes. Goalkeepers do not receive
outfield defensive-contribution points. Penalty-taker points remain in `PenPts`;
that component does not represent penalty saves.

Output: `data/current/forecasts/predicted_points.csv` — one row per player with one
column per upcoming gameweek (headers are the actual gameweek numbers) and
a `Total` column, sorted by `Total` descending. Each gameweek is the likelihood-weighted sum of its fixtures;
`predicted_components.csv` keeps each fixture unweighted, with its MatchID and Likelihood.

The part-2 heatmap export includes a goalkeeper-specific leaderboard at
`images/predicted_points/predicted_points_gk.png`.

## Pipeline position

Both stages run automatically inside `run_pre_deadline.py` ("Simulation
features" then "Assemble predicted points", with "Bonus simulation" in
between). They depend on artifacts from the team-ratings, player-ratings,
defcon, minutes and penalty stages.

## Clean sheets of substituted midfielders

A player who reaches 60 minutes gets his team's clean-sheet chance. A midfielder taken off before the end only needs a clean
sheet while he is on, about 78% of the goals his side concedes, so his chance mixes the two by FPL Review's chance that he goes
off. On 2018-2026 matches this improved midfielders' forecasts but not defenders', who tend to be taken off when their team is
behind, so defenders keep the team's chance.

## Card points

`build_predicted_points.py` adds `CardPts` per gameweek: -(yellows/90 + 3 x reds/90) x xMins/90, from `fpl_model/card_points.py`. A yellow rate is the position rate x the player's shrunk record; a new player gets the position rate. Reds are pooled by position. Starts and cameos have their own yellow rates, mixed per fixture by (P1 - P60) x mean cameo length / raw xMins (`CARD_ROLE_MIX=trailing` uses the last five club matches instead), and a player one yellow short of a ban before its cut-off gets x 0.851 on the yellow rate.

## xMins clock

FPL Review's xMins sum to about 1,043 per team; recorded minutes sum to 990. `build_simulation_features.py` writes `xMins` on the recorded clock and keeps `xMins_Raw`. The scale is computed each run: 11 x 90 / the median team-gameweek total of FPL Review's xMins (`recorded_clock_scale`).
