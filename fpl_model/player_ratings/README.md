# Player goal/assist ratings

Per-player non-penalty goals per 90 minutes (NPG) and assists per 90
(Assists) — the attacking facet of the points pipeline.

## Accuracy

How well the goal/assist ratings predict each player-match.

<!-- accuracy:start (tools/accuracy_report.py) -->
*Computed 2026-12-24 by `tools/accuracy_report.py`.*

| Held-out season | Rows | Target | Squared error, model | Squared error, baseline | Better by |
|---|---|---|---|---|---|
| 2025/26 | 11492 | npxG | 0.0258 | 0.0274 | 5.8% |
| 2026/27 (to date) | 4934 | npxG | 0.0261 | 0.0285 | 8.2% |
| 2025/26 | 11492 | xAG | 0.0104 | 0.0118 | 11.8% |
| 2026/27 (to date) | 4934 | xAG | 0.0107 | 0.0129 | 16.9% |

Per player-match: the match's npxG or xAG against the rating's prediction made before the match, times the minutes played. Baseline: the player's own average per 90 from his earlier matches (the league's, for his first), times the minutes played. The model's settings were chosen with these seasons available, so the gain is a little flattering.
<!-- accuracy:end -->

## Scripts

### build_player_match_stats.py

One-off, already run: it refuses to overwrite the file, because a rebuild would delete the current season.
It built the unified match-history table `data/current/sourced/player_match_stats.csv`
by concatenating:

- fbref player match stats 2017–2024 (`data/raw/all_player_stats.csv`), and
- FPL-API player match stats from 2025 on
  (`data/raw/player_stats_2025_with_npg.csv`),

with a `Data_Source` column marking each row's origin. Every downstream
player model (goal/assist ratings, defcon, residual BPS) reads this file.

### build_player_ratings.py

The rating engine. Computes NPG/90 and Assists/90 for every player from the
match history, with:

- team-ratings context from `team_ratings_history.csv` /
  `team_ratings_preseason_2026.csv` (how strong the player's team is at
  scoring),
- league coefficients (`league_coefficients.csv`) and position combinations
  (`position_combinations.csv`, single positions only; a multi-position entry such
  as `W,AM,FW` is computed as their weighted average with each listed position
  counting twice the next, 4:2:1) for cross-season comparability,
- shrinkage-corrected conversion rates so low-minute players don't produce
  extreme per-90 values: NPG/90 = npxG rating × (career NPG + 55 m) / (career npxG + 55), where m is 1 for everyone
  but centre-backs, who score about 15% fewer goals than their npxG and are shrunk towards their own average
  (`GOAL_MODEL_FINISHING=one` goes back to 30 and 1 for everyone). On five leagues this forecast goals slightly better
  and removed about half of the over-forecast of centre-backs' goals; shrinking harder alone did not,
- starting ratings from `transfers.csv` (youth, second-season, missed-season and
  arrival rows), with returners' new-league priors blended in at their first match back,
- new-player priors from `new_player_priors.csv` for arrivals from other leagues (next section),
- player red-card factors from `red_card_player_factors.csv`, which turn npxG and xAG
  in matches with a red card into their 11 v 11 equivalent,
- expected assists calibrated to real assists for forwards and centre-backs in the
  FPL era (Opta xA under-states forwards' assists and over-states centre-backs'), with
  factors computed each run from the 2022–2024 overlap (`xag_source_scale.py`),
- a position update for entrants: during a player's first two seasons, the position
  part of the starting rating moves towards the rates of the slots he has actually played.

The per-match arithmetic (the prediction, the learning rate and the rating update) is in `rating_core.py`, shared
with the research loop that runs the same rating on other leagues (`research/fotmob_history/`).

This loop learns each player's own rate and doesn't look at how good his team is forecast to be. Its ratings are the
starting point of the next step, and are also saved on their own in `player_goal_assist_ratings_loop.csv`: they were
the live ratings until gameweek 17 of 2026/27.

### team_linked_ratings.py

Ties the loop's ratings to the team ratings, run by `build_player_ratings.py`. The loop under-forecast strong teams'
players and over-forecast weak teams'. The live rating of an outfield player is a weighted sum of:

- his averages at four memory lengths, both as a share of his team's forecast and relative to opponent and venue,
  shrunk towards the average of the roles he has played;
- the same averages of the usual output of those roles, so a change of role counts from the first match;
- the loop's rating, which counts for more the fewer matches he has;
- for assists only, his crosses, corners, key passes and passes into the final third (FotMob match pages, collected by
  `fpl_model/fetch/build_fotmob_player_stats.py`, from 2024/25).

A player's first 20 Premier League matches move him in equal steps from the loop's rating to this one, because the new
rating was no better than the loop's that early and worse for debutants. Goalkeepers keep the loop's rating.

The weights are frozen in `team_linked_weights.json`. They were fitted on the Bundesliga and Ligue 1, then checked on
LaLiga, Serie A and the Premier League, where they cut squared error for both targets. The gap between strong and weak
teams narrowed but did not close for real goals. Box touches and shots helped npxG in the other leagues but not in the
Premier League, so they are left out. Adopted by user decision; `GOAL_MODEL_TEAM_LINK=0` goes back to the loop's ratings.
`python -m research.team_alignment.compare_versions` scores the two on each gameweek.

### new_player_priors.py, build_new_player_priors.py

Goal/assist priors for players new to the PL. Arrivals from La Liga, Bundesliga,
Serie A, Ligue 1 and the RFPL use their last three seasons from the frozen
Understat league files (`fpl_model/fetch/fetch_understat_leagues.py`), recency-weighted;
all others use their manual `transfers.csv` values. A fitted league factor (partially
pooled), position-prior shrinkage and new-team factor turn them into a per-90 prior;
FPL-era xAG priors are scaled by the ratio of FPL-era to 2017–2024 PL xAG per 90, computed
each run (currently 0.921: FPL expected assists run below fbref xAG).
The parameters are frozen in `new_player_prior_params.json` (`--fit` refits them; that
needs a new pre-registration). The builder runs as a part-1 stage before the ratings
and writes `data/current/state/new_player_priors.csv`; only rows marked `Adopted` (league
groups that passed the out-of-time test) are used. On this Understat path only Ligue 1
passed; RFPL arrivals keep their manual `transfers.csv` values.

Championship arrivals found in the frozen FotMob league lists (`data/raw/fotmob/`,
`fpl_model/fetch/fetch_fotmob_leagues.py`) use the FotMob-path model in `fotmob_priors.py` instead: up to three
FotMob seasons, parameters in `new_player_prior_params_fotmob.json`. Every Championship arrival without notes, and
by user decision every La Liga, Bundesliga and Serie A arrival, uses that structure refit on the current rating loop
(`new_player_prior_params_refit.json`, `--fit-refit`); tagged Championship arrivals (mid-season, two leagues) get
the fitted prior too. Hand-found FotMob IDs live in `data/current/lookups/fotmob_id_overrides.csv`.

Loop settings (each an environment setting in `fpl_model/config.py`):
- a new player's starting rating counts as K = 16 matches of evidence (`GOAL_MODEL_PRIOR_K`);
- the opponent factor is dampened to (concede / mean)^β with β = 0.7 for npxG and 0.8 for xAG, in the loop and in
  `build_simulation_features.py` (`GOAL_MODEL_OPP_BETA_NPG` / `_AST`);
- how a rating learns from each match (`GOAL_MODEL_SMOOTHING`): the npxG rating uses a filter that treats each match
  as a noisy reading, so a cameo moves the rating little and doesn't use up its learning, with steady full-match rates
  of 0.033 (0.018 for centre-backs' npxG by match position). Adopted by user decision: it improved npxG forecasts on
  the Premier League and on four other leagues; for xAG it did not, so xAG keeps the schedule below; a season-end
  check guards against harm (`=rule` reverts, `=filter` uses it for both);
- learning-rate floors of that schedule: 0.035 for npxG (`GOAL_MODEL_ALPHA_NPG`; `=0.025` reverts), 0.018 for centre-backs' npxG by
  match position (`GOAL_MODEL_ALPHA_NPG_CB`; `=0.035` reverts) and 0.025 for xAG (`GOAL_MODEL_ALPHA`). A separate
  floor for each position was tested and failed;
- the forward/centre-back xAG calibration (`GOAL_MODEL_XAG_CALIBRATION=fw_cb`; `=off` reverts) and the entrant
  position update (`GOAL_MODEL_POS_UPDATE`, strength 0.4 for npxG and 0.35 for xAG; `=0` reverts), both adopted by
  user decision and due a season-end re-check.

Set pieces are about a fifth of npxG and xA; there is no set-piece taker model yet.

Validation and experiments are in `research/player_ratings/`: `validate_new_player_priors.py`,
`validate_new_player_priors_era.py` and `check_new_player_priors_loop.py` check the priors (tests in
`test_new_player_priors.py`). The experiments of 2026-11-12, none adopted unless stated:
- `validate_prior_refit.py` arm C: league factors with a fixed scoring level;
- `diagnose_arrival_adaptation.py`: whether arrivals dip in their first season;
- `validate_evidence_k.py`: K set by the prior's evidence (it also replays the loop exactly from a pre-match log);
- `validate_npxg_floor.py`: the npxG learning-rate floor, adopted at 0.035;
- `validate_kalman_smoothing.py`: Kalman smoothing by position;
- `validate_defender_npxg.py`: floors for defenders, adopted for centre-backs at 0.018.
Earlier: `validate_position_alpha.py` (a floor per position, failed) and `diagnose_set_pieces.py` (the set-piece
share).
Tested since and not adopted: the team's strength relative to the season's average team in the priors and the loop,
a factor for players who move between Premier League clubs, an own-team attack term in the prediction, and a
learning rate that grows with the time since a player's last match (every gap, in-season gaps only, a boost at the
start of a season, and only breaks longer than a week): counting matches was never beaten. Their scripts and logs
are in the local validation folder, which isn't published. `group_scoring.py` scores any candidate by position, era
and career stage alongside its all-rows result.

Output: `data/current/state/player_goal_assist_ratings.csv`.

### red_card_player_factors.py

For every player-match in a match with a red card, the factor that turns his npxG and
xAG into their 11 v 11 equivalent, using the team red-card factors in force at each
shot's minute (Understat shots to 2025, FotMob from 2026; FotMob records no assister,
so from 2026 xAG takes the factor averaged over his minutes on the pitch). Writes
`data/current/state/red_card_player_factors.csv`, which `build_player_ratings.py`
applies at load; the match data files are unchanged.

### fill_transfer_team_ratings.py

Manual helper, not a stage. Fills blank team attack ratings for new rows in
`transfers.csv` (new-to-league arrivals) from the preseason or current team ratings;
filled cells are left alone.

### export_player_ratings.py

Assembles the weekly ratings card `data/current/state/player_ratings.csv`
(Player, Pos, Team, Price, NPG, Assists, Defcon) by joining
`player_goal_assist_ratings.csv` with the defcon model's
`defcon_average_probabilities.csv` through `players_current.csv`. `Price` is
taken from `players_current.csv` (current FPL price), not from the ratings
file, whose copy is frozen at `build_player_ratings.py`'s last run. Players who
have left the league (FPL status `u` and no expected minutes) are left out. Goalkeepers keep a blank Defcon (the defcon model covers outfield players only). The
export fails loudly if either input artifact is missing.

## Pipeline position

All four production scripts are part-1 stages of `run_post_gameweek.py`, in this order,
after the team ratings update: `build_new_player_priors.py` → `red_card_player_factors.py`
→ `build_player_ratings.py` → (defcon predictions) → `export_player_ratings.py`. The
export needs both `player_goal_assist_ratings.csv` and the defcon model's
`defcon_average_probabilities.csv`, so it runs after the defcon stage.
`build_player_match_stats.py` and `fill_transfer_team_ratings.py` are not stages.
