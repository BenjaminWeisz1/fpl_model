# FPL Model

A Fantasy Premier League points-prediction pipeline. Every week it rates each Premier League team's attack and
defence, rates every player's non-penalty goals, assists and defensive contributions, forecasts minutes, penalties,
clean sheets and bonus points, and assembles them into expected FPL points per player for each of the next ten
gameweeks. A transfer optimizer and a small website sit on top; the forecasts are published weekly at
<https://benjamins-fpl-model.pages.dev/>. The aim is a forecast that is honest about what
it knows: every model change is pre-registered and tested out of time against the model it would replace, and most
candidates failed and were not adopted.

![Predicted points](images/predicted_points/predicted_points_all.png)

![Team ratings](images/team_ratings/team_ratings_overall.png)

![Next gameweek goal involvement](images/next_gameweek/next_gw_goal_involvement.png)

## How it fits together

```mermaid
flowchart LR
    subgraph sources[Data sources]
        FPL["FPL API"]
        FBR["fbref archive 2017-24"]
        FM["FotMob<br/>positions, shots, red cards (from 2026-27 GW9),<br/>crosses, corners, key passes (from 2024-25),<br/>other-league player stats"]
        US["Understat (frozen cache, to 2026-27 GW8)<br/>positions, shots,<br/>big-league player seasons"]
        SS["Sofascore"]
        TM["Transfermarkt<br/>squad values"]
        FW["fbref<br/>annual wages"]
        FR["FPL Review<br/>expected minutes, penalty share"]
    end
    FPL --> PMS[("player_match_stats<br/>match_results")]
    FBR --> PMS
    FM --> PMS
    US --> PMS
    PMS --> TR["Team ratings<br/>attack / defence per fixture"]
    TM --> TR
    FW --> TR
    TR --> PR["Player ratings<br/>npxG/90, xAG/90"]
    PMS --> PR
    FM --> PR
    US --> PR
    PMS --> DC["Defcon model<br/>P(defensive contribution)"]
    FR --> MIN["Minutes, penalties,<br/>clean sheets"]
    TR --> MIN
    MIN --> DC
    PR --> BON["Bonus simulation<br/>Monte Carlo BPS"]
    DC --> BON
    MIN --> BON
    SS --> BON
    PR --> PTS["Predicted points<br/>next ten gameweeks"]
    DC --> PTS
    MIN --> PTS
    BON --> PTS
    PTS --> OPT["Transfer optimizer"]
    PTS --> SITE["Local website"]
    OPT --> SITE
```

| Model | What it predicts | Documentation |
|---|---|---|
| Team ratings | Non-penalty goals for and against each team in each fixture (exponential smoothing with a preseason prior from squad values and wages) | [fpl_model/team_ratings/README.md](fpl_model/team_ratings/README.md) |
| Goal/assist ratings | Non-penalty xG and xA per 90 for every player, tied to his team's forecast and the roles he plays, with priors for players arriving from other leagues | [fpl_model/player_ratings/README.md](fpl_model/player_ratings/README.md) |
| Defcon | The probability that a player's defensive actions clear FPL's threshold in a fixture (three calibrated classifiers) | [fpl_model/defcon/README.md](fpl_model/defcon/README.md) |
| Predicted points | Minutes, goals, assists, clean sheets, saves, cards, defcon and simulated bonus combined into FPL points | [fpl_model/assemble/README.md](fpl_model/assemble/README.md) |

## How the models are validated

A change to a production model has to earn its place. Before a test runs, the expected direction and size of the
effect are written down. The candidate is then scored out of time (trained only on matches before the ones it
predicts) against the incumbent, on the target that matters (for example the squared error of match npxG, or log loss
on FPL's real defensive-contribution hits), with bootstrap intervals clustered by player. A candidate that misses its
pre-registered bar is reported as a failure and not shipped. Goal/assist candidates are also scored separately by
position, era and career stage, so a gain in one group can't hide a loss in another; a difference between groups is
only a lead for a new pre-registered test, never a reason to adopt. The experiments, including the many that failed,
live in [`research/`](research/README.md).

Refactoring is checked differently: `tools/regression_check.py` runs every offline stage of the pipeline in a sandbox
against frozen inputs and proves the outputs are unchanged, file by file.

## Quickstart

Python 3.11+ (developed on 3.13, Windows).

```
pip install -e .[dev]
python -m pytest          # tests that need the local data skip without it
ruff check .
```

The weekly run has three parts. They need the local `data/` folder (see below).

```
python run_post_gameweek.py   # part 1, whenever matches have been played: fetches, team and player ratings, defcon (~15-35 min)
python run_pre_deadline.py    # part 2, after part 1: minutes, penalties, bonus, predicted points (~2 min)
python run_site_export.py     # part 3: export the website data and serve it at http://127.0.0.1:8766/
```

The forecasts start at the first gameweek whose deadline hasn't passed, so the three parts can run at any point in the
week, also while a gameweek's last matches are still to be played: the matches already finished are taken in, the
ones still to come stay in the predicted table, and the site drops each gameweek from its pages once its deadline
passes.

Publishing, after part 3, in this order:

```
python -u -X utf8 -m tools.deploy_solver            # the Solver on Google Cloud Run, with this week's projections
python -m fpl_model.site_export.build_public_site   # a static copy of the site in data/site_public/
npx wrangler pages deploy data/site_public --project-name benjamins-fpl-model --branch main   # upload it
```

The Solver runs as two Cloud Run services: one for the long solves (each solve is one streamed request, at most two
containers at once) and one for the quick calls. The static copy's Solver page calls them, or it leaves the Solver out
if it isn't deployed. Nothing is public until the upload: that puts the copy on Cloudflare Pages as the public site,
<https://benjamins-fpl-model.pages.dev/>. `python run_site.py` reopens the local site without re-exporting.
On the local site only, start chances, player ratings and team ratings can be edited; the points, Planner and Solver
follow. The model's own files never change, and the edits are set aside at each deadline and can be restored.
The Solver's Deep mode values the bench and vice-captain by each player's chance of not playing (adopted after it
gave better plans for 27 of 28 sampled squads); Fast keeps fixed bench weights.

The exploratory charts (set pieces, keeper shot-stopping, finishing, home/away bias of teams and leading attackers) are not part of the weekly run; draw them on
demand with `python run_eda.py` after part 2.

Any single stage runs on its own as a module, e.g. `python -m fpl_model.player_ratings.build_player_ratings`. Settings
that experiments switch through environment variables are declared in one place, `fpl_model/config.py`
(`python -m fpl_model.config` lists them). Both orchestrators stop at the first failing stage, and each part ends by
saving a timestamped snapshot of its outputs with a SHA-256 manifest, so a forecast made before a deadline can be
scored later against what happened.

## Repository layout

```
fpl_model/                 the package: every pipeline stage, as python -m fpl_model.<area>.<module>
  fetch/                   one fetcher per source (FPL API, FotMob, Understat, Sofascore, Transfermarkt, ...)
  team_ratings/            team attack/defence ratings, preseason priors, fixture goal predictions
  player_ratings/          goal/assist rating loop, new-player priors, the player ratings card
  defcon/                  defensive-contribution classifiers
  minutes_penalties_cs/    minutes probabilities and penalty predictions
  bonus/                   residual BPS baseline and the Monte Carlo bonus simulation
  assemble/                simulation features and predicted points
  optimizer/               transfer optimizer around a vendored open-fpl-solver
  site_export/             JSON export for the website
  edits/                   recalculates points when start chances or ratings are edited on the local site
  solio/                   weekly Solio benchmark import (compared against, never a target)
  eda/                     exploratory charts run on demand by run_eda.py (set pieces, keeper shot-stopping, finishing, home/away bias), feeding no model
  config.py, paths.py      settings and data folders, each declared once
research/                  experiments behind every model decision (never imported by the package)
tools/                     regression check and applied one-off data migrations
tests/                     architecture, configuration and snapshot tests (more sit beside their modules)
site/                      the local website (static HTML/JS plus a small server)
images/                    the published charts: weekly ratings, points and fixture tickers, plus the on-demand EDA charts
run_post_gameweek.py, run_pre_deadline.py, run_site_export.py   the three weekly parts
run_site.py, run_eda.py, save_gameweek_outputs.py               reopen the site, draw the EDA charts, save a snapshot by hand
```

## Data

No data is in this repository. The pipeline reads a local `data/` folder: frozen historical downloads in
`data/raw/`, live inputs and outputs in `data/current/`, and immutable snapshots in `data/snapshots/`. Current files
are grouped by purpose:

```
data/current/
  forecasts/  generated fixture, simulation and points outputs
  lookups/    model lookups, crosswalks and name overrides
  manual/     fixtures, minutes and penalty-share inputs
  sourced/    fetched and reconciled source data
  state/      ratings and priors carried between pipeline runs
```

In code, use `fpl_model.paths.current_file(filename)` to resolve a current-data file; new filenames must be added to
the appropriate group in `fpl_model/paths.py`. Retired files are kept in
`data/archive/current_unused_20261118/`; some ancillary identity registries stored there are still used by the pipeline.
Some sources can only be collected by hand or in a browser, some have terms that rule out redistribution, and the
fbref archive (Opta data for 2017-2024, no longer available there) could not be rebuilt. The charts in `images/`
are published.

Sources: the official FPL API (squads, fixtures, results, live stats); fbref (player match stats 2017-2024, saved once
before Opta data left the site, and each club's annual wage bill for preseason priors); FotMob (per-match positions, shots and red cards from gameweek 9 of 2026-27, with its slots mapped to Understat's
labels; crosses, corners, key passes and passes into the final third from 2024/25, for the assist ratings; league season stats for new-player priors from leagues Understat does not cover; match pages for four other European leagues, 2020/21 to 2025/26, for research only); Understat, a frozen cache
since it stopped answering in gameweek 9 of 2026-27 (per-match positions and shots up to then, which still feed
positions, penalties and red-card adjustments, and La Liga, Bundesliga, Serie A, Ligue 1 and RFPL player seasons for
new-player priors); Sofascore (player match statistics for the
bonus model; match commentary and shot maps for set-piece takers; keepers' and finishers' player pages for
shot-stopping and finishing); Solio Analytics' projections (a weekly benchmark, captured by hand, never a model input); Transfermarkt (squad market values for preseason priors);
football-data.co.uk and ClubElo (research only); FPL Review (expected minutes, penalty shares and each player's chance of starting, coming off the bench or not playing, captured weekly from its planner in a browser);
vaastav's Fantasy-Premier-League archive (FPL history 2017-2024).

## Credits

- [open-fpl-solver](https://github.com/solioanalytics/open-fpl-solver) by Solio Analytics, vendored in
  `fpl_model/optimizer/open_fpl_solver/` under the Apache License 2.0 (its `LICENSE` is kept there; local patches are
  listed in `fpl_model/optimizer/PINNED.md`).
- [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) for historical FPL data.
- Understat, FotMob, Sofascore, Transfermarkt and fbref, whose data the models are built on; used for personal,
  non-commercial analysis, with requests throttled and raw responses cached.

For commit, branch and push guidance, see [CONTRIBUTING.md](CONTRIBUTING.md).
