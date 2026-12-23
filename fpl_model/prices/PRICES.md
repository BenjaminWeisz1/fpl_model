# Price changes: hourly log and the Solver option (§319)

Goal (user request 2026-12-21): the Solver page gets a checkbox "take tonight's price changes into account" (built,
below). Its chances use an interim rule on FPL's own projected progress until about three weeks of hourly log exist to
fit them on; FPL keeps no history of progress, so we log it ourselves.

Status 2026-12-23: both loggers running (the Windows task since 2026-12-21; the Cloud Run job deployed 2026-12-22
06:28 UTC, every hourly run from 07:05 UTC that day to 07:05 UTC on 2026-12-23 wrote a snapshot, none failed); the Solver option is live on the
public site.

## The log
`python -u -X utf8 -m fpl_model.prices.log_prices [--out DIR]` saves one gzipped CSV per run,
`<out>/<season>/<UTC time>.csv.gz`: every player's price, this gameweek's and the season's changes, ownership,
transfers in and out this gameweek and in total, status and chance of playing, plus the run's time, FPL's total
managers and the current gameweek. About 17 KB a run. Files are never rewritten; `runs.log` beside them has one line per
run (`ok` or `FAILED`). FPL answers "The game is being updated" while prices change: that hour fails, the next works.

Two schedulers, both hourly at minute 5:
- **Windows task "FPL price log"** on the user's PC (registered 2026-12-21; pythonw, so no window; runs a missed hour
  when the PC wakes). Writes to `data/raw/fpl_prices/`. Misses hours while the PC is off.
  Check: `Get-ScheduledTaskInfo -TaskName "FPL price log"`. Remove: `Unregister-ScheduledTask -TaskName "FPL price log"`.
- **Cloud Run job `fpl-price-logger`**, started by Cloud Scheduler `fpl-price-logger-hourly` (europe-west1), writing to
  the bucket `<project>-fpl-prices`. Set up or update with `python -u -X utf8 -m tools.deploy_price_logger` (only when
  `log_prices.py` changes); copy its files here with `--pull` (local files are never replaced). Costs and limits are in
  that script's docstring. Deployed 2026-12-22 (record: `data/cloud/price_logger.json`). Check:
  `gcloud storage cat gs://fpl-solver-fpl-prices/runs.log`. Pause:
  `gcloud scheduler jobs pause fpl-price-logger-hourly --location=europe-west1`. Once it runs reliably the Windows
  task can go.

While both run, most hours have two snapshots a few seconds apart in `data/raw/fpl_prices/<season>/` after a pull:
keep one per hour (the one nearer minute 5) when fitting.

## Decisions so far (user, 2026-12-21)
- 0.1M of selling value or bank is worth 0.03 points per gameweek left in the season, **not discounted** by the
  Solver's week decay (that decay is for uncertainty in which players to take out; the 0.03 figure already allows for
  uncertainty).
- The prediction is for tonight's change only.
- Until the logged history is long enough to fit (about three weeks), an interim rule from FPL's own predicted
  progress for tonight: at or beyond +/-100% a certain rise or fall, 95-99.9% a 75% chance, below that none; locked
  or calibrating players none (`tonight.py`).
- Selling price rule: `SP = PP + floor((CP − PP) / 0.2) × 0.1` above the purchase price, `SP = CP` at or below it. So a
  rise adds 0.1M only when it makes the gain an even number of tenths, and a fall when in profit costs 0.1M only from an
  even gain.

## FPL's own progress figures (found 2026-12-21)
bootstrap-static carries, per player, what fantasy.premierleague.com/en/price-changes shows: `price_change_percent`
(progress now), `price_change_hourly_rate`, `price_change_projections` (projected progress and a likelihood from -5 to
5 at offsets 0-2, the next three deadlines in `game_config.settings.price_change_deadlines`, midnight UTC),
`price_change_locked_until` (no change before then; set after a recent change) and `price_change_calibrating`.
`game_config.status.price_change_last_updated` says when FPL last refreshed them (about every 15 minutes). The page's
history of actual changes is `/api/stats/price-changes/` (element, event, changed_at, cost_before, cost_after; the
whole season). The log records all of these from 2026-12-21 18:11 UTC (the first three files lack them).
Seen on 2026-12-21: Bahoya at -100.0% with hourly rate 0 and 0.0% ownership had not fallen at the midnight change;
the interim rule counts him a certain faller. The log will show whether +/-100% is really the trigger.

## The Solver option (step 3, built 2026-12-21)
`run_optimizer.py --prices`, or the Solver page's checkbox "I'll make this week's transfers before tonight's price
change": `tonight.move_credits` gives each possible first-week buy value x (P(rise) - P(fall)) and each sale of an
owned player value x (selling price now - expected selling price after tonight); `price_terms.patch` adds them to week
1's objective; `price.json` holds them and `replay_plans.py` scores them; `plan.json` has `price` (the plan's credit,
the value of 0.1M, tonight's deadline) and the page shows it as a stat. Chances come from the live bootstrap the solve
fetches, so they are as fresh as FPL's (15 minutes). Live on the cloud Solver since the 2026-12-22 deploy.
Note on buys: buying before a rise leaves the bank 0.1M up, but the player's selling price is then 0.1M below that of a
player bought after the rise until their gain reaches an even number of tenths; the credit counts the bank, i.e.
spending power while they are held.

## Next (AGENDA "Price changes")
After about three weeks of log (mid-January 2027): check the interim rule against what happened (is +/-100% the
trigger? Bahoya), then fit tonight's chances from progress and hourly rate. Tied-up money after the horizon is
deferred (user).
