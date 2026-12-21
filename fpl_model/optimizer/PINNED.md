# Pinned open-fpl-solver

Source: https://github.com/solioanalytics/open-fpl-solver (Apache 2.0, free for personal use)
Commit: ec65f5e2b2be34441cb4b2a9efafea1ec0fe3b79 (2026-09-15)
highspy 1.15.1 and fuzzywuzzy 0.18.0, as in upstream's `uv.lock` at that commit.

`open_fpl_solver/` holds the files we use, unchanged, except `dev/solver.py`, which differs by `gw14_ft.patch`
(below), `ft_tight_m.patch`, `fh_budget.patch`, `plan_callback.patch`, `cover_terms.patch` and `price_terms.patch`
(sections at the end):

- `fts` and `fts_state` extend one week past the horizon with the same clamping rule, and the gain into that week is
  credited at that week's decay weight, so a transfer saved in the last GW has value (`optimizer_brief.md`).
- Each solution also returns the HiGHS status, the MIP gap and the end-of-horizon FT count. Upstream discards them, so a
  timeout would otherwise look like an optimum.
- An infeasible solve ends the plan loop and returns the plans found so far, instead of reading a non-solution.

Upstream's `score` carries a constant: its FT state values start at 1.5 for 0 FTs and there is no previous week at the
first GW, so the first week always adds 1.5 x (opening FTs + 1), which is +3.0 with 1 FT. `replay_plans.py` removes it
before comparing.

## Second local patch: `ft_tight_m.patch` (§227, 2026-11-11)

Applied on top of `gw14_ft.patch`. Adds the option `ft_tight_big_m` (default off: with it off the model is exactly
upstream's plus `gw14_ft.patch`). With it on, each of the ten FT-clamp big-M rows uses the smallest M the variable
bounds allow (fts in [0, 5], transfer_count in [0, 15], so the unclamped count is in [-14, 6]) instead of 20. The
integer solutions are the same; only the LP relaxation is tighter. Benchmark variant `ftm`; adoption into a mode
requires `replay_plans.py` agreement and the gap-0 optimum on all six benchmark instances.

## Third local patch: `fh_budget.patch` (2026-11-21)

Applied on top of the two above; always on. Upstream's Free Hit budget row priced every price-modified player (held
from the start with selling price != current price) at his selling price, in the Free Hit squad too, even after he had
been sold. FPL charges a sold player his current price. The row now prices such a player at his selling price only
while he is still held from the start (no `tr_out_first` before the week), on both sides; otherwise at the current
price. This matches `replay_plans.free_hit_squad`. Found when a site solve (standard, 8 GWs, FH GW14) put
Dewsbury-Hall, sold in an earlier week (sell 6.6, now 6.7), back into the Free Hit squad: replay cost 101.5 against a
budget of 101.4. After the patch the same request replays cleanly on all three plans.

## Fourth local patch: `plan_callback.patch` (§268, 2026-11-29)

Applied on top of the three above. After each plan is appended to the results, the option `on_solution` (a callable,
if set) is called with a copy of the plans found so far. `run_optimizer.py --partial` uses it to write each plan as
soon as it is solved, so the website's Solver page can show it while the next plan solves. With the option unset the
solver is unchanged.

## Fifth local patch: `cover_terms.patch` (§294, 2026-12-15)

Applied on top of the four above. Four options, all unset by default (then the objective is exactly the one before):
`bench_weights_by_week` ({gw: {slot: weight}}, replacing `bench_weights` in that week), `vcap_weight_by_week`
({gw: weight}), `lineup_bonus` and `captain_bonus` ({gw: {player: points}}, added for a player in the lineup or as
captain). `run_optimizer.py` fills them from `cover.py` in the modes OPTIMIZER_COVER names (Deep by default since §297) and saves them in `cover.json`, which
`replay_plans.py` scores with, so the exact replay check still holds.

## Sixth local patch: `price_terms.patch` (§319, 2026-12-21)

Applied on top of the five above. Two options, both unset by default (then the objective is exactly the one before):
`transfer_in_bonus` and `transfer_out_bonus` ({player: points}), added to the first gameweek's total for a player
bought or sold that week. `run_optimizer.py --prices` (or `"prices": true` in the constraints, the Solver page's
checkbox) fills them from `fpl_model/prices/tonight.py`: the money a move made before tonight's price change gains or
loses, in points. They are saved in `price.json`, which `replay_plans.py` scores with, so the exact replay check holds.
