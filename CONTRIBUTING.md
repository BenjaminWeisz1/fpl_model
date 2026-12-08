# Contributing and version control

This repository holds the code and documentation of the pipeline. Data never goes into git:
`data/`, `cache/` and every `.csv`, `.xlsx` and `.pkl` file are ignored. The README describes where
each input comes from.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/), with a type, an optional scope and a summary:

```
<type>(<scope>): <summary in the imperative, at most 72 characters>

<body: why the change was made and what it affects, wrapped at 72 characters.
When an experiment backs the change, say in a sentence what it found; the experiment log is not published.>
```

| Type | Use it for |
|---|---|
| `feat` | A new capability: a pipeline stage, a model component, a site page |
| `fix` | A bug fix that changes behaviour or outputs |
| `model` | An adopted model change backed by an out-of-time test |
| `exp` | A research experiment or validation script (no production change) |
| `refactor` | Restructuring with no change to any output (the regression check passes) |
| `test` | Adding or changing tests only |
| `docs` | Documentation only |
| `chore` | Tooling, dependencies, repository housekeeping |

Scopes name the part of the pipeline: `team-ratings`, `player-ratings`, `defcon`, `bonus`,
`assemble`, `fetch`, `optimizer`, `site`, `pipeline`.

Examples:

```
model(player-ratings): update arrivals' position from their new club's slots

Adopted by decision after the out-of-time test, which found a small gain for arrivals.
Revert with GOAL_MODEL_POS_UPDATE=0.
```

```
refactor(defcon): split predict.py into features, training and inference

No output changes: tools/regression_check.py compare reports IDENTICAL.
```

## Comments and docstrings

The code shows *what* happens; comments and docstrings explain *why* the code behaves the way it does.

### Module docstrings

Every module starts with a docstring, at most about 15 lines, summarizing what the module does

```python
"""Player red-card factors for the goal/assist ratings.

Turns each player's npxG and xAG in a match with a red card into its 11 v 11 equivalent, from the
shots taken in each man-advantage state. Reads FotMob shots (from 2026) and Understat shots (to 2025);
writes data/current/state/red_card_player_factors.csv. Part-1 stage, before build_player_ratings.

    python -m fpl_model.player_ratings.red_card_player_factors
"""
```

1. One summary line, ending with a full stop.
2. What it reads and writes, and where it runs (part 1, part 2, on demand, research).
3. Any rule a reader must not break.
4. The terminal command to run it.

Method detail belongs in the function it describes; the evidence belongs in the model READMEs and
the experiment log. A module that passes `__doc__` to `argparse` prints it as its `--help`.

### Function and class docstrings
A summary line, then `Args:`, `Returns:` and `Raises:` where they aren't obvious from the names:

```python
def chrono_order(frame, data_dir):
    """Return a chronological sort key for player-match rows.

    FPL-era MatchIDs follow fetch order, which isn't match order, so rows are ordered on
    (Season, Round) from fixtures.csv, with MatchID breaking ties.

    Args:
        frame: Rows with Season, MatchID, Team, Opponent and Venue.
        data_dir: Folder holding fixtures.csv.

    Returns:
        A unique integer per row; ascending is chronological.
    """
```

Required for functions in the shared modules other code imports (`paths`, `config`, `match_order`,
`atomic_write`, `defcon_scaling`, `recent_defcon`, `player_availability`, `league_rates`) and for any
function imported from another module. Optional for private helpers (`_name`) and short, obvious
functions, where a one-line docstring or none is fine.

### Comments

- `# ` and a sentence: capital letter, full stop. Block comments sit above the code they explain,
  indented with it; inline comments are short, two spaces after the code.
- **Numbers:** say what the number is, its unit, where it came from (fitted, derived, chosen) and when
  to refit it. Prefer computing it in code; if it is typed in, say how to reproduce it.
- **Adopted choices and failed alternatives:** one sentence stating the finding, so nobody repeats the
  experiment: "A separate floor per position was tested and lost out of time."
- **Revert switches:** name the setting and the value that reverts it.
- **Rules:** start with the rule, then the reason: "Never join on MatchID here: FPL-era MatchIDs are
  per-row IDs, not match IDs."
- **Experiment-log references** (`§n`) are optional. The log isn't published, so a reference never
  stands alone: state the finding in words and put the reference last, in parentheses, as `(§235)`.

Avoid:

- Restating the code (`# loop over players`).
- Internal shorthand nobody outside the experiment would know ("arm C", "form F0", "Kpos") unless the
  comment defines it.
- History that no longer affects the code ("until §110 this keyed on MatchID"). Keep it only when
  it prevents a repeat mistake, and then say the mistake, not the history.
- Commented-out code: delete it; git keeps the old version.
- Banner comments (`# ---- x ----`, `# ── x ──`).

Before and after:

```python
# Before
# npxG has its own floor since §233 (0.035; GOAL_MODEL_ALPHA_NPG=0.025 reverts). Without GOAL_MODEL_ALPHA_NPG, an
# experiment that sets GOAL_MODEL_ALPHA moves both floors, as it did before §233.

# After
# npxG learns with its own floor, 0.035, which beat the shared 0.025 out of time (§233).
# GOAL_MODEL_ALPHA_NPG=0.025 reverts; setting only GOAL_MODEL_ALPHA moves both floors.
```

### Sections and tags

- A section is a plain comment, `# Opponent factor`, with a blank line above it. In research scripts
  `# %%` also works: VS Code and PyCharm run each part as a cell. A file that needs many sections
  probably wants splitting into functions.
- `# TODO:` and `# FIXME:` say what to do and when: "TODO: refit at season end."

### Leave these alone

They are instructions to tools, not notes: `# noqa: ...`, `# type: ignore`, `# pragma: no cover`,
`# fmt: off` / `# fmt: on`. The `§` field of each `Setting(...)` in `config.py` is data, not a
comment: `tests/test_config.py` requires it.

### After editing comments

- Run `ruff check .` and `python -m pytest`.
- Commit as `docs(<scope>): ...`.
- Editing any defcon model module (`predict.py`, `features.py`, `model_cache.py`, `recent_defcon.py`,
  `opponent_model.py`, `defender_model.py`), even a comment, retrains the defcon models once at the
  next part 1 (about 20 minutes): the model cache is keyed on those files' text.

## When to commit

- One logical change per commit. A refactor and a behaviour change never share a commit.
- Commit only when the unit tests pass (`python -m pytest`).
- A `refactor` commit also needs `tools/regression_check.py` to report IDENTICAL against the
  commit before it.
- Weekly data refreshes are not commits: they change data, not code.

## When to push

- At the end of every working session, once the last commit's tests pass.
- After a model change is adopted, so the public history follows the experiment log.
- Never push a half-finished refactor. Use a branch (`refactor/<topic>`) and merge it into
  `main` when the regression check passes.

## Branches

`main` always runs the weekly pipeline. Longer work, such as a refactor spanning several sessions
or an experiment that touches production code, happens on a short-lived branch merged back
with `git merge --no-ff`, so the history shows the unit of work.
