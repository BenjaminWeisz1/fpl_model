"""
Every setting the package reads from the environment, declared once.

Each setting has a name (the environment variable), a type, a default, a one-line meaning and the CHANGELOG section
that introduced it. Revert switches (settings that restore an older model) also name the pending check that decides
whether they can go. Modules read a setting with `config.get(NAME)` at import time, exactly when they used to call
`os.environ.get`, so a research script that sets the variable before importing (or in a subprocess's environment)
still controls it. `tests/test_config.py` checks that no other module in the package reads `os.environ` directly.

    python -m fpl_model.config        # print every setting with its current value

Production uses the defaults: the weekly orchestrators never set any of these.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_BOOL = {"1": True, "0": False}


@dataclass(frozen=True)
class Setting:
    name: str
    kind: str                       # "bool", "int", "float", "str", "path" or "choice"
    default: Any                    # a value, or a function of no arguments for a default that depends on others
    meaning: str
    changelog: str
    pending: str = ""               # revert switches: the check that decides whether the switch can go
    choices: tuple = field(default=())

    def parse(self, raw: str) -> Any:
        if self.kind == "bool":
            if raw not in _BOOL:
                raise ValueError(f"{self.name} must be 0 or 1, not {raw!r}")
            return _BOOL[raw]
        if self.kind == "int":
            return int(raw)
        if self.kind == "float":
            return float(raw)
        if self.kind == "path":
            return Path(raw)
        if self.kind == "choice" and raw not in self.choices:
            raise ValueError(f"{self.name} must be one of {', '.join(self.choices)}, not {raw!r}")
        return raw


def _alpha_npg_default():
    return get("GOAL_MODEL_ALPHA") if is_set("GOAL_MODEL_ALPHA") else 0.035


def _alpha_npg_cb_default():
    # An experiment that moves the general or npxG floor without naming this one moves centre-backs too (pre-§235).
    return get("GOAL_MODEL_ALPHA_NPG") if is_set("GOAL_MODEL_ALPHA_NPG") or is_set("GOAL_MODEL_ALPHA") else 0.018


def _prior_k_youth_default():
    return get("GOAL_MODEL_PRIOR_K")


_SETTINGS = [
    # goal/assist ratings (fpl_model/player_ratings/build_player_ratings.py)
    Setting("GOAL_MODEL_ALPHA", "float", 0.025,
            "learning-rate floor of the goal/assist loop (xAG, and npxG unless set)", "§196"),
    Setting("GOAL_MODEL_ALPHA_NPG", "float", _alpha_npg_default, "npxG learning-rate floor; 0.035 beat the shared 0.025 out of time", "§233",
            pending="adopted by user decision; 0.025 reverts"),
    Setting("GOAL_MODEL_ALPHA_NPG_CB", "float", _alpha_npg_cb_default,
            "npxG learning-rate floor for centre-back matches", "§235",
            pending="adopted by user decision; 0.035 reverts"),
    Setting("GOAL_MODEL_PRIOR_K", "float", 16.0, "matches the starting rating counts as; 16 beat 5 out of time", "§112"),
    Setting("GOAL_MODEL_PRIOR_K_YOUTH", "float", _prior_k_youth_default,
            "matches a youth row's starting rating counts as", "§126"),
    Setting("GOAL_MODEL_RETURN_H", "float", 5000.0, "returners' blend discount, minutes per season away", "§114"),
    Setting("GOAL_MODEL_OPP_BETA_NPG", "float", 0.7, "dampening exponent on the opponent factor, npxG; beat the plain multiplier (1) out of time", "§123"),
    Setting("GOAL_MODEL_OPP_BETA_AST", "float", 0.8, "dampening exponent on the opponent factor, xAG; beat the plain multiplier (1) out of time", "§123"),
    Setting("GOAL_MODEL_XAG_CALIBRATION", "choice", "fw_cb", "expected assists calibrated to assists by match slot; fw_cb corrects Opta xA's bias for forwards and centre-backs",
            "§243-§244, §275", pending="season-end check, data/validation/xag_calibration_seasonend_2027/protocol.json",
            choices=("off", "fw_cb")),
    Setting("GOAL_MODEL_SMOOTHING", "choice", "npxg",
            "how a rating learns from each match: filter = a cameo-aware local-level filter, one drift rate per target "
            "(centre-backs' npxG at their floor's steady gain); npxg = the filter for npxG, the rule for xAG; "
            "rule = max(1 / (n + K), floor) x minutes / 90",
            "§234, §308, §309", pending="npxg adopted by user decision (2026-12-18); season-end harm check, "
            "data/validation/smoothing_filter_seasonend_2027/protocol.json; rule reverts",
            choices=("rule", "npxg", "filter")),
    Setting("GOAL_MODEL_POS_UPDATE", "bool", True, "entrant position update in the loop", "§247, §249",
            pending="season-end re-score (AGENDA 'Arrivals and roles'); 0 reverts"),
    Setting("GOAL_MODEL_POS_UPDATE_C_NPG", "float", 0.4, "entrant position update strength, npxG", "§249"),
    Setting("GOAL_MODEL_POS_UPDATE_C_AST", "float", 0.35, "entrant position update strength, xAG", "§249"),
    Setting("GOAL_MODEL_TEAM_LINK", "bool", True,
            "goal/assist ratings tied to the team forecasts, role-aware, with FotMob passing stats for xAG", "§327, §328",
            pending="adopted by user decision (2026-12-24); weekly comparison with player_goal_assist_ratings_loop.csv; 0 reverts"),
    Setting("GOAL_MODEL_FINISHING", "choice", "cb",
            "career finishing (goals per npxG): cb = shrunk with 55 pseudo-goals, centre-backs towards their own average "
            "and everyone else towards 1; one = 30 pseudo-goals towards 1 for everyone", "§346-§347",
            pending="adopted by user decision (2026-12-30); season-end check (AGENDA); one reverts", choices=("cb", "one")),
    Setting("GOAL_MODEL_PREMATCH_LOG", "str", "",
            "research: write every row's pre-match rating here (ratings then go to <path>.ratings.csv)", "§72, §74"),
    Setting("GOAL_MODEL_NEW_PRIORS_FILE", "path", None, "research: new-player priors file (default the production one)",
            "§103"),
    # points, bonus and cards
    Setting("PENALTY_RATE", "choice", "regime",
            "team penalty attempts per forecast non-penalty goal: regime = seasons since PGMOL's 2024/25 handball and "
            "VAR guidance, pooled toward 2021/22-2023/24 (league_rates.penalty_rates); pooled = attempts per "
            "player-row NPG over every season",
            "§311-§313", pending="regime adopted by user decision against the §311 rule (2026-12-20); season-end check, "
            "data/validation/penalty_level_seasonend_2027/protocol.json; pooled reverts",
            choices=("regime", "pooled")),
    Setting("BONUS_SAVE_FIXTURE", "bool", True, "keeper saves in the bonus simulation follow the fixture", "§165",
            pending="adopted by user decision against the rule; keeper-save refit at season end"),
    Setting("CARD_ROLE_MIX", "choice", "forecast", "how a fixture's minutes split into starts and cameos for cards",
            "§193, §195", choices=("forecast", "trailing")),
    Setting("DEFCON_POINTS_CALIBRATION", "bool", True, "defender Defcon_Mu90 x 1.083 for defcon points", "§153, §159",
            pending="refit when a season ends"),
    Setting("DEFCON_OVER_MINUTES", "bool", True,
            "defcon chance averaged over the minutes a player may get; 0 = the chance at expected minutes", "§337",
            pending="GW18-22 check: research.defcon.evaluate_minutes_mix --first 18"),
    Setting("DEFCON_OWN_RECORD", "bool", True,
            "half of a defender's or midfielder's defcon mean from his own record; 0 = the model alone", "§338",
            pending="GW18-22 check with DEFCON_OVER_MINUTES"),
    # defcon model (fpl_model/defcon)
    Setting("DEFCON_TUNE", "bool", False, "re-run the ~5 h hyper-parameter search instead of the locked configs",
            "§19, §27"),
    Setting("DEFCON_MODEL_CACHE", "bool", True, "reuse cached defcon models (keyed on training data and source)",
            "§27"),
    Setting("DEFCON_RF_N_JOBS", "int", -1, "random-forest fit parallelism (-1 = all cores; results do not change)",
            "§27"),
    # the forecast window (fpl_model/team_ratings/get_next_round.py)
    Setting("FPL_MODEL_NOW", "str", "",
            "pin the clock (ISO UTC, e.g. 2026-12-08T11:47:43Z) for which gameweek deadlines have passed; "
            "empty = now. tools/regression_check.py sets it to the freeze time", "§290"),
    # fetchers
    Setting("FOTMOB_ALLOW_MISSING", "bool", False, "continue part 1 when a FotMob match page is missing", "§197"),
    Setting("UNDERSTAT_THROTTLE", "float", 6.0, "seconds between Understat requests", "§37"),
    Setting("CLUBELO_SOURCE", "choice", "mirror", "ClubElo ratings from the GitHub mirror or the (gone) API", "§250",
            choices=("mirror", "api")),
    # the Solver on Google Cloud Run (fpl_model/optimizer/cloud_service.py; set in its Dockerfile and deploy script)
    Setting("PORT", "int", 8080, "port the cloud solver service listens on (Cloud Run sets it)", "§283"),
    Setting("SOLVER_SERVICE_ROLE", "choice", "both",
            "which routes a cloud solver service answers: solve (the long solves), api (state and team) or both", "§283",
            choices=("both", "solve", "api")),
    Setting("SOLVER_RUN_LIMIT_S", "int", 0, "cap on a whole run's wall-clock limit in seconds (0 = none; the cloud copy "
            "keeps a run inside Cloud Run's 60-minute request)", "§283"),
    Setting("OPTIMIZER_COVER", "choice", "deep",
            "which solve modes credit bench and vice-captain cover from each player's chance of 0 minutes (cover.py): "
            "Fast passes until the XI settles, then once in the chosen mode; off = fixed bench weights everywhere, "
            "deep = Deep solves only (adopted 2026-12-16 on 28 squads), all = Fast too (untested)",
            "§294, §297", pending="a repeat on new squads (the one planned for GW17 was not run) confirms Deep or reverts to off",
            choices=("off", "deep", "all")),
    Setting("SOLVER_THREADS", "int", 0, "HiGHS threads (0 = HiGHS's own choice; Cloud Run can report the host's cores)",
            "§283"),
]
SETTINGS: dict[str, Setting] = {s.name: s for s in _SETTINGS}


def is_set(name: str) -> bool:
    """True when the environment gives the setting a non-blank value."""
    if name not in SETTINGS:
        raise KeyError(f"{name} is not declared in fpl_model/config.py")
    return os.environ.get(name, "") != ""


def get(name: str) -> Any:
    """The setting's value: the environment's if set (and not blank), else the declared default."""
    if is_set(name):
        return SETTINGS[name].parse(os.environ[name])
    s = SETTINGS[name]
    return s.default() if callable(s.default) else s.default


def main() -> None:
    for s in _SETTINGS:
        tag = "set" if is_set(s.name) else "default"
        print(f"{s.name:32} {get(s.name)!r:12} ({tag})  {s.meaning} [{s.changelog}]"
              + (f"; pending: {s.pending}" if s.pending else ""))


if __name__ == "__main__":
    main()
