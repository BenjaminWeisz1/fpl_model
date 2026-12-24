"""Goal and assist ratings tied to the team forecasts: the live ratings since GW17 of 2026 (§327, §328).

build_player_ratings.py's loop learns each player's own rate and never looks at how good his team is forecast to be, so
strong teams' players were under-forecast and weak teams' over-forecast. This module combines, per target (npxG, xAG):

  * his decayed averages at four memories, as a share of his team's forecast and relative to the opponent and venue;
  * the same averages of the usual output of the roles he played, so a change of role counts from the first match;
  * the loop's own rating, and more of it (with his role's average) the fewer matches he has;
  * for xAG only, his crosses, corners, key passes and passes into the final third (from 2024; FotMob).

A player's first EASE_IN matches move him in equal steps from the loop's rating to this one: before that it forecast no
better than the loop, and debutants worse (§328). The averages are shrunk to the average of the roles he has played. The weights are a frozen ridge fit on the Bundesliga
and Ligue 1, 2021/22-2025/26 (team_linked_weights.json, written by research/team_alignment/export_weights.py); don't
refit without a new pre-registration. The result is one rating per player for an average opponent at a neutral venue, a
starter, like the loop's, so nothing downstream changes. Keepers keep the loop's rating.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fpl_model.player_ratings.rating_core import venue_coefficient
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE

WEIGHTS_FILE = Path(__file__).with_name("team_linked_weights.json")
KEY = ["Season", "Team", "Opponent", "Venue"]
GROUPS = ["CB", "FB", "CM", "AW", "FW"]
TARGETS = ("n", "x")                                  # npxG, xAG
DECAYS = np.array([.90, .96, .985, .997])             # memory of the averages, per appearance
SHRINK = np.array([5., 10., 15., 20.])                # matches of the role's average each is shrunk by
ROLE_DECAY, FAST_ROLE_DECAY = .93, .70                # memory of the roles played: for shrinking, and for the current role
EXTRAS = {"cross": "Crosses", "corner": "Corners", "kp": "Key_Passes", "f3": "Final_Third_Passes"}
EXTRA_MEMORIES = (0, 2, 3)                            # the role's average and memories .96 and .985
LEVEL_WINDOW = 380                                    # team-matches in the trailing league levels
FEW_MATCHES = 10                                      # the loop's extra weight is FEW_MATCHES / (FEW_MATCHES + matches)
EASE_IN = 20                                          # matches until a rating is fully team-linked
FPL_POSITION_GROUP = {"D": "FB", "M": "CM", "F": "FW"}     # a player with no match and no transfers.csv position


def column_names(target):
    """Names of the weights, in the order `combine` uses."""
    names = [f"team_share_{j}" for j in range(5)] + [f"own_rate_{j}" for j in range(5)] + ["loop"]
    if target == "x":
        names += [f"{e}_{j}" for e in EXTRAS for j in EXTRA_MEMORIES]
    return names + [f"role_{j}" for j in range(5)] + ["loop_few_matches", "role_average_few_matches"]


def load_weights(path=WEIGHTS_FILE):
    """Return {target: weights}, checking the file names the columns this code builds."""
    d = json.loads(path.read_text(encoding="utf-8"))["weights"]
    for c in TARGETS:
        if list(d[c]) != column_names(c):
            raise ValueError(f"{path.name} does not match the columns of target {c}")
    return {c: np.array(list(d[c].values())) for c in TARGETS}


def build_match_rows(log, player_stats, positions, team_history, extra_stats, match_group):
    """Return the outfield player-matches in order, with the loop's and the team model's pre-match forecasts.

    Args:
        log: The loop's pre-match rows (smooth_ratings with record=True).
        player_stats: player_match_stats.csv, for the keeper flag.
        positions: player_match_positions.csv.
        team_history: team_ratings_history.csv.
        extra_stats: fotmob_player_stats.csv.
        match_group: Match slot -> position group (build_player_ratings._MATCH_GROUP).
    """
    k = [*KEY, "Player"]
    log = log.assign(dup=log.groupby(k).cumcount(), order=np.arange(len(log)))
    s = player_stats.assign(dup=player_stats.groupby(k).cumcount())
    d = log.merge(s[[*k, "dup", "Position"]], on=[*k, "dup"], how="left", validate="one_to_one")
    d = d.merge(positions.drop_duplicates(k)[[*k, "Position_Resolved"]], on=k, how="left", validate="many_to_one")
    sides = []
    for venue, other in (("Home", "Away"), ("Away", "Home")):
        sides.append(team_history.rename(columns={venue: "Team", other: "Opponent", f"{venue}_Prediction": "T"}).assign(
            Venue=venue)[[*KEY, "T"]])
    d = d.merge(pd.concat(sides), on=KEY, how="left", validate="many_to_one")
    d = d.merge(extra_stats[[*k, *EXTRAS.values()]], on=k, how="left", validate="many_to_one")
    keeper = d.Position.astype(str).eq("GK") | (d.groupby("Player").Assist_Rating_Pre.transform("median") < 0.012)
    g = d.Position_Resolved.map(match_group)
    g = g.fillna(g.groupby(d.Player).ffill())
    usual = g.groupby(d.Player).agg(lambda v: v.value_counts().index[0] if v.notna().any() else None)
    d["group"] = g.fillna(d.Player.map(usual))
    home = np.where(d.Venue.eq("Home"), d.Team, d.Opponent)
    d["match"] = d.groupby(["Season", d[["Team", "Opponent"]].min(axis=1), d[["Team", "Opponent"]].max(axis=1), home]).ngroup()
    missing = d["T"].isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} player-matches have no team forecast, e.g. {d[missing][k].iloc[0].to_dict()}")
    d = d[~keeper & d.group.notna()].copy()
    for c, col, pred in (("n", "npxg90", "pred_goals_90"), ("x", "xag90", "pred_ast_90")):
        d["y_" + c], d["p_" + c] = d[col] * d.weight, d[pred] * d.weight
    d["team_match"] = d.groupby(["match", "Team"], sort=False).ngroup()
    return d.reset_index(drop=True)


def league_levels(d):
    """Return trailing league levels per team-match, and the levels after the last one.

    k turns the team model's forecast into npxG (or xAG); lev is actual over the loop's summed forecasts. Both use the
    380 team-matches before the match.
    """
    t = d.groupby("team_match").agg(T=("T", "first"), order=("order", "min"), **{f"{a}_{c}": (f"{a}_{c}", "sum") for a in "yp" for c in TARGETS})
    t = t.sort_values("order", kind="stable")
    now = {}
    for c in TARGETS:
        for name, below in (("k_", "T"), ("lev_", "p_" + c)):
            past = [t[v].rolling(LEVEL_WINDOW, min_periods=60).sum() for v in ("y_" + c, below)]
            ratio = past[0] / past[1]
            t[name + c] = ratio.shift(2).bfill()          # shift(2): neither side of the match itself
            now[name + c] = float(ratio.iloc[-1])
    return t.sort_index(), now


def past_level(match, v, w, rows=8000):
    """League mean of a stat per 90 over about the previous `rows` player-matches, never the match itself."""
    ok = ~np.isnan(v)
    if not ok.any():
        return np.ones(len(v))
    cv, cw = np.r_[0, np.cumsum(np.where(ok, v, 0))], np.r_[0, np.cumsum(np.where(ok, w, 0))]
    first = np.r_[True, match[1:] != match[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(v)), 0))
    lo = np.maximum(start - rows, 0)
    num, den = cv[start] - cv[lo], cw[start] - cw[lo]
    head = np.flatnonzero(ok)[:rows]
    return np.where(den > 300, num / np.maximum(den, 1e-9), np.nansum(v[head]) / w[head].sum())


class Averages:
    """Each player's decayed averages, updated match by match.

    `streams` is team share (npxG, xAG), own rate (npxG, xAG), then the extra stats; values are divided by exposures.
    """

    def __init__(self, n_streams):
        self.n = n_streams
        self.group_num, self.group_den = np.full((5, n_streams), 3.), np.full((5, n_streams), 30.)
        self.role_num, self.role_den = np.full((5, 2), 3.), np.full((5, 2), 30.)
        self.players, self.pending = {}, []

    def start(self, g):
        """State of a player with no match yet, in role g."""
        mix = np.zeros(5)
        mix[g] = 1e-3
        z = lambda n: np.zeros((n, len(DECAYS)))      # noqa: E731
        return {"mix": mix, "fast": mix.copy(), "num": z(self.n), "den": z(self.n), "rnum": z(2), "rden": z(2), "matches": 0}

    def read(self, player, g):
        """Return (stream averages, role averages): [the role's average, then the four memories] per stream."""
        s = self.players.get(player) or self.start(g)
        q, fast = s["mix"] / s["mix"].sum(), s["fast"] / s["fast"].sum()
        prior, rate = q @ (self.group_num / self.group_den), self.role_num / self.role_den
        own = np.column_stack([prior, (s["num"] + SHRINK * prior[:, None]) / (s["den"] + SHRINK)])
        role = q @ rate
        return own, np.column_stack([fast @ rate, (s["rnum"] + SHRINK * role[:, None]) / (s["rden"] + SHRINK)])

    def close_match(self):
        """Add the finished match to the role averages, so no team-mate's forecast sees it."""
        for g, v, e, y, te in self.pending:
            self.group_num[g], self.group_den[g] = self.group_num[g] * .9999 + v, self.group_den[g] * .9999 + e
            self.role_num[g], self.role_den[g] = self.role_num[g] * .9999 + y, self.role_den[g] * .9999 + te
        self.pending = []

    def update(self, player, g, w, values, exposures, y, team_exposure):
        """Learn one player-match."""
        if player not in self.players:
            self.players[player] = self.start(g)
        s = self.players[player]
        s["num"], s["den"] = s["num"] * DECAYS + values[:, None], s["den"] * DECAYS + exposures[:, None]
        usual = (self.role_num / self.role_den)[g] * team_exposure
        s["rnum"], s["rden"] = s["rnum"] * DECAYS + usual[:, None], s["rden"] * DECAYS + team_exposure[:, None]
        for name, decay in (("mix", ROLE_DECAY), ("fast", FAST_ROLE_DECAY)):
            s[name] = s[name] * decay
            s[name][g] += w
        s["matches"] += 1
        self.pending.append((g, values, exposures, y, team_exposure))


def learn(d, levels, opp_beta, keep=False):
    """Run the averages over every match. Return them, and with keep=True what each row's forecast would have read."""
    w = d.weight.to_numpy()
    lv = levels.loc[d.team_match]
    vc = d.Venue.map(lambda v: venue_coefficient(v, HOME_ADVANTAGE)).to_numpy()
    fix, team, sub = [], [], []
    for c, rating in (("n", "NPG_Rating_Pre"), ("x", "Assist_Rating_Pre")):
        fx = vc * d.Opp_Factor.to_numpy() ** opp_beta[c]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (d["p_" + c] / (w * d[rating].clip(lower=1e-9))).to_numpy() / fx
        fix.append(fx)
        team.append((lv["k_" + c] * lv["T"]).to_numpy())
        sub.append(np.where(np.isfinite(s) & (s > .5), s, 1.))          # the substitute uplift
    y = d[["y_n", "y_x"]].to_numpy()
    values = [y[:, i] / sub[i] for i in (0, 1)] * 2
    exposures = [team[0] * w, team[1] * w, fix[0] * w, fix[1] * w]
    for col in EXTRAS.values():
        v = d[col].astype(float).to_numpy()
        level = past_level(d.match.to_numpy(), v, w)                    # recording drifts by season
        values.append(np.nan_to_num(v) / np.where(level > 0, level, 1.))
        exposures.append(np.where(np.isnan(v), 0., team[0] * w))
    values, exposures, team_exposure = np.array(values).T, np.array(exposures).T, np.array(team).T * w[:, None]
    gi = d.group.map({g: i for i, g in enumerate(GROUPS)}).to_numpy()
    av, last, seen = Averages(values.shape[1]), None, []
    for i, (p, m) in enumerate(zip(d.Player, d.match, strict=True)):
        if m != last:
            av.close_match()
            last = m
        if keep:
            seen.append(av.read(p, gi[i]))
        av.update(p, gi[i], w[i], values[i], exposures[i], y[i], team_exposure[i])
    av.close_match()
    use = {"team": np.array(team).T, "fix": np.array(fix).T, "sub": np.array(sub).T}
    return av, seen, use


def combine(weights, target, own, role, team, fix, loop, matches):
    """Return a player's rate per 90: `weights` times the columns of column_names(target).

    Args:
        own, role: Averages.read's arrays.
        team: The team forecast in npxG (or xAG).
        fix: Venue times dampened opponent factor (1 for a rating).
        loop: The loop's forecast per 90 times the league level.
        matches: Premier League matches played.
    """
    i = TARGETS.index(target)
    few = FEW_MATCHES / (FEW_MATCHES + matches)
    x = [*(own[i] * team), *(own[2 + i] * fix), loop]
    if target == "x":
        x += [own[4 + e, j] * team for e in range(len(EXTRAS)) for j in EXTRA_MEMORIES]
    x += [*(role[i] * team), loop * few, own[i, 0] * team * few]
    return max(float(weights @ np.array(x)), 0.0)


def ease_in(loop, linked, matches):
    """The rating between the loop's and the team-linked one for a player with this many matches."""
    return loop + np.minimum(matches / EASE_IN, 1) * (linked - loop)


def pre_match_forecasts(d, opp_beta):
    """Return npxG and xAG forecasts of each of build_match_rows' rows, for the minutes played, from earlier matches only."""
    weights = load_weights()
    levels, _ = league_levels(d)
    _, seen, use = learn(d, levels, opp_beta, keep=True)
    w, matches, out = d.weight.to_numpy(), d.groupby("Player").cumcount().to_numpy(), {}
    for i, c in enumerate(TARGETS):
        loop, scale = d["p_" + c].to_numpy(), w * use["sub"][:, i]
        rate = loop * levels["lev_" + c].loc[d.team_match].to_numpy() / scale
        linked = np.array([combine(weights[c], c, *seen[j], use["team"][j, i], use["fix"][j, i], rate[j], matches[j]) for j in range(len(d))])
        out[c] = ease_in(loop, linked * scale, matches)
    return pd.DataFrame(out, index=d.index)


def neutral_team_forecasts(team_current, team_history):
    """Return {team: forecast goals against an average opponent at a neutral venue}, by the team model's own scaling."""
    h = team_history[team_history.Season.eq(team_history.Season.max())]
    scale = np.mean([(h.Home_Prediction / (h.Home_Attack_Rating * h.Away_Defense_Rating)).mean(),
                     (h.Away_Prediction / (h.Away_Attack_Rating * h.Home_Defense_Rating)).mean()])
    return (team_current.set_index("Team").Attack_Rating * team_current.Defense_Rating.mean() * scale).to_dict()


def team_linked_ratings(rated, d, team_current, team_history, opp_beta, listed_group):
    """Return `rated` with NPG/90 and Assists/90 replaced for every outfield player.

    Args:
        rated: The loop's current ratings: Player (full name), Pos, Team, NPG/90, Assists/90, Conversion.
        d: build_match_rows' rows.
        team_current, team_history: The team model's files.
        opp_beta: {"n", "x"}: the loop's opponent exponents.
        listed_group: Function (player) -> position group from transfers.csv, or None; used before his first match.
    """
    weights = load_weights()
    levels, now = league_levels(d)
    av, _, _ = learn(d, levels, opp_beta)
    teams = neutral_team_forecasts(team_current, team_history)
    unknown = sorted(set(rated.Team) - set(teams))
    if unknown:
        raise ValueError(f"no team rating for {unknown}")
    out = rated.copy()
    for r in rated.itertuples():
        if r.Pos == "G":
            continue
        g = GROUPS.index(listed_group(r.Player) or FPL_POSITION_GROUP[r.Pos])
        own, role = av.read(r.Player, g)
        n = av.players[r.Player]["matches"] if r.Player in av.players else 0
        for c, col, conv in (("n", "NPG/90", r.Conversion), ("x", "Assists/90", 1.0)):
            loop = rated.at[r.Index, col] / conv
            linked = combine(weights[c], c, own, role, now["k_" + c] * teams[r.Team], 1.0, loop * now["lev_" + c], n)
            out.at[r.Index, col] = conv * ease_in(loop, linked, n)
    return out
