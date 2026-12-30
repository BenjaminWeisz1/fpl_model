"""Points, ratings and tables recalculated from the user's edits, for the local website.

The user can edit start chances, player ratings, penalty shares and team ratings. Every number is recalculated with
part 2's own functions, never a copy of its formulas where one exists; the fixture scaling written inline in
build_simulation_features.py and build_penalty_predictions.py is repeated here and checked against their outputs when
a Model is built (_check). Bonus is simulated again for the matches an edit reaches, and its change is added to the
published figure (steady_draws.py keeps the draws in step), so a match nothing reaches keeps its points exactly.

What each edit does:
    start      The chance of starting in a gameweek. FPL Review's xMins are the chances of starting and of coming on
               times the minutes of each, so the new xMins keep his own minutes and split the rest between coming on and
               not playing as he does now. A player who almost always or never starts takes his other
               gameweeks', then his position's typical one.
    npg, assists, defcon  His rating per 90 minutes v an average opponent (Player ratings page).
    share      His penalty share in every gameweek. Team-mates' shares stay.
    attack, defense  A team's goals for and against v an average opponent, penalties included (Team ratings page).
               Attack also moves his players' goal and assist ratings in proportion, since the team's goals are theirs,
               except a rating the user typed. Defcon forecasts don't follow the team ratings.
League averages stay the model's, so editing one team never moves a match it isn't in.

    model = Model()
    result = model.recalculate(edits)      # edits as described in edit_store.py
"""
from __future__ import annotations

import functools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fpl_model import paths
from fpl_model.assemble import build_predicted_points as points_stage
from fpl_model.assemble import build_simulation_features as features_stage
from fpl_model.bonus import simulate_bonus
from fpl_model.defcon_scaling import points_mu90
from fpl_model.edits.edit_store import empty_edits
from fpl_model.edits.steady_draws import SteadyDraws
from fpl_model.forecast_horizon import week_weights
from fpl_model.keeper_saves import goalkeeper_event_rates, save_fixture_multiplier, save_fixture_reference
from fpl_model.league_rates import mean_npg, penalty_rates
from fpl_model.minutes_penalties_cs.build_minutes_probabilities import interpolate
from fpl_model.minutes_penalties_cs.build_penalty_predictions import (
    MISSED_PENALTY_PTS,
    PRIOR_CONVERSION,
    build_conversion_rates,
    resolve_names,
)
from fpl_model.optimizer import availability
from fpl_model.site_export import export_site_data as site
from fpl_model.team_ratings.predicted_table import outcome_probs
from fpl_model.team_ratings.update_team_ratings import HOME_ADVANTAGE

FIXTURE = ["Web_Name", "Round", "MatchID"]
FEW_STARTS, LITTLE_REST, FEW_CAMEOS = .02, .1, .01   # below these a player's own split says nothing
ROTATED = (.3, .9)                                    # start chances whose split stands in for a player without one
CHANGED = 1e-6
THREADS = 4                                           # matches simulated at once


def read(name, **options):
    return pd.read_csv(paths.current_file(name), encoding="utf-8-sig", low_memory=False, **options)


@dataclass
class Result:
    projections: dict     # the site's projections.json, ratings.json and teams.json, with the model's own values beside
    ratings: dict
    teams: dict
    frames: dict          # the edited data/current files, by name, for the solver
    chances: pd.DataFrame | None   # zero_minute_chances.csv


class Model:
    """This week's forecasts and everything needed to recalculate them. Reads data/current once."""

    def __init__(self):
        self.players = read("players_current.csv")
        self.short = dict(zip(self.players["Team"], self.players["Team_Short"], strict=True))
        self.minutes = read("minutes.csv")
        self.files = {name: read(name) for name in (
            "predicted_points.csv", "predicted_components.csv", "player_ratings.csv", "team_ratings_current.csv",
            "fixture_goal_predictions.csv", "predicted_table.csv")}
        self.files |= {"players_current.csv": self.players, "minutes.csv": self.minutes}
        self.rounds = site.window_rounds(self.files["predicted_points.csv"])
        shares = read("penalty_share.csv")
        shares["Player"] = resolve_names(shares, self.players, "Player")
        self.files["penalty_share.csv"] = shares
        self.ids = {key: i for key, i in site.player_ids(self.minutes, self.players).items()}
        self.names = {i: key for key, i in self.ids.items()}
        self.teams = self.files["team_ratings_current.csv"].set_index("Team")
        self.team_names = {self.short[t]: t for t in self.teams.index}

        self.attempts_per_goal, self.conversion = penalty_rates()
        self.with_penalties = 1 + self.attempts_per_goal * self.conversion
        self.conversions = build_conversion_rates(read("penalty_log.csv"), read("player_match_stats.csv"))
        self.lookup = read("mins_lookup_table.csv").sort_values("xMins")
        self.saves_per_90 = goalkeeper_event_rates(self.players)
        self.save_reference = save_fixture_reference(read("team_ratings_history.csv"))
        self.league = simulate_bonus.league_constants()

        self.rows = self._fixture_rows()
        self.cards = points_stage.card_inputs(self.rows, self.players)
        self.simulated = {}
        self._check()
        self.published = self._pages(self.files, self.rows)

    # ── Inputs ────────────────────────────────────────────────────────────────────────────────────────────────────
    def _fixture_rows(self):
        """simulation_features.csv with each row's penalties, bonus, ratings before fixture scaling, and start split."""
        rows = read("simulation_features.csv")
        key = ["Player", "GW", "MatchID"]
        penalties = read("penalty_predictions_fixtures.csv")[[*key, "PenPts", "PenGoals"]]
        bonus = read("bonus_predictions.csv")[[*key, "Expected_Bonus"]]
        rows = rows.merge(penalties, on=key, how="left", validate="one_to_one").merge(bonus, on=key, how="left", validate="one_to_one")
        rows[["PenPts", "PenGoals", "Expected_Bonus"]] = rows[["PenPts", "PenGoals", "Expected_Bonus"]].fillna(0)
        rows["Code"], rows["Opp_Code"] = rows["Team"].map(self.short), rows["Opponent"].map(self.short)
        rows["ID"] = [self.ids.get(k, -1) for k in zip(rows["Web_Name"], rows["Code"], strict=True)]

        ratings = read("player_goal_assist_ratings.csv").drop_duplicates("Player", keep="last").set_index("Player")
        for column, source in (("NPG_Rating", "NPG/90"), ("Assist_Rating", "Assists/90")):
            rows[column] = rows["Web_Name"].map(ratings[source]).fillna(0.0)
        shares = self.files["penalty_share.csv"].drop_duplicates("Player").set_index("Player")
        shares = shares[[f"GW{g}" for g in sorted(rows["GW"].unique())]].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        shares.columns = [int(c[2:]) for c in shares]
        rows["Share"] = pd.Series(shares.stack().to_dict()).reindex(
            pd.MultiIndex.from_frame(rows[["Web_Name", "GW"]])).fillna(0.0).to_numpy()
        rows["Conversion"] = rows["Player"].map(self.conversions).fillna(PRIOR_CONVERSION)

        venue = np.where(rows["Venue"].eq("Home"), HOME_ADVANTAGE, 2 - HOME_ADVANTAGE)
        against = rows["Opponent"].map(self.teams["Defense_Rating"]) / self.teams["Defense_Rating"].mean()
        rows["Goal_Fixture"] = against ** features_stage.OPP_BETA_NPG * venue
        rows["Assist_Fixture"] = against ** features_stage.OPP_BETA_AST * venue
        rows["Team_NPG"] = (rows["Team"].map(self.teams["Attack_Rating"]) * rows["Opponent"].map(self.teams["Defense_Rating"])
                            / mean_npg() * venue)
        self.clock = float((rows["xMins"] / rows["xMins_Raw"]).median())
        self.has_starts = paths.current_file("fplreview_minutes_breakdown.csv").exists()
        if self.has_starts:
            rows = self._add_start_split(rows)
        return rows

    def _add_start_split(self, rows):
        """Add Start (the chance of starting), the minutes of a start and of a cameo, and Comes_On (the chance of
        coming on when not starting), Full_Share (of his starts, how many he finishes) and Usual_Off_Minute (when he goes off
        in the others), from FPL Review's breakdown."""
        b = read("fplreview_minutes_breakdown.csv")
        fixtures = read("minutes_probabilities_fixtures.csv")[["ID", "Round", "Opponent", "Home", "Player", "MatchID"]]
        b = b.merge(fixtures, left_on=["ID", "Gameweek", "Opponent", "Home"], right_on=["ID", "Round", "Opponent", "Home"],
                    how="inner", validate="one_to_one")
        start, rest = b["P_Full"] + b["P_SubOff"], b["P_SubOn"] + b["P_Unused"]
        b["Start"], b["P_Unused"] = start, b["P_Unused"]
        b["Full_Share"] = (b["P_Full"] / start).where(start > FEW_STARTS)
        b["Usual_Off_Minute"] = b["Min_SubOff"].where(b["P_SubOff"] > FEW_STARTS)
        b["Start_Minutes"] = ((b["P_Full"] * b["Min_Full"] + b["P_SubOff"] * b["Min_SubOff"]) / start).where(start > FEW_STARTS)
        b["Comes_On"] = (b["P_SubOn"] / rest).where(rest > LITTLE_REST)
        b["Cameo_Minutes"] = b["Min_SubOn"].where(b["P_SubOn"] > FEW_CAMEOS)
        typical = b[b["Start"].between(*ROTATED)]
        for column in ("Start_Minutes", "Comes_On", "Cameo_Minutes", "Full_Share", "Usual_Off_Minute"):
            own = b.groupby("ID")[column].transform("mean")
            position = b["Pos"].map(typical.groupby("Pos")[column].median()).fillna(b["Pos"].map(b.groupby("Pos")[column].median()))
            b[column] = b[column].fillna(own).fillna(position).fillna(0.0)
        columns = ["Start", "P_Unused", "Start_Minutes", "Comes_On", "Cameo_Minutes", "Full_Share", "Usual_Off_Minute"]
        return rows.merge(b.rename(columns={"Player": "Web_Name"})[[*FIXTURE, *columns]], on=FIXTURE, how="left", validate="one_to_one")

    def _check(self):
        """The repeated formulas must give part 2's own figures, or an edit would move more than it says."""
        everyone = pd.Series(True, index=self.rows.index)
        again = self._score(self._scaled(self.rows, everyone))
        published = self.files["predicted_components.csv"].rename(columns={"Player": "Web_Name"})
        both = again.merge(published[[*FIXTURE, "TotalPts"]], on=FIXTURE, how="outer", suffixes=("", "_Published"), validate="one_to_one")
        gap = (both["TotalPts"] - both["TotalPts_Published"]).abs()
        if gap.isna().any() or gap.max() > .011:
            raise ValueError(f"the recalculation doesn't reproduce this week's points (largest gap {gap.max():.3f}): "
                             "are part 1 and part 2 from the same run?")

    # ── Recalculation ─────────────────────────────────────────────────────────────────────────────────────────────
    def _scaled(self, rows, touched):
        """Rebuild the touched rows' fixture figures from their minutes and ratings, as part 2 does."""
        rows, t = rows.copy(), rows[touched]
        cameo = np.minimum(np.maximum(t["P1"] - t["P60"], 0.0) * features_stage.SHORT_MINUTES, t["xMins_Raw"])
        cameo = np.where(t["xMins_Raw"] > 0, cameo / t["xMins_Raw"].where(t["xMins_Raw"] > 0, 1.0), 0.0)
        uplift = {k: 1 + (v - 1) * cameo for k, v in features_stage.SUB_SHORT_UPLIFT.items()}
        rows.loc[touched, "NPG90_scaled"] = t["NPG_Rating"] * t["Goal_Fixture"] * uplift["npxG"]
        rows.loc[touched, "Ast90_scaled"] = t["Assist_Rating"] * t["Assist_Fixture"] * uplift["xAG"] + t["FPLOnly_Ast90"]
        attempts = t["Team_NPG"] * self.attempts_per_goal * t["Share"] * (t["xMins"] / 90).clip(upper=1)
        rows.loc[touched, "PenAttempts"] = attempts
        rows.loc[touched, "PenGoals"] = attempts * t["Conversion"]
        goal = t["Pos"].map(points_stage.PTS_PER_GOAL)
        rows.loc[touched, "PenPts"] = attempts * (t["Conversion"] * goal - (1 - t["Conversion"]) * MISSED_PENALTY_PTS)
        rows.loc[touched, "CS_Prob_Team"] = np.exp(-t["Expected_Goals_Conceded"])
        return rows

    def _score(self, rows):
        return points_stage.score_fixtures(rows, self.saves_per_90, self.save_reference, self.cards)

    def _apply(self, edits):
        """(rows with the edits, which rows they reach)."""
        rows, touched = self.rows.copy(), pd.Series(False, index=self.rows.index)
        for player, weeks in edits["start"].items():
            for week, chance in weeks.items():
                at = (rows["ID"] == int(player)) & (rows["Round"] == int(week))
                r = rows[at]
                minutes = chance * r["Start_Minutes"] + (1 - chance) * r["Comes_On"] * r["Cameo_Minutes"]
                appearance = np.round(interpolate(minutes, self.lookup["xMins"].values, self.lookup["AppPts"].values), 4)
                p60 = np.round(interpolate(minutes, self.lookup["xMins"].values, self.lookup["P60"].values), 4)
                rows.loc[at, "xMins_Raw"], rows.loc[at, "xMins"] = minutes, minutes * self.clock
                rows.loc[at, "AppPts"], rows.loc[at, "P60"], rows.loc[at, "P1"] = appearance, p60, appearance - p60
                rows.loc[at, "Full"], rows.loc[at, "Taken_Off"] = chance * r["Full_Share"], chance * (1 - r["Full_Share"])
                rows.loc[at, "Brought_On"] = (1 - chance) * r["Comes_On"]
                rows.loc[at, "Off_Minute"], rows.loc[at, "On_Minutes"] = r["Usual_Off_Minute"], r["Cameo_Minutes"]
                rows.loc[at, "P_Unused"], rows.loc[at, "Start"] = (1 - chance) * (1 - r["Comes_On"]), chance
                touched |= at
        for code, rating in edits["teams"].items():
            team = self.team_names[code]
            attack, defense = (rating[k] / self.with_penalties / self.teams.at[team, c] if k in rating else 1.0
                               for k, c in (("attack", "Attack_Rating"), ("defense", "Defense_Rating")))
            ours, theirs = rows["Team"] == team, rows["Opponent"] == team
            rows.loc[ours, ["NPG_Rating", "Assist_Rating", "Team_NPG"]] *= attack
            rows.loc[theirs, "Expected_Goals_Conceded"] *= attack
            rows.loc[ours, "Expected_Goals_Conceded"] *= defense
            rows.loc[theirs, "Goal_Fixture"] *= defense ** features_stage.OPP_BETA_NPG
            rows.loc[theirs, "Assist_Fixture"] *= defense ** features_stage.OPP_BETA_AST
            rows.loc[theirs, "Team_NPG"] *= defense
            touched |= ours | theirs
        for player, rating in edits["players"].items():
            at = rows["ID"] == int(player)
            for stat, column in (("npg", "NPG_Rating"), ("assists", "Assist_Rating"), ("share", "Share")):
                if stat in rating:
                    rows.loc[at, column] = rating[stat]
            if "defcon" in rating:
                rows.loc[at, "Defcon_Mu90"] = self._defcon_means(int(player), rows[at], rating["defcon"])
            touched |= at
        return self._scaled(rows, touched), touched

    def applicable(self, edits):
        """The edits this week's forecasts can take: weeks in the window, and players and teams still in them."""
        rated = set(zip(self.files["player_ratings.csv"]["Player"], self.files["player_ratings.csv"]["Team"], strict=True))
        no_defcon = set(self.rows.loc[self.rows["Pos"] == "G", "ID"])
        out = empty_edits()
        if self.has_starts:
            known = set(self.rows.loc[self.rows["Start"].notna(), "ID"])
            for player, weeks in edits["start"].items():
                weeks = {w: v for w, v in weeks.items() if int(w) in self.rounds}
                if weeks and int(player) in known:
                    out["start"][player] = weeks
        for player, rating in edits["players"].items():
            rating = {k: v for k, v in rating.items() if k != "defcon" or int(player) not in no_defcon}
            if rating and self.names.get(int(player)) in rated:
                out["players"][player] = rating
        out["teams"] = {code: rating for code, rating in edits["teams"].items() if code in self.team_names}
        return out

    def _defcon_means(self, player, rows, target):
        """The player's mean defensive actions per fixture, all scaled so his rating becomes `target`."""
        name, code = self.names[player]
        r = self.files["player_ratings.csv"]
        shown = float(r.loc[(r["Player"] == name) & (r["Team"] == code), "Defcon"].iloc[0])
        threshold, position = rows["Threshold"].iloc[0], rows["Pos"].iloc[0]
        new = features_stage.invert_mu(target, threshold - 1)
        old = features_stage.invert_mu(shown, threshold - 1) if shown > 0 else 0.0
        if old <= 0 or not rows["Defcon_Mu90"].gt(0).all():
            return new / float(points_mu90(1.0, position))
        return rows["Defcon_Mu90"] * new / old

    def _match_bonus(self, rows):
        """Each player's simulated bonus in one match, remembered by its inputs."""
        columns = ["P1", "P60", "NPG90_scaled", "Ast90_scaled", "PenAttempts", "Defcon_Mu90", "Expected_Goals_Conceded"]
        key = (int(rows["MatchID"].iloc[0]), int(rows["Round"].iloc[0]), rows[columns].to_numpy(dtype=float).round(7).tobytes())
        if key not in self.simulated:
            home = rows["Venue"].eq("Home")
            conceded = {side: float(rows.loc[mask, "Expected_Goals_Conceded"].iloc[0]) for side, mask in (("home", home), ("away", ~home))}
            rows = rows.assign(Defcon_Mu90=rows["Defcon_Mu90"].fillna(0.0), GK_Save_Mult=save_fixture_multiplier(
                rows["Expected_Goals_Conceded"], self.save_reference) if simulate_bonus.SAVE_FIXTURE_ON else 1.0)
            bonus, _, _ = simulate_bonus.simulate_match(rows, conceded["home"], conceded["away"], rows.loc[home, "Team"].iloc[0],
                                                        simulate_bonus.N_DRAWS, draws=SteadyDraws(key[0] * 100 + key[1]))
            if len(self.simulated) > 3000:
                self.simulated.clear()
            self.simulated[key] = bonus
        return self.simulated[key]

    def recalculate(self, edits):
        """The site's three payloads and the solver's files with the edits applied."""
        edits = self.applicable(edits)
        rows, touched = self._apply(edits)
        reached = touched.groupby([rows["MatchID"], rows["Round"]]).transform("any")
        matches = [match for _, match in rows[reached].groupby(["MatchID", "Round"])]
        with ThreadPoolExecutor(THREADS) as pool:
            edited = list(pool.map(self._match_bonus, matches))
            published = list(pool.map(lambda match: self._match_bonus(self.rows.loc[match.index]), matches))
        for match, new, old in zip(matches, edited, published, strict=True):
            change = new - old
            rows.loc[match.index, "Expected_Bonus"] = np.maximum(match["Expected_Bonus"] + change, 0.0)
        files = dict(self.files)
        if reached.any():
            scored = self._score(rows)
            files["predicted_components.csv"] = pd.concat([
                points_stage.component_table(scored[reached], self.players).round(4),
                self.files["predicted_components.csv"].merge(
                    rows.loc[~reached, FIXTURE].rename(columns={"Web_Name": "Player"}), on=["Player", "Round", "MatchID"])], ignore_index=True)
            files["predicted_points.csv"] = self._points_table(scored, reached)
        files["minutes.csv"] = self._minutes_table(rows, edits)
        files["penalty_share.csv"] = self._share_table(edits)
        files["player_ratings.csv"] = self._ratings_table(edits)
        files["team_ratings_current.csv"], files["predicted_table.csv"] = self._team_tables(edits)
        pages = self._pages(files, rows)
        self._add_model_values(pages)
        return Result(*pages, frames=files, chances=self._chances(rows, edits))

    def warm_up(self):
        """Simulate every match as published, so the first edits needn't."""
        for _, match in self.rows.groupby(["MatchID", "Round"]):
            self._match_bonus(match)

    # ── Edited files ──────────────────────────────────────────────────────────────────────────────────────────────
    def _points_table(self, scored, reached):
        """predicted_points.csv with the totals of every player in a reached match."""
        out = self.files["predicted_points.csv"].copy()
        weeks = [str(w) for w in self.rounds]
        key = [scored["Web_Name"], scored["Code"], scored["Round"]]
        points = (scored["TotalPts"] * scored["Likelihood"]).groupby(key).sum().round(2)
        points = points[reached.groupby(key).any()].unstack().reindex(columns=self.rounds)
        points = points.reindex(pd.MultiIndex.from_frame(out[["Player", "Team"]])).to_numpy()
        out[weeks] = np.where(np.isnan(points), out[weeks], points)
        out["Total"] = out[[str(w) for w in self.rounds]].sum(axis=1).round(2)
        return out

    def _minutes_table(self, rows, edits):
        out = self.minutes.copy()
        for player, weeks in edits["start"].items():
            for week in weeks:
                r = rows[(rows["ID"] == int(player)) & (rows["Round"] == int(week))]
                column = f"{week}_xMins"
                out[column] = out[column].astype(float)
                out.loc[out["ID"] == int(player), column] = float((r["xMins_Raw"] * r["Likelihood"]).sum())
        return out

    def _share_table(self, edits):
        out = self.files["penalty_share.csv"].copy()
        weeks = [f"GW{i}" for i in range(1, len(self.rounds) + 1)]
        for player, rating in edits["players"].items():
            if "share" in rating:
                name, code = self.names[int(player)]
                at = (out["Player"] == name) & (out["Team"] == code)
                if not at.any():
                    out = pd.concat([out, pd.DataFrame([{"Player": name, "Team": code}])], ignore_index=True)
                    at = (out["Player"] == name) & (out["Team"] == code)
                out[weeks] = out[weeks].astype(float)
                out.loc[at, weeks] = rating["share"]
        return out

    def _ratings_table(self, edits):
        out = self.files["player_ratings.csv"].copy()
        for code, rating in edits["teams"].items():
            if "attack" in rating:
                model = self.teams.at[self.team_names[code], "Attack_Rating"] * self.with_penalties
                out.loc[out["Team"] == code, ["NPG", "Assists"]] *= rating["attack"] / model
        for player, rating in edits["players"].items():
            name, code = self.names[int(player)]
            for stat, column in (("npg", "NPG"), ("assists", "Assists"), ("defcon", "Defcon")):
                if stat in rating:
                    out.loc[(out["Player"] == name) & (out["Team"] == code), column] = rating[stat]
        return out

    @functools.cached_property
    def _remaining(self):
        """The season's fixtures without a result, as (home, away): every pair of clubs meets once at each ground."""
        r = read("match_results.csv")
        r = r[(r["Season"] == r["Season"].max()) & r["Home_Goals"].notna()]
        played = set(zip(r["Home"], r["Away"], strict=True))
        return [(h, a) for h in self.teams.index for a in self.teams.index if h != a and (h, a) not in played]

    def _expected_points(self, teams, only):
        """Expected points of each team over the remaining matches that involve a team in `only`."""
        out, scale = dict.fromkeys(teams.index, 0.0), self.with_penalties / mean_npg()
        for home, away in self._remaining:
            if home in only or away in only:
                win, draw, loss = outcome_probs(
                    teams.at[home, "Attack_Rating"] * teams.at[away, "Defense_Rating"] * HOME_ADVANTAGE * scale,
                    teams.at[away, "Attack_Rating"] * teams.at[home, "Defense_Rating"] * (2 - HOME_ADVANTAGE) * scale)
                out[home] += 3 * win + draw
                out[away] += 3 * loss + draw
        return pd.Series(out)

    def _team_tables(self, edits):
        """(team_ratings_current.csv, predicted_table.csv) with the edited ratings."""
        table = self.files["predicted_table.csv"]
        if not edits["teams"]:
            return self.files["team_ratings_current.csv"], table
        teams = self.teams.copy()
        for code, rating in edits["teams"].items():
            for stat, column in (("attack", "Attack_Rating"), ("defense", "Defense_Rating")):
                if stat in rating:
                    teams.loc[self.team_names[code], column] = rating[stat] / self.with_penalties
        only = {self.team_names[code] for code in edits["teams"]}
        change = self._expected_points(teams, only) - self._expected_points(self.teams, only)
        table = table.assign(**{c: table[c] + table["Team"].map(change) for c in ("Exp_Points_Remaining", "Predicted_Points")})
        return teams.reset_index(), table.sort_values("Predicted_Points", ascending=False)

    @functools.cached_property
    def _model_chances(self):
        return availability.zero_minute_probabilities(self.rounds)[0]

    def _chances(self, rows, edits):
        """Each player's chance of 0 minutes per gameweek, for the solver's bench and captain cover."""
        if not self.has_starts:
            return None
        p0 = dict(self._model_chances)
        for player, weeks in edits["start"].items():
            for week in weeks:
                r = rows[(rows["ID"] == int(player)) & (rows["Round"] == int(week))]
                p0[int(player), int(week)] = float((1 - r["Likelihood"] * (1 - r["P_Unused"])).prod())
        return pd.DataFrame([(i, w, v) for (i, w), v in sorted(p0.items())], columns=["ID", "Gameweek", "P0"])

    # ── Pages ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def _strength(self, teams):
        """The fixture ticker's goals for and against an average team v each opponent, on the model's averages."""
        scale = self.with_penalties / mean_npg()
        attack, defense = self.teams["Attack_Rating"].mean(), self.teams["Defense_Rating"].mean()
        out = {}
        for team, r in teams.set_index("Team").iterrows():
            for venue, own in (("H", HOME_ADVANTAGE), ("A", 2 - HOME_ADVANTAGE)):
                out[self.short[team], venue] = (attack * r["Defense_Rating"] * own * scale,
                                                r["Attack_Rating"] * defense * (2 - own) * scale)
        return out

    def _pages(self, files, rows):
        rates = (self.attempts_per_goal, self.conversion)
        projections = site.build_projections(files)
        ratings = site.build_ratings(files, rates, self.conversions)
        teams = site.build_teams(files, self._strength(files["team_ratings_current.csv"]), rates)
        starts = self._weekly_starts(rows) if self.has_starts else {}
        weights = week_weights(len(self.rounds))
        for p in projections["players"]:
            p["start"] = starts.get(p["id"])
        for p in ratings["players"]:
            p["id"] = self.ids.get((p["name"], p["team"]))
            weekly = starts.get(p["id"])
            p["start"] = None if weekly is None else round(
                math.fsum(w * (s or 0.0) for w, s in zip(weights, weekly, strict=True)) / sum(weights), 4)
        return projections, ratings, teams

    def _weekly_starts(self, rows):
        """{FPL id: his start chance in each gameweek, None without a fixture}; a double's is the average of its matches."""
        r = rows[(rows["ID"] >= 0) & rows["Start"].notna()]
        sums = pd.DataFrame({"ID": r["ID"], "Round": r["Round"], "s": r["Start"] * r["Likelihood"], "l": r["Likelihood"]})
        sums = sums.groupby(["ID", "Round"]).sum()
        chance = (sums["s"] / sums["l"].where(sums["l"] > 0)).unstack().reindex(columns=self.rounds)
        return {int(i): [None if pd.isna(v) else round(float(v), 4) for v in values]
                for i, values in zip(chance.index, chance.to_numpy(), strict=True)}

    def _add_model_values(self, pages):
        """Put the model's own values beside every row an edit moved, as row["model"]."""
        for edited, published in zip(pages, self.published, strict=True):
            for part in ("players", "ratings", "table"):
                key = ("name", "team")
                before = {tuple(r[k] for k in key): r for r in published.get(part, [])}
                for row in edited.get(part, []):
                    model = before[tuple(row[k] for k in key)]
                    changed = {k: model[k] for k, v in row.items() if k in model and _differs(v, model[k])}
                    if changed:
                        row["model"] = changed


def _differs(a, b):
    if isinstance(a, list):
        return len(a) != len(b) or any(_differs(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) > CHANGED
    return a != b
