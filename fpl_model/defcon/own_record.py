"""Mix each defender's and midfielder's defcon forecast with his own record in FPL's counts.

The defcon model learns mostly from fbref-era seasons, and forecasts held out from training were better when half of the
90-minute mean came from a plain average of the player's own defensive actions (§338):

    mean = half the model's + half his own average x (the model's mean in this fixture / its mean v an average opponent)

His own average is this season's 60+ minute matches, last season's at half weight, and four matches of his role's
average last season. Forwards keep the model's chance, but a chance of exactly 0 (the lowest step of its calibration)
gives no mean, so there the mean is his own average.

Rewrites predictions_defensive.csv, predictions_defensive_later.csv and defcon_average_probabilities.csv. The model's own
chances stay beside the mixed ones in Model_* columns, so a second run starts from them. Runs after predict.py, which
writes the three files afresh. DEFCON_OWN_RECORD=0 keeps, or puts back, the model's own forecasts.

Run:
    python -m fpl_model.defcon.own_record
"""
import numpy as np
import pandas as pd

from fpl_model import config, paths
from fpl_model.atomic_write import to_csv_atomic
from fpl_model.defcon.features import (
    QUALIFYING_MINUTES_P90,
    is_defender_pos,
    is_forward_pos,
    is_midfielder_or_forward_pos,
)
from fpl_model.defcon_scaling import mean_at_chance, nb_sf, points_mu90
from fpl_model.league_rates import current_season
from fpl_model.match_order import chrono_order

MODEL_WEIGHT = 0.5                          # both heads, chosen on 2022/23-2024/25
LAST_SEASON_WEIGHT, ROLE_MATCHES = 0.5, 4   # fixed before the test, as a benchmark
FIXTURE_EFFECT = (0.5, 2.0)
THRESHOLD = {"D": 10, "M": 12, "F": 12}
ROWS = {"D": is_defender_pos, "M": is_midfielder_or_forward_pos, "F": is_forward_pos}   # each head's matches
FORECASTS = ("predictions_defensive.csv", "predictions_defensive_later.csv")
AVERAGE = "defcon_average_probabilities.csv"


def role_of(slot, pos):
    """CB / FB for defenders, DM (central) / AM for midfielders, FW for forwards, from a slot text such as "CB,FB"."""
    codes = set() if pd.isna(slot) else {c.strip() for c in str(slot).split(",")}
    if pos == "D":
        return "FB" if "CB" not in codes and codes & {"FB", "WB", "LB", "RB"} else "CB"
    if pos == "M":
        return "DM" if codes & {"DM", "CM"} else "AM"
    return "FW"


def own_averages(matches, players, pos, season):
    """Each player's defensive actions per 90 minutes from his own record, drawn toward his role's average.

    Args:
        matches: Rows of every season in the order played: Season, Player, Position, Slot, Minutes and
            Defensive_Contribution.
        players: The names wanted; one without a match gets the average of the role assumed without a slot.
        pos: "D", "M" or "F".
        season: The current season.
    """
    m = matches[matches["Position"].map(ROWS[pos])]
    slot = m.groupby("Player")["Slot"].agg(lambda s: s.iloc[-1])
    role = pd.Series([role_of(slot.get(p, np.nan), pos) for p in players], index=players)
    m = m[m["Minutes"].ge(QUALIFYING_MINUTES_P90) & m["Season"].isin([season - 1, season])]
    m = m.assign(Role=[role_of(s, pos) for s in m["Slot"]])
    last = m[m["Season"].eq(season - 1)]
    sums = last.groupby("Role")[["Defensive_Contribution", "Minutes"]].sum()
    typical = role.map(sums["Defensive_Contribution"] / sums["Minutes"] * 90)
    if typical.isna().any():
        raise ValueError(f"no {season - 1} matches to average for {sorted(role[typical.isna()].unique())}")
    weight = np.where(m["Season"].eq(season), 1.0, LAST_SEASON_WEIGHT)
    own = m[["Defensive_Contribution", "Minutes"]].mul(weight, axis=0).groupby(m["Player"]).sum().reindex(players).fillna(0.0)
    return (own["Defensive_Contribution"] + ROLE_MATCHES * typical) / (own["Minutes"] / 90 + ROLE_MATCHES)


def mixed_mean(model, neutral, own, pos):
    """The 90-minute mean to forecast with, on the scale of the model's means.

    Args:
        model: The model's mean in this fixture.
        neutral: Its mean against an average opponent.
        own: The player's own average, on the scale of FPL's count.
        pos: "D", "M" or "F".
    """
    model, neutral, own = (np.asarray(v, dtype=float) for v in (model, neutral, own))
    own = own / points_mu90(1.0, pos)   # points multiply a defender's mean by this factor
    if pos == "F":
        return np.where(model > 0, model, own)
    effect = np.divide(model, neutral, out=np.ones_like(model), where=neutral > 0)
    return MODEL_WEIGHT * model + (1 - MODEL_WEIGHT) * own * np.clip(effect, *FIXTURE_EFFECT)


def positions(rows):
    """FPL's position of each row's player; for one who has left, the first position of his latest transfers.csv row up to
    that season (his earliest if all are later), as predict.py fills them."""
    squad = pd.read_csv(paths.current_file("players_current.csv"), encoding="utf-8-sig").drop_duplicates("Player").set_index("Player")["Pos"]
    moves = pd.read_csv(paths.current_file("transfers.csv"), encoding="utf-8-sig").dropna(subset=["Pos"]).sort_values("Season", kind="stable")
    moves = {player: list(zip(g["Season"], g["Pos"].str.split(",").str[0].str.strip(), strict=True)) for player, g in moves.groupby("Player")}

    def moved(player, season):
        records = moves.get(player)
        return np.nan if records is None else ([pos for year, pos in records if year <= season] or [records[0][1]])[-1]

    left = [moved(p, s) for p, s in zip(rows["Player"], rows["Season"], strict=True)]
    return rows["Player"].map(squad).fillna(pd.Series(left, index=rows.index))


def load_matches(season):
    """player_match_stats.csv's rows in the order played, with each one's position and detailed slot."""
    key = ["Season", "Team", "Opponent", "Venue", "Player"]
    m = pd.read_csv(paths.current_file("player_match_stats.csv"), encoding="utf-8-sig", low_memory=False)
    m = m[m["Minutes"].gt(0)]
    slots = pd.read_csv(paths.current_file("player_match_positions.csv"), encoding="utf-8-sig", low_memory=False)
    slots = slots.dropna(subset=["Position_Resolved"]).drop_duplicates(key, keep="last")
    m = m.merge(slots[[*key, "Position_Resolved"]], on=key, how="left", validate="many_to_one")
    m["Position"] = m["Position"].fillna(positions(m))
    m["Slot"] = m["Position_Resolved"].fillna(m["Position"])
    if m.loc[m["Season"].isin([season - 1, season]), "Defensive_Contribution"].isna().any():
        raise ValueError("player_match_stats.csv has matches without Defensive_Contribution")
    return m.assign(_order=chrono_order(m, paths.CURRENT)).sort_values("_order")


def main():
    files = {name: pd.read_csv(paths.current_file(name), encoding="utf-8-sig", low_memory=False, float_precision="round_trip")
             for name in (*FORECASTS, AVERAGE)}
    if not config.get("DEFCON_OWN_RECORD"):
        for name, frame in files.items():
            kept = [c for c in frame if c.startswith("Model_")]
            if kept:
                frame[[c.removeprefix("Model_") for c in kept]] = frame[kept]
                to_csv_atomic(frame.drop(columns=[*kept, "Mean_at_90min"], errors="ignore"), paths.current_file(name), index=False)
        print("DEFCON_OWN_RECORD=0: the model's own defcon forecasts")
        return
    season = current_season()
    matches = load_matches(season)
    average = files[AVERAGE]
    if "Model_Defcon" not in average:
        average["Model_Defcon"] = average["Defcon"]
    for name in FORECASTS:
        if "Model_Probability_at_90min" not in files[name]:
            files[name]["Model_Probability_at_90min"] = files[name]["Probability_at_90min"]
            if "Probability" in files[name]:
                files[name]["Model_Probability"] = files[name]["Probability"]

    for pos, threshold in THRESHOLD.items():
        a = average["Pos"].eq(pos)
        players = average.loc[a, "Player"].tolist()
        own = own_averages(matches, players, pos, season)
        neutral = pd.Series(mean_at_chance(average.loc[a, "Model_Defcon"], threshold), index=players)
        mean = mixed_mean(neutral, neutral, own, pos)
        # A forward's chance stays the model's: only its mean is repaired.
        average.loc[a, "Defcon"] = np.where(pos == "F", average.loc[a, "Model_Defcon"], nb_sf(mean, threshold - 1).round(6))
        for name in FORECASTS:
            f = files[name]
            at = f["Pos"].eq(pos)
            who = f.loc[at, "Player"]
            model = mean_at_chance(f.loc[at, "Model_Probability_at_90min"], threshold)
            mean = mixed_mean(model, who.map(neutral), who.map(own), pos)
            if np.isnan(mean).any():
                raise ValueError(f"{name}: no average forecast for {sorted(who[np.isnan(mean)].unique())[:5]}")
            f.loc[at, "Mean_at_90min"] = mean.round(4)
            if pos == "F":
                continue
            f.loc[at, "Probability_at_90min"] = nb_sf(mean, threshold - 1).round(6)
            if "Probability" in f:   # the same minutes as the model's scaled chance
                scaled = mean_at_chance(f.loc[at, "Model_Probability"], threshold)
                ratio = np.divide(scaled, model, out=np.zeros_like(model), where=model > 0)
                f.loc[at, "Probability"] = nb_sf(mean * ratio, threshold - 1).round(4)
        b = files[FORECASTS[0]]
        b = b[b["Pos"].eq(pos)]
        print(f"{pos}: {len(players)} players; mean chance over 90 minutes {b['Model_Probability_at_90min'].mean():.4f} -> "
              f"{b['Probability_at_90min'].mean():.4f}; mean actions {b['Mean_at_90min'].mean():.2f}")
    for name, frame in files.items():
        to_csv_atomic(frame, paths.current_file(name), index=False)


if __name__ == "__main__":
    main()
