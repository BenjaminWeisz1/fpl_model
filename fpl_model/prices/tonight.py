"""Tonight's price changes as money credits for the Solver's first-week moves (§319, PRICES.md).

FPL publishes, for every player, its projected price-change progress at each of its next price-change deadlines
(bootstrap-static `price_change_projections`, offset 0 = tonight, midnight UTC; the same figures as the Predicted
Progress column on fantasy.premierleague.com/en/price-changes). Until the hourly log (log_prices.py) is long enough to
fit chances on, an interim rule (user decision 2026-12-21) turns tonight's projection into a chance:
projected progress at or beyond +/-100% is a certain rise or fall, from 95% to 99.9% a 75% chance, below that none. A
player whose changes are locked past tonight (`price_change_locked_until`) or who is calibrating gets no chance.

Money is worth MONEY_PER_GW points per 0.1M per gameweek left in the season, not discounted by the Solver's week decay
(user decision: the decay is for uncertainty in which players to sell; this figure already allows for uncertainty).

With the Solver's price option on, every first-week move is taken to be made before tonight's change:
- buying a player now rather than after tonight saves 0.1M if he rises and costs 0.1M if he falls:
  credit = value x (P(rise) - P(fall));
- selling a player you own now rather than after tonight keeps his selling price as it is: credit = value x (selling
  price now - expected selling price after tonight), with FPL's rule SP = PP + floor((CP - PP) / 0.2) x 0.1 above the
  purchase price and SP = CP at or below it. So a rise forgone costs only when it would have made the gain even, and a
  fall avoided while in profit saves only from an even gain.
Players kept are unaffected. Later weeks' moves get no credit: the prediction covers tonight only.
"""
from datetime import datetime

LAST_GW = 38
MONEY_PER_GW = 0.03  # points per 0.1M per gameweek left (user decision 2026-12-21)
CERTAIN_AT = 100.0   # interim rule: projected progress at or beyond this is a certain change
LIKELY_AT = 95.0     # ... and from here to CERTAIN_AT a LIKELY_CHANCE
LIKELY_CHANCE = 0.75


def money_value(next_gw):
    """Points per 0.1M for the rest of the season: MONEY_PER_GW per gameweek from next_gw to the last."""
    return MONEY_PER_GW * max(0, LAST_GW - next_gw + 1)


def chance_from_progress(percent):
    """(P(rise), P(fall)) from tonight's projected progress in percent, by the interim rule."""
    size = abs(percent)
    chance = 1.0 if size >= CERTAIN_AT else LIKELY_CHANCE if size >= LIKELY_AT else 0.0
    return (chance, 0.0) if percent > 0 else (0.0, chance)


def tonight_deadline(fpl):
    deadlines = fpl.get("game_config", {}).get("settings", {}).get("price_change_deadlines") or []
    return deadlines[0] if deadlines else None


def _utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def chances(fpl):
    """{player id: (P(rise), P(fall))} tonight, for players with a non-zero chance."""
    deadline = tonight_deadline(fpl)
    out = {}
    for e in fpl["elements"]:
        tonight = next((p for p in e.get("price_change_projections") or [] if p["offset"] == 0), None)
        if tonight is None or e.get("price_change_calibrating"):
            continue
        locked = e.get("price_change_locked_until")
        if locked and (deadline is None or _utc(locked) >= _utc(deadline)):
            continue
        rise, fall = chance_from_progress(float(tonight["projected_percent"]))
        if rise or fall:
            out[e["id"]] = (rise, fall)
    return out


def selling_price(purchase, current):
    """FPL's selling price, in tenths: half of any rise above the purchase price, rounded down."""
    return purchase + (current - purchase) // 2 if current > purchase else current


def move_credits(fpl, team, next_gw):
    """The money credits, in points, for first-week moves made before tonight: {"buy": {id: points}, "sell": {id:
    points}} with zeros left out, plus the value of 0.1M, tonight's deadline and the chances used."""
    value = money_value(next_gw)
    odds = chances(fpl)
    cost = {e["id"]: e["now_cost"] for e in fpl["elements"]}
    owned = {p["element"]: p["purchase_price"] for p in team["picks"]}
    buy = {p: value * (rise - fall) for p, (rise, fall) in odds.items() if p not in owned}
    sell = {}
    for p, purchase in owned.items():
        rise, fall = odds.get(p, (0.0, 0.0))
        now = selling_price(purchase, cost[p])
        after = (rise * selling_price(purchase, cost[p] + 1) + fall * selling_price(purchase, cost[p] - 1)
                 + (1 - rise - fall) * now)
        sell[p] = value * (now - after)
    return {"value_per_tenth": value, "deadline": tonight_deadline(fpl),
            "buy": {p: round(c, 6) for p, c in buy.items() if c},
            "sell": {p: round(c, 6) for p, c in sell.items() if c},
            "chances": {p: list(c) for p, c in odds.items()}}
