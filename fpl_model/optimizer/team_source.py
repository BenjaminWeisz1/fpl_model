"""The squad the solver starts from, in team_data.json's format (FPL's /my-team/ endpoint): rebuilt from an FPL team ID
(public endpoints only) plus the changes the user enters, or the repo's team_data.json. Used by the website's Solver page
(website_plan.md step 5, §228).

From an ID, the squad is rebuilt as upstream's generate_team_json does (open_fpl_solver/dev/solver.py): the first
gameweek's picks at start prices, then every transfer outside Free Hit weeks; free transfers follow
optimizer_brief.md (+1 a week, capped at 5, carried unchanged after a Wildcard or Free Hit week). Differences from
upstream, each because upstream's version gives a wrong team in that case:
- transfers already made for the next gameweek count as `made` (upstream fails on them);
- chips are the instances in bootstrap-static, marked played from the entry's history, so chips.validate can read them;
- the result is checked against what FPL itself reports: the bank and the 15 players after the latest finished
  gameweek, the bank at the first gameweek, and each week's hits. Where FPL's figure settles a difference it is used and
  a warning returned; a squad that differs is an error.
Not visible publicly: transfers made, or a chip played, since the last deadline, and extra free transfers FPL hands out
to everyone. The user enters those and apply_changes adds them (they replaced pasted JSON, §324).
"""
from fpl_model.optimizer.chips import CHIPS, FPL_NAMES

BASE_URL = "https://fantasy.premierleague.com/api"
START_BUDGET = 1000  # £100.0m in tenths
MAX_FT = 5
MAX_PER_CLUB = 3
SQUAD_SIZE = 15


class TeamError(ValueError):
    """The team can't be built or doesn't pass a check; the message says what to do."""


def chip_instances(static, played):
    """team_data.json-style chip list: each bootstrap-static instance, with status from the entry's played chips
    ({name: [events]})."""
    out = []
    for c in static["chips"]:
        events = [e for e in played.get(c["name"], []) if c["start_event"] <= e <= c["stop_event"]]
        out.append({"name": c["name"], "number": c.get("number"), "start_event": c["start_event"], "stop_event": c["stop_event"],
                    "status_for_entry": "played" if events else "available", "played_by_entry": events})
    return out


HIT_COST = 4


def free_transfers(counts, first_gw, next_gw, chip_weeks, charged=None, warnings=None):
    """FTs for next_gw. counts: {gw: transfers made in that gw}; chip_weeks: Wildcard and Free Hit weeks.
    charged ({gw: points FPL deducted for hits}, from the entry's history) checks each week: the hits the rebuilt FT
    count implies must be the ones FPL charged. If not, FPL gave free transfers this rule doesn't know about: the count
    that explains the charge is used, and a message is added to warnings."""
    fts = 1  # the week after the first gameweek starts with one
    for gw in range(first_gw + 1, next_gw):
        if gw in chip_weeks:
            continue
        made = counts.get(gw, 0)
        if charged is not None and charged.get(gw, 0) != HIT_COST * max(0, made - fts):
            hits = charged.get(gw, 0) // HIT_COST
            fts = min(max(made - hits, 0), MAX_FT)
            if warnings is not None:
                warnings.append(f"FPL charged {charged.get(gw, 0)} points for {made} transfers in GW{gw}, which doesn't fit the "
                                "usual free-transfer rule, so your free transfers are worked out from that charge.")
        fts = min(max(fts - counts.get(gw, 0), 0) + 1, MAX_FT)
    return fts


def selling_price(purchase, now):
    return purchase + (now - purchase) // 2 if now > purchase else now


def first_prices(squad, first_gw, bank, elements, fetch):
    """Purchase prices of a first squad picked after prices had moved: each player's price at that gameweek's deadline
    (element-summary history), or his start price without a match by then. Returns (prices, whether they add up to what
    the squad cost); a price that moved between the pick and the deadline is what makes them not add up."""
    prices = {}
    for pid in squad:
        rows = [h for h in fetch(f"{BASE_URL}/element-summary/{pid}/")["history"] if h["round"] <= first_gw]
        prices[pid] = (max(rows, key=lambda h: h["round"])["value"] if rows
                       else elements[pid]["now_cost"] - elements[pid]["cost_change_start"])
    return prices, sum(prices.values()) == START_BUDGET - bank


def team_from_id(team_id, fetch):
    """fetch(url) -> parsed JSON. Returns the team dict, with "warnings" (messages for the user); raises
    TeamError when the squad can't be rebuilt."""
    warnings = []
    static = fetch(f"{BASE_URL}/bootstrap-static/")
    elements = {e["id"]: e for e in static["elements"]}
    next_gw = next((e["id"] for e in static["events"] if e["is_next"]), None)
    if next_gw is None:
        raise TeamError("FPL shows no next gameweek (the season is over).")
    try:
        history = fetch(f"{BASE_URL}/entry/{team_id}/history/")
    except Exception as error:
        raise TeamError(f"FPL has no team {team_id} ({error}).") from error
    if not history.get("current"):
        raise TeamError(f"Team {team_id} has not played a gameweek yet, so FPL doesn't show its squad. Load it after its first deadline.")
    transfers = sorted(fetch(f"{BASE_URL}/entry/{team_id}/transfers/"), key=lambda t: t["time"])
    played = {}
    for c in history["chips"]:
        played.setdefault(c["name"], []).append(c["event"])
    fh_weeks = set(played.get(FPL_NAMES["fh"], []))
    chip_weeks = fh_weeks | set(played.get(FPL_NAMES["wc"], []))

    first_gw = history["current"][0]["event"]
    first = fetch(f"{BASE_URL}/entry/{team_id}/event/{first_gw}/picks/")
    squad = {p["element"]: elements[p["element"]]["now_cost"] - elements[p["element"]]["cost_change_start"] for p in first["picks"]}
    bank = START_BUDGET - sum(squad.values())
    if first["entry_history"]["bank"] != bank:
        bank = first["entry_history"]["bank"]
        squad, exact = first_prices(squad, first_gw, bank, elements, fetch)
        if not exact:
            warnings.append("Prices had moved before your first squad was picked, so what you paid for those players is estimated: "
                            "some selling prices may be about £0.1m out.")

    counts, pending = {}, 0
    last_gw = history["current"][-1]["event"]
    for t in transfers:
        if t["event"] in fh_weeks:
            continue
        if t["event"] == next_gw:
            pending += 1
        elif t["event"] > last_gw:
            raise TeamError(f"A transfer for GW{t['event']} is after the next gameweek GW{next_gw}.")
        counts[t["event"]] = counts.get(t["event"], 0) + 1
        bank += t["element_out_cost"] - t["element_in_cost"]
        squad.pop(t["element_out"])
        squad[t["element_in"]] = t["element_in_cost"]
    pending_cost = sum(t["element_out_cost"] - t["element_in_cost"] for t in transfers if t["event"] == next_gw)

    # FPL's own figures after the latest finished gameweek (a Free Hit week shows the temporary squad: skip that check)
    if last_gw not in fh_weeks:
        latest = fetch(f"{BASE_URL}/entry/{team_id}/event/{last_gw}/picks/")
        held = set(squad)  # undo the next gameweek's transfers to compare with the latest picks
        for t in reversed([t for t in transfers if t["event"] == next_gw]):
            held.discard(t["element_in"])
            held.add(t["element_out"])
        if held != {p["element"] for p in latest["picks"]}:
            raise TeamError(f"Rebuilt squad differs from FPL's GW{last_gw} picks. FPL may be updating; try again later.")
        if bank - pending_cost != latest["entry_history"]["bank"]:
            warnings.append(f"The rebuilt bank didn't match FPL's GW{last_gw} bank, so FPL's is used. Check the bank below.")
            bank = latest["entry_history"]["bank"] + pending_cost
    if len(squad) != SQUAD_SIZE:
        raise TeamError(f"Rebuilt squad has {len(squad)} players.")

    picks = [{"element": pid, "purchase_price": bought, "selling_price": selling_price(bought, elements[pid]["now_cost"]),
              "element_type": elements[pid]["element_type"]} for pid, bought in squad.items()]
    picks.sort(key=lambda p: (p["element_type"], -p["selling_price"]))
    return {"picks": picks, "chips": chip_instances(static, played),
            "transfers": {"bank": bank, "limit": free_transfers(counts, first_gw, next_gw, chip_weeks,
                                                                  {h["event"]: h["event_transfers_cost"] for h in history["current"]}, warnings), "made": pending},
            "team_id": int(team_id), "warnings": warnings}


def apply_changes(team, changes, static):
    """The team after what FPL hides until the deadline, as the user enters it on the Solver page.

    Args:
        team: A team from team_from_id.
        changes: {"moves": [{"out": id, "in": id}] made since the last deadline, "bank": the real bank in tenths or
            None, "chip": a chips.CHIPS key or None}. Free transfers are always worked out, never entered.
        static: bootstrap-static, for prices, positions and clubs.

    Returns:
        A new team dict. Each move sells at the selling price and buys at today's price.

    Raises:
        TeamError: A change that can't be right; the message says what to do.
    """
    elements = {e["id"]: e for e in static["elements"]}
    moves, bank, chip = (changes.get(k) for k in ("moves", "bank", "chip"))
    moves = moves or []
    if chip is not None and chip not in CHIPS:
        raise TeamError(f"Unknown chip {chip}.")
    if chip == "fh" and moves:
        raise TeamError("Leave your transfers out when you've played a Free Hit: your old squad comes back next week, "
                        "and the plan picks the Free Hit squad itself.")
    if bank is not None and (type(bank) is not int or bank < 0):
        raise TeamError("The bank must be £0.0m or more.")
    picks = {p["element"]: p for p in team["picks"]}
    money = team["transfers"]["bank"]
    for move in moves:
        out, into = move.get("out"), move.get("in")
        if out not in elements or into not in elements:
            raise TeamError("Each transfer needs a player out and a player in.")
        sold, bought = elements[out], elements[into]
        if out not in picks:
            raise TeamError(f"{sold['web_name']} isn't in your squad, so can't be transferred out.")
        if into in picks:
            raise TeamError(f"{bought['web_name']} is already in your squad.")
        if sold["element_type"] != bought["element_type"]:
            raise TeamError(f"{sold['web_name']} and {bought['web_name']} play in different positions.")
        cost = bought["now_cost"]
        money += picks.pop(out)["selling_price"] - cost
        picks[into] = {"element": into, "purchase_price": cost, "selling_price": cost, "element_type": bought["element_type"]}
    for move in moves:
        club = elements[move["in"]]["team"]
        if move["in"] in picks and sum(elements[p]["team"] == club for p in picks) > MAX_PER_CLUB:
            raise TeamError(f"These transfers leave more than {MAX_PER_CLUB} players from {elements[move['in']]['web_name']}'s club.")
    if bank is None and money < 0:
        raise TeamError(f"These transfers leave the bank at -£{-money / 10:.1f}m at today's prices. If prices have moved since "
                        "you made them, enter your real bank too.")
    transfers = team["transfers"]
    return {**team, "picks": sorted(picks.values(), key=lambda p: (p["element_type"], -p["selling_price"])),
            "transfers": {"bank": money if bank is None else bank, "limit": transfers["limit"],
                          "made": transfers["made"] + len(moves)}}


def chip_weeks(team, static, gws):
    """Weeks in gws each chip may be fixed in for this team (chips.validate's rules, per chip on its own)."""
    from fpl_model.optimizer.chips import validate
    out = {}
    for chip in CHIPS:
        weeks = []
        for gw in gws:
            try:
                validate({chip: gw}, gws, static, team)
                weeks.append(gw)
            except ValueError:
                pass
        out[chip] = weeks
    return out
