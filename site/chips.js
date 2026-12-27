// Which weeks a chip can be played in, for the Planner page: FPL's rules, as fpl_model/optimizer/chips.py applies them to
// the Solver's chip weeks. No page or network code, so node can test it (fpl_model/site_export/test_planner_chips.py).
"use strict";

const Chips = (() => {
  const LABELS = { wc: "Wildcard", fh: "Free Hit", bb: "Bench Boost", tc: "Triple Captain" };
  const FPL_NAMES = { wc: "wildcard", fh: "freehit", bb: "bboost", tc: "3xc" };

  // owned: the team's chips as FPL lists them, one entry for each half of the season.
  const covering = (owned, chip, gw) => owned.find((c) => c.name === FPL_NAMES[chip] && c.start_event <= gw && gw <= c.stop_event);

  // Whether the same chip can't be played in both weeks: there is one for each half, and two Free Hits can't be in a row.
  const clash = (owned, chip, a, b) => covering(owned, chip, a) === covering(owned, chip, b) || (chip === "fh" && Math.abs(a - b) === 1);

  // What the chip's button does in a gameweek. planned: [{gw, chip}], every week shown. played: the gameweek whose chip
  // is already played, so fixed, or null.
  // on: played or planned here. can: it can be switched. from: the weeks it leaves if it is switched on here. why: the
  // reason it can't be switched, or null.
  function status(owned, chip, gw, planned, played = null) {
    const on = planned.some((w) => w.gw === gw && w.chip === chip);
    const answer = (why, from = []) => ({ on, can: why === null, from, why });
    if (gw === played) return answer(on ? "played" : "");
    if (on) return answer(null);
    const own = covering(owned, chip, gw);
    if (!own || (chip === "fh" && gw === 1)) return answer("not available");
    const used = own.played_by_entry || [];
    if (used.length || own.status_for_entry !== "available") return answer(used.length ? `used GW${used[0]}` : "used");
    const before = owned.filter((c) => c.name === FPL_NAMES[chip]).flatMap((c) => c.played_by_entry || []);
    if (chip === "fh" && before.includes(gw - 1)) return answer(`used GW${gw - 1}`);
    const from = planned.filter((w) => w.chip === chip && clash(owned, chip, w.gw, gw)).map((w) => w.gw);
    return from.includes(played) ? answer(`used GW${played}`) : answer(null, from);
  }

  return { LABELS, clash, status };
})();
if (typeof module !== "undefined") module.exports = Chips;
