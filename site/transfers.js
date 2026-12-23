// The squad, bank and free transfers week by week for a list of transfers, for the Planner page: FPL's rules, as
// fpl_model/optimizer/replay_plans.py applies them to the solver's plans. No page or network code, so node can test it
// (fpl_model/site_export/test_planner_transfers.py).
"use strict";

const Transfers = (() => {
  const MAX_FREE_TRANSFERS = 5, HIT = 4, MAX_PER_CLUB = 3;
  const tenths = (money) => Math.round(money * 10);  // whole tenths of £1m, so sums stay exact
  const free = (chip) => chip === "wc" || chip === "fh";

  // Free transfers in the week after one with `made` transfers. A Wildcard or Free Hit week changes nothing.
  const nextFree = (fts, made, chip) => (free(chip) ? fts : Math.min(MAX_FREE_TRANSFERS, Math.max(1, fts - made + 1)));

  // The transfers that turn one squad into another, each between two players of the same position.
  function pairs(from, to, posOf) {
    const coming = to.filter((id) => !from.includes(id));
    return from.filter((id) => !to.includes(id)).map((out) => {
      const at = coming.findIndex((id) => posOf(id) === posOf(out));
      return { out, in: at < 0 ? null : coming.splice(at, 1)[0] };
    });
  }

  // A week's transfers after the user changes them; `in` is null until a replacement is chosen. Taking out a player
  // bought that same week reopens the transfer that brought him in.
  function takeOut(moves, id) {
    if (moves.some((m) => m.in === id)) return moves.map((m) => (m.in === id ? { ...m, in: null } : m));
    return moves.some((m) => m.out === id) ? moves : [...moves, { out: id, in: null }];
  }
  // A player sold that same week who comes back was never sold: whoever replaced him replaces `out` instead.
  function bringIn(moves, out, id) {
    const back = moves.find((m) => m.out === id);
    if (!back) return moves.map((m) => (m.out === out ? { out, in: id } : m));
    return moves.filter((m) => m !== back).map((m) => (m.out === out ? { out, in: back.in } : m));
  }
  const undo = (moves, out) => moves.filter((m) => m.out !== out);

  // start: {held: Map of player id to his selling price, bank, fts}, money in tenths.
  // weeks: [{gw, chip, moves}], or `target` in place of moves in a Free Hit week: the squad wanted that week only.
  // info(id): {pos, team, now}.
  // Each week's result: the squad that plays (a player taken out stays in it until he is replaced), what each of them
  // sells for, the bank after the
  // transfers, free transfers before them, the transfers made, still open and not possible, and any clubs over the limit.
  function run(start, weeks, info) {
    let { held, bank, fts } = start;
    return weeks.map(({ chip, moves, target, open: opened = [] }) => {
      const list = target ? [...pairs([...held.keys()], target, (id) => info(id).pos), ...opened.map((out) => ({ out, in: null }))] : moves;
      const squad = new Map(held), made = [], open = [], skipped = [];
      let money = bank;
      for (const move of list) {
        if (!squad.has(move.out) || (move.in !== null && squad.has(move.in))) { skipped.push(move); continue; }
        money += squad.get(move.out);
        if (move.in === null) { open.push(move.out); continue; }
        const cost = tenths(info(move.in).now);
        money -= cost;
        squad.delete(move.out);
        squad.set(move.in, cost);  // sells at the price just paid
        made.push(move);
      }
      const clubs = {};
      for (const id of squad.keys()) if (!open.includes(id)) clubs[info(id).team] = (clubs[info(id).team] || 0) + 1;
      const week = {
        squad: [...squad.keys()], worth: squad, bank: money, fts, made, open, skipped,
        hits: free(chip) ? 0 : Math.max(0, made.length - fts),
        crowded: Object.entries(clubs).filter(([, n]) => n > MAX_PER_CLUB).map(([team, count]) => ({ team, count })),
      };
      fts = nextFree(fts, made.length, chip);
      if (chip !== "fh") {
        held = squad;
        bank = money - open.reduce((sum, id) => sum + squad.get(id), 0);  // not sold until replaced
      }
      return week;
    });
  }

  return { HIT, MAX_PER_CLUB, tenths, pairs, takeOut, bringIn, undo, run };
})();
if (typeof module !== "undefined") module.exports = Transfers;
