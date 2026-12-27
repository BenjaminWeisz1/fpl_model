// The best team from a squad of fifteen and the substitutions it allows, for the Planner page. No page or network code, so node can test it
// (fpl_model/site_export/test_planner_lineup.py).
"use strict";

const Lineup = (() => {
  // squad: [{id, pos}]; points(id) is a player's projection that week. chip: "bb", "tc" or nothing.
  // The highest-scoring legal eleven, its best player captain and second best vice, and the bench: the goalkeeper,
  // then the others by points. Points count the captain twice (three times on a Triple Captain),
  // and the bench too on a Bench Boost.
  function best(squad, points, chip) {
    const byPoints = (a, b) => points(b) - points(a);
    const at = Object.fromEntries([..."GDMF"].map((pos) => [pos, squad.filter((p) => p.pos === pos).map((p) => p.id).sort(byPoints)]));
    const total = (ids) => ids.reduce((sum, id) => sum + points(id), 0);
    let eleven = null;
    for (let d = 3; d <= 5; d++) {
      for (let m = 2; m <= 5; m++) {
        const f = 10 - d - m;
        if (f < 1 || f > 3 || at.D.length < d || at.M.length < m || at.F.length < f) continue;
        const ids = [at.G[0], ...at.D.slice(0, d), ...at.M.slice(0, m), ...at.F.slice(0, f)];
        if (!eleven || total(ids) > total(eleven)) eleven = ids;
      }
    }
    const lineup = eleven;
    const [captain, vice] = [...lineup].sort(byPoints);
    const rest = squad.map((p) => p.id).filter((id) => !lineup.includes(id));
    const bench = [...rest.filter((id) => at.G.includes(id)), ...rest.filter((id) => !at.G.includes(id)).sort(byPoints)];
    return { lineup, bench, captain, vice, xp: total(lineup) + (chip === "bb" ? total(bench) : 0) + points(captain) * (chip === "tc" ? 2 : 1) };
  }

  const LIMITS = { G: [1, 1], D: [3, 5], M: [2, 5], F: [1, 3] };  // starters allowed per position

  // Who a player can swap places with, as on FPL's own page. A starter: the bench players who leave a legal eleven.
  // A bench player: the starters likewise, plus the other bench outfielders, which changes the bench order.
  function partners({ lineup, bench }, id, posOf) {
    const starts = lineup.includes(id);
    const legal = (off, on) => Object.entries(LIMITS).every(([pos, [low, high]]) => {
      const n = lineup.filter((x) => posOf(x) === pos).length - (posOf(off) === pos) + (posOf(on) === pos);
      return n >= low && n <= high;
    });
    if (starts) return bench.filter((x) => legal(id, x));
    const order = posOf(id) === "G" ? [] : bench.filter((x) => x !== id && posOf(x) !== "G");
    return [...lineup.filter((x) => legal(x, id)), ...order];
  }

  // Two players trade places: a starter dropped takes the substitute's place on the bench.
  function swap({ lineup, bench }, a, b) {
    const trade = (ids) => ids.map((id) => (id === a ? b : id === b ? a : id));
    return { lineup: trade(lineup), bench: trade(bench) };
  }

  // The armbands after substitutions: captain and vice keep them while they start. A dropped captain's goes to the
  // vice, and an armband left over to the starter with the most points.
  function armbands(lineup, captain, vice, points) {
    const order = [captain, vice, ...[...lineup].sort((a, b) => points(b) - points(a))].filter((id) => lineup.includes(id));
    const [first, second] = new Set(order);
    return { captain: first, vice: second };
  }

  // The armbands after the user gives one to a starter. Choosing the other armband's holder swaps the two.
  function giveArmband({ captain, vice }, id, which) {
    if (which === "captain") return { captain: id, vice: id === vice ? captain : vice };
    return { captain: id === captain ? vice : captain, vice: id };
  }

  // A line-up the user chose, after transfers: each newcomer takes the place of a player of his position who left.
  function fit({ lineup, bench }, squad, posOf) {
    const coming = squad.filter((id) => !lineup.includes(id) && !bench.includes(id));
    const place = (id) => (squad.includes(id) ? id : coming.splice(coming.findIndex((x) => posOf(x) === posOf(id)), 1)[0]);
    return { lineup: lineup.map(place), bench: bench.map(place) };
  }

  return { best, partners, swap, armbands, giveArmband, fit };
})();
if (typeof module !== "undefined") module.exports = Lineup;
