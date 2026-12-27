// Planner page: the team week by week on a pitch, either the loaded squad without transfers (every projected week) or a
// plan from the Solver page. solver.js owns the squad and the plans and hands them over through window.Planner; loading
// a team here goes through window.SolverLink, so both pages always hold the same squad.
// A plan keeps the solver's own line-up, bench, captain and vice; otherwise lineup.js picks them. In each view the user
// can change any week: transfers, which carry into the later weeks (transfers.js works out the squad, bank and free
// transfers), chips (chips.js says which weeks each can go in), and substitutions and armbands, for that week only.
"use strict";

window.Planner = (function () {
  const $ = (id) => document.getElementById(id);
  const PLANS_KEY = "planner.plans", TEAM_KEY = "solver.id";  // solver.js saves the team ID
  const POSITION = { G: "goalkeeper", D: "defender", M: "midfielder", F: "forward" };
  const SLOT = { G: "GK", D: "DEF", M: "MID", F: "FWD" };
  const LINES = `<svg class="pl-lines" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">` +
    `<path d="M3 100V2H97V100M27 2V21H73V2M39 2V9H61V2M43 21Q50 26 57 21M3 97H97"/></svg>`;

  const SWAP = `<svg viewBox="0 0 24 24" aria-hidden="true"><path class="on" d="M8 19V6M4 10l4-4 4 4"/><path class="off" d="M16 5v13M12 14l4 4 4-4"/></svg>`;

  let data = null;     // {rounds, made, byId, byName, fixtures, deadlines, scale}
  let team = null;     // /api/solver/team result
  let plans = [];      // {plan, team, changes, chips, played}, in the order they were made; chips and played as in chipsOf
  let teamChanges = {};  // the user's changes to "My team"; each plan has its own. By gameweek, any of: {lineup, bench,
                         // captain, vice}, the armbands only if chosen by hand; {moves}, that week's transfers in place
                         // of the plan's, or in a Free Hit week {target, open} (transfers.js); {chip}, null for none.
                         // A Free Hit squad stays when the chip is
                         // taken off, for when the user switches it back
  let players = new Map();  // every player who can be bought: id -> {id, name, team, pos, now}
  let swapping = null; // the player being substituted
  let view = "team";   // "team", or a plan's number from 0
  let gameweek = null; // the week shown, kept when the view changes
  let gws = null;      // the weeks the solver can plan: from the next deadline on
  let asked = false;   // a saved team has been loaded (or tried) since the page opened

  const read = () => Promise.all([fetchJson("data/projections.json"), fetchJson("data/teams.json"), deadlinesLoaded])
    .then(([projections, teams, deadlines]) => {
      const points = projections.players.flatMap((p) => p.points);
      data = {
        rounds: projections.meta.rounds, made: projections.meta.generated_utc, deadlines,
        byId: new Map(projections.players.filter((p) => p.id).map((p) => [p.id, p])),
        byName: new Map(projections.players.map((p) => [`${p.name}|${p.team}`, p])),  // data exported before it had ids
        fixtures: new Map(teams.fixtures.map((t) => [t.team, t.weeks])),
        scale: Heatmap.scale(points),  // Projections' colours
      };
      addPlayers(projections.players.filter((p) => p.id).map((p) => ({ ...p, now: p.price })));
      addPlayers(offered);
    });
  const loading = read();

  // Projections cover everyone who can be bought; the solver's list adds today's prices and FPL's own names.
  let offered = [];
  function addPlayers(list) {
    for (const { id, name, team: club, pos, now } of list) if (projection({ id, name, team: club })) players.set(id, { id, name, team: club, pos, now });
  }

  // ── What to draw ──────────────────────────────────────────────────────────
  const projection = (p) => data.byId.get(p.id) || data.byName.get(`${p.name}|${p.team}`);

  // A view before the user's changes: the squad it starts from, and each week as first planned.
  function teamStart() {
    const own = new Map(team.squad.map((p) => [p.id, p]));
    const weeks = (gws || data.rounds).filter((gw) => data.rounds.includes(gw)).map((gw, i) => {
      const chip = i === 0 ? team.chip : null;  // one already played this week
      const j = data.rounds.indexOf(gw);
      const points = (id) => (projection(own.get(id)) || { points: [] }).points[j] || 0;
      return { gw, chip, moves: [], ...Lineup.best(team.squad, points, chip) };
    });
    return { weeks, own, held: new Map(team.squad.map((p) => [p.id, Transfers.tenths(p.sell)])), bank: Transfers.tenths(team.bank), fts: team.fts };
  }

  function planStart({ plan }) {
    const own = new Map(Object.entries(plan.players).map(([id, p]) => [Number(id), { id: Number(id), ...p }]));
    const pos = (id) => own.get(id).pos;
    // On a Bench Boost the solver puts all fifteen in the line-up; the page still shows an eleven and a bench.
    const placed = (w, i) => (w.bench.length ? w : Lineup.best(w.lineup.map((id) => own.get(id)), (id) => own.get(id).points[i], w.chip));
    const weeks = plan.weeks.map((w, i) => ({
      gw: w.gw, chip: w.chip, lineup: placed(w, i).lineup, bench: placed(w, i).bench, captain: w.captain, vice: w.vice, xp: w.xp,
      ...(w.chip === "fh" ? { target: w.playing } : { moves: Transfers.pairs(w.out, w.in, pos) }),
    }));
    return { weeks, own, held: new Map(plan.opening.squad.map((id) => [id, Transfers.tenths(own.get(id).sell)])),
      bank: Transfers.tenths(plan.opening.bank), fts: plan.weeks[0].fts };
  }

  // Each week of a view with the user's changes. `chosen` is its points before them, where anything differs.
  function weeksOf(which) {
    const start = which === "team" ? teamStart() : planStart(plans[which]), changes = changesOf(which);
    const info = (id) => start.own.get(id) || players.get(id);
    const pos = (id) => info(id).pos;
    const before = Transfers.run(start, start.weeks, info);
    const planned = start.weeks.map((w) => {
      const mine = changes[w.gw] || {};
      const chip = mine.chip === undefined ? w.chip : mine.chip, moves = mine.moves || w.moves || [];
      if (chip !== "fh") return { chip, moves };
      return { chip, ...(mine.target ? { target: mine.target, open: mine.open } : w.target ? { target: w.target } : { moves }) };
    });
    return Transfers.run(start, planned, info).map((result, i) => {
      const first = start.weeks[i], j = data.rounds.indexOf(first.gw), mine = changes[first.gw] || {}, { chip } = planned[i];
      const points = (id) => {
        const p = info(id);
        return p.points ? p.points[i] : (projection(p) || { points: [] }).points[j] || 0;
      };
      const same = result.squad.length === first.lineup.length + first.bench.length &&
        [...first.lineup, ...first.bench].every((id) => result.squad.includes(id));
      const auto = same ? first : Lineup.best(result.squad.map(info), points, chip);
      const picked = mine.lineup ? Lineup.fit(mine, result.squad, pos) : auto;
      // A player taken out scores nothing, and an armband he held passes on, until he is replaced.
      const here = (id) => !result.open.includes(id), starts = picked.lineup.filter(here);
      const counts = chip === "bb" ? [...starts, ...picked.bench.filter(here)] : starts;
      const bands = Lineup.armbands(starts, mine.captain || auto.captain, mine.vice || auto.vice, points);
      const score = counts.reduce((sum, id) => sum + points(id), 0) + points(bands.captain) * (chip === "tc" ? 2 : 1);
      const edited = Object.keys(mine).some((key) => chip === "fh" || !["target", "open"].includes(key));
      const touched = edited || !same || result.open.length || result.hits !== before[i].hits;
      return {
        gw: first.gw, chip, edited, ...result, bank: result.bank / 10, lineup: picked.lineup, bench: picked.bench, ...bands, auto,
        xp: touched ? score - Transfers.HIT * result.hits : first.xp, chosen: touched ? first.xp : undefined,
        player: (id) => ({ ...info(id), points: points(id) }),
        planned: { moves: first.moves || [], target: first.target, chip: first.chip || null },
        given: chip === "fh" && first.chip === "fh",  // a Free Hit squad from the plan, or one already played
      };
    });
  }

  const changesOf = (which) => (which === "team" ? teamChanges : plans[which].changes);
  const weeks = () => weeksOf(view);
  const current = () => weeks().find((w) => w.gw === gameweek);
  // The chips a view can play: FPL's list, and the gameweek whose chip is already played.
  function chipsOf(which) {
    const { chips, played } = which === "team" ? { chips: team.team.chips, played: team.chip } : plans[which];
    return { owned: chips || [], played: played ? weeksOf(which)[0].gw : null };
  }
  const total = (which) => weeksOf(which).reduce((sum, w) => sum + w.xp, 0);

  // ── Drawing ───────────────────────────────────────────────────────────────
  // options: while a player is being substituted, who he can swap with; otherwise null.
  function card(id, week, slot, options) {
    const p = week.player(id), j = data.rounds.indexOf(week.gw);
    const games = (data.fixtures.get(p.team) || [])[j] || [];
    if (week.open.includes(id)) {
      return `<div class="pl-card gone${options ? " faded" : incoming !== null ? buyState(week, id) : ""}"><button type="button" class="pl-main" data-replace="${id}" data-id="${id}" ` +
        `aria-label="${esc(p.name)} taken out: choose a replacement" ${options || (incoming !== null && buyState(week, id) === " faded") ? "disabled" : ""}>` + (slot ? `<span class="pl-slot">${slot}</span>` : "") +
        `<span class="pl-shirt">${Kits.svg(p.team, p.pos)}<b class="pl-plus">+</b></span><span class="pl-box"><span class="pl-name">${esc(p.name)}</span>` +
        `<span class="pl-value"><b>Replace</b></span></span></button>` +
        `<button type="button" class="pl-restore" data-undo="${id}" aria-label="Restore ${esc(p.name)}" ${options ? "disabled" : ""}>Restore</button></div>`;
    }
    const more = projection(p);
    const minutes = more && more.minutes[j] !== null ? Math.round(more.minutes[j]) : 0;
    const mark = id === week.captain ? (week.chip === "tc" ? "TC" : "C") : id === week.vice ? "V" : "";
    const games_text = games.map((g) => `${g.opp} (${g.venue})${g.p ? ` ${Math.max(1, Math.round(g.p * 100))}%` : ""}`);
    const arrived = !week.given && week.made.some((m) => m.in === id);
    const role = { C: "captain", TC: "triple captain", V: "vice-captain" }[mark];
    const spoken = [p.name, `${p.team} ${POSITION[p.pos]}`, role, slot && "on the bench", arrived && "bought this week",
      `${p.points.toFixed(1)} points`, games_text.join(" and ") || "no fixture", `${minutes} expected minutes`].filter(Boolean).join(", ");
    const state = incoming !== null ? buyState(week, id) : !options ? (sideList() && id === leaving ? " leaving" : "") : id === swapping ? " leaving" : options.includes(id) ? " option" : " faded";
    const action = !state || swapping === null ? "" : id === swapping ? "Cancel substituting " : `Swap ${week.player(swapping).name} with `;
    return `<div class="pl-card${state || (arrived ? " new" : "")}"><button type="button" class="pl-main" data-id="${id}" ` +
      `aria-label="${esc(action + spoken)}" ${state === " faded" ? "disabled" : ""} ` +
      `data-tip="${minutes} expected minutes · £${money(p.now)}">` + (slot ? `<span class="pl-slot">${slot}</span>` : "") +
      `<span class="pl-shirt">${Kits.svg(p.team, p.pos)}${mark ? `<b class="pl-badge${mark === "V" ? " vice" : ""}">${mark}</b>` : ""}</span>` +
      `<span class="pl-box"><span class="pl-name">${esc(p.name)}</span>` +
      `<span class="pl-value" style="background:${Heatmap.colour(p.points, data.scale)}"><b>${games.length ? p.points.toFixed(1) : "–"}</b>` +
      (games_text.length ? games_text : ["No fixture"]).map((g) => `<span>${g}</span>`).join("") + `</span></span></button>` +
      `<button type="button" class="pl-swap${slot ? " low" : ""}" data-swap="${id}" ${state === " faded" ? "disabled" : ""} ` +
        `aria-label="${state === " leaving" ? "Cancel substituting" : "Substitute"} ${esc(p.name)}">${SWAP}</button></div>`;
  }

  // While a player to buy is chosen: who can leave for him. Going over budget is allowed, but not highlighted.
  function buyState(week, id) {
    const p = players.get(incoming);
    if (week.player(id).pos !== p.pos) return " faded";
    return Transfers.tenths(p.now) <= budget(week, id) ? " option" : "";
  }
  // What can be spent on a player's replacement, in tenths. One already taken out is in the bank.
  const budget = (week, id) => Transfers.tenths(week.bank) + (week.open.includes(id) ? 0 : week.worth.get(id));

  const row = (cards) => `<div class="pl-row${cards.length > 4 ? " five" : ""}">${cards.join("")}</div>`;

  const gained = (week) => week.xp.toFixed(1) - week.chosen.toFixed(1);  // as shown, so the weeks add up
  const signed = (n) => `${n <= -0.05 ? "−" : n >= 0.05 ? "+" : "±"}${Math.abs(n).toFixed(1)}`;
  const money = (millions) => `${millions.toFixed(1)}m`;

  function movesText(week) {
    const name = (id) => esc(week.player(id).name);
    const undo = (out) => `<button type="button" class="pl-undo" data-undo="${out}" aria-label="Undo: restore ${name(out)}" title="Restore ${name(out)}">×</button>`;
    const open = week.open.map((out) => `<span class="pl-move"><span class="down">${name(out)}</span> → ` +
      `<button type="button" class="link" data-replace="${out}">choose a player</button>${undo(out)}</span>`).join("");
    if (week.given) {
      return `<span class="label">${view === "team" ? "FPL hides Free Hit squads until the deadline, so this starts from your usual squad."
        : "Free Hit: this squad plays this week only, then yours returns."}</span>${open}`;
    }
    return week.made.map((m) => `<span class="pl-move"><span class="down">${name(m.out)}</span> → <b class="up">${name(m.in)}</b>${undo(m.out)}</span>`).join("") +
      open + (week.hits ? `<span class="s-hit">hit −${week.hits * Transfers.HIT}</span>` : "") || `<span class="label">No transfers this week</span>`;
  }

  // What stops the week being a team FPL would accept, and planned transfers an earlier change made impossible.
  function problems(week) {
    const name = (id) => esc(week.player(id).name);
    return [
      ...(week.bank < 0 ? [`<b>£${money(-week.bank)} over budget.</b>`] : []),
      ...week.crowded.map(({ team: club, count }) => `<b>${count} players from ${esc(club)}:</b> FPL allows ${Transfers.MAX_PER_CLUB}.`),
      ...(week.open.length ? [`<b>Choose a replacement for ${week.open.map(name).join(" and ")}.</b>`] : []),
      ...week.skipped.map((m) => (m.in === null ? `<b>${name(m.out)}</b> isn't in the team this week.`
        : `<b>${name(m.out)} → ${name(m.in)} can't be made:</b> ${week.squad.includes(m.out) ? `${name(m.in)} is already in the team` : `${name(m.out)} isn't in the team`} this week.`)),
    ];
  }

  function drawChips(week, shown) {
    const { owned, played } = chipsOf(view);
    $("pl-chips").hidden = !owned.length;
    $("pl-chips").innerHTML = Object.entries(Chips.LABELS).map(([chip, name]) => {
      const { on, can, from, why } = Chips.status(owned, chip, week.gw, shown, played);
      const note = why || from.map((gw) => `GW${gw}`).join(", ");
      const does = can && from.length ? ` title="Move to GW${week.gw}"` : "";
      return `<button type="button" class="chip${on ? " on" : ""}" data-chip="${chip}" aria-pressed="${on}"${does} ${can ? "" : "disabled"}>` +
        `${name}${note ? ` <small>${note}</small>` : ""}</button>`;
    }).join("");
  }

  function draw() {
    hideTip();
    if (view !== "team" && !plans[view]) view = "team";
    if (view === "team" && !team && plans.length) view = 0;
    const ready = Boolean(data && (team || plans.length));
    $("pl-board").hidden = !ready;
    $("pl-load-card").hidden = Boolean(team) && $("pl-load-card").dataset.open !== "1";
    if (!ready) return;

    const shown = weeks();
    const at = Math.max(0, shown.findIndex((w) => w.gw === gameweek));
    const week = shown[at];
    gameweek = week.gw;
    const whose = view === "team" ? team.team.team_id : plans[view].team;
    $("pl-team").innerHTML = (whose ? `FPL team ${esc(whose)} ` : "") + (team ? `<button type="button" class="link" id="pl-change">change team</button>` : "");
    $("pl-views").innerHTML = [...(team ? [["team", "My team"]] : []),
      ...plans.map((p, k) => [k, `Plan ${k + 1} (${total(k).toFixed(1)} pts)`])]
      .map(([key, text]) => `<button type="button" class="chip${key === view ? " on" : ""}" data-view="${key}" aria-pressed="${key === view}">${text}</button>`).join("");

    $("pl-gw").innerHTML = `Gameweek ${week.gw}${week.chip ? ` <span class="s-chip-tag">${Chips.LABELS[week.chip]}</span>` : ""}`;
    const deadline = data.deadlines[week.gw];
    $("pl-deadline").textContent = deadline ? `Deadline ${new Date(deadline).toLocaleString(undefined,
      { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}` : "";
    $("pl-prev").disabled = at === 0;
    $("pl-next").disabled = at === shown.length - 1;
    $("pl-weeks").innerHTML = shown.map((w) => `<button type="button" data-gw="${w.gw}" class="${w === week ? "on" : ""}${problems(w).length ? " bad" : w.made.length ? " moves" : ""}" ` +
      `aria-label="Gameweek ${w.gw}${w.made.length ? ", with transfers" : ""}${problems(w).length ? ", needs attention" : ""}" ${w === week ? 'aria-current="true"' : ""}>${w.gw}</button>`).join("");
    drawChips(week, shown);
    const free = week.chip === "wc" || week.chip === "fh";
    const change = week.chosen === undefined ? "" : gained(week);
    $("pl-stats").innerHTML = [
      [week.xp.toFixed(1), "Predicted points", change !== "" ? `${signed(change)} after changes`
        : week.hits ? "after the hit" : ""],
      [week.fts, "Free transfers", week.made.length && !free ? `${week.made.length} made` : free ? "unlimited this week" : ""],
      [`${week.bank < 0 ? "−" : ""}£${money(Math.abs(week.bank))}`, "In the bank", week.chip === "fh" ? "this week only" : week.made.length || week.open.length ? "after transfers" : ""],
    ].map(([value, name, sub]) => `<div><b>${value}</b><span>${name}</span>${sub ? `<span>${sub}</span>` : ""}</div>`).join("");
    $("pl-moves").innerHTML = movesText(week);
    const wrong = problems(week);
    $("pl-problems").hidden = !wrong.length;
    $("pl-problems").innerHTML = wrong.map((text) => `<p>${text}</p>`).join("");

    const points = (id) => week.player(id).points;
    if (![...week.lineup, ...week.bench].includes(swapping)) swapping = null;
    if (swapping !== null) leaving = incoming = null;
    if (sideList() && !week.squad.includes(leaving)) leaving = null;
    if (week.squad.includes(incoming)) incoming = null;
    const options = swapping === null ? null : Lineup.partners(week, swapping, (id) => week.player(id).pos).filter((id) => !week.open.includes(id));
    $("pl-pitch").innerHTML = LINES + [..."GDMF"].map((pos) => row(week.lineup.filter((id) => week.player(id).pos === pos)
      .sort((a, b) => points(b) - points(a)).map((id) => card(id, week, "", options)))).join("");
    let place = 0;
    const boost = week.chip === "bb", extra = week.bench.reduce((sum, id) => sum + (week.open.includes(id) ? 0 : points(id)), 0);
    $("pl-bench").classList.toggle("boost", boost);
    $("pl-bench").innerHTML = (boost ? `<div class="pl-boost"><b>${Chips.LABELS.bb}</b><span>+${extra.toFixed(1)} points</span></div>` : "") +
      row(week.bench.map((id) => { const { pos } = week.player(id); return card(id, week, pos === "G" ? SLOT.G : `${++place}. ${SLOT[pos]}`, options); }));
    $("pl-hint").innerHTML = incoming !== null
      ? `<b>Buy ${esc(players.get(incoming).name)}:</b> choose who leaves. <button type="button" class="link" data-cancel>cancel</button>` : options
      ? (options.length ? `<b>Swap ${esc(week.player(swapping).name)}:</b> choose a highlighted player. ` : `<b>No one can swap with ${esc(week.player(swapping).name)}.</b> `) +
        `<button type="button" class="link" data-cancel>cancel</button>`
      : `Tap a player to transfer them out, make them captain or see their minutes and price, or the arrows on a shirt to substitute.`;
    if (sideList()) drawMarket();

    const edited = shown.filter((w) => w.edited);
    $("pl-changes").hidden = !edited.length;
    const gain = shown.reduce((sum, w) => sum + (w.chosen === undefined ? 0 : gained(w)), 0);
    $("pl-sum").innerHTML = `Your changes: <b>${signed(gain)} points</b> over GW${shown[0].gw}–${shown[shown.length - 1].gw}`;
    $("pl-reset").hidden = !edited.includes(week);
    $("pl-reset-all").hidden = !edited.some((w) => w !== week);
  }

  // ── The user's changes ────────────────────────────────────────────────────
  // Adds to this week's changes, keeping only what differs from the plan.
  function change(update) {
    const now = { ...changesOf(view)[gameweek], ...update }, { auto } = current();
    if (now.lineup && now.bench.join() === auto.bench.join() && auto.lineup.every((id) => now.lineup.includes(id))) { delete now.lineup; delete now.bench; }
    if (now.captain === auto.captain && now.vice === auto.vice) { delete now.captain; delete now.vice; }
    if (Object.keys(now).length) changesOf(view)[gameweek] = now;
    else delete changesOf(view)[gameweek];
    save();
  }

  // Changes this week's transfers: edit takes the list of them and returns the new one.
  function transfer(edit) {
    const week = current(), changes = changesOf(view);
    const before = [...week.made, ...week.open.map((out) => ({ out, in: null }))], after = edit(before);
    const now = { ...changes[gameweek] };
    if (week.chip === "fh") {  // kept as the squad wanted, so it stands whatever changes before it
      const real = week.squad.map((id) => (week.made.find((m) => m.in === id) || { out: id }).out);
      const target = real.map((id) => (after.find((m) => m.out === id && m.in !== null) || { in: id }).in);
      const open = after.filter((m) => m.in === null).map((m) => m.out);
      Object.assign(now, { target, open });
      if (week.planned.target && !open.length && target.every((id) => week.planned.target.includes(id))) { delete now.target; delete now.open; }
      // Back to the week's own transfers, as before the Free Hit was edited.
      const text = (moves) => moves.map((m) => `${m.out}>${m.in}`).sort().join();
      if (!week.planned.target && text(after) === text(now.moves || week.planned.moves)) { delete now.target; delete now.open; }
    } else {
      delete now.moves;
      const text = (moves) => moves.map((m) => `${m.out}>${m.in}`).sort().join();
      if (text(after) !== text(week.planned.moves)) now.moves = after;
    }
    if (Object.keys(now).length) changes[gameweek] = now;
    else delete changes[gameweek];
    swapping = null;
    save();
    draw();
  }

  // Sets a week's chip (null: none), keeping it only where it differs from the plan.
  function setChip(week, chip) {
    const changes = changesOf(view), now = { ...changes[week.gw], chip };
    if (chip === week.planned.chip) delete now.chip;
    if (Object.keys(now).length) changes[week.gw] = now;
    else delete changes[week.gw];
  }

  // Plays a chip in the week shown, or takes it off. It leaves any week that rules this one out.
  function playChip(chip) {
    const shown = weeks(), week = current(), { owned, played } = chipsOf(view);
    const { on, can, from } = Chips.status(owned, chip, gameweek, shown, played);
    if (!can) return;
    for (const w of shown) if (from.includes(w.gw)) setChip(w, null);
    setChip(week, on ? null : chip);
    swapping = leaving = incoming = null;
    save();
    draw();
  }

  // Undoes the week's changes. A chip of the plan's that comes back leaves the week it was moved to.
  function resetWeek() {
    const { chip } = current().planned, { owned } = chipsOf(view);
    delete changesOf(view)[gameweek];
    if (chip) for (const w of weeks()) if (w.gw !== gameweek && w.chip === chip && Chips.clash(owned, chip, w.gw, gameweek)) setChip(w, null);
    swapping = null;
    save();
    draw();
  }

  // A choice in a player's menu.
  function choose({ dataset: { armband, player, sub, out, undo } }) {
    const id = Number(player || sub || out || undo);
    if (out) {
      const bought = current().made.find((m) => m.in === id);
      transfer((moves) => Transfers.takeOut(moves, id));
      openMarket(bought ? bought.out : id);
      return bought ? bought.out : id;
    }
    if (undo) { leaving = incoming = null; transfer((moves) => Transfers.undo(moves, id)); return id; }
    if (sub) swapping = id;
    else change(Lineup.giveArmband(current(), id, armband));
    draw();
    return id;
  }

  // ── Choosing a replacement ────────────────────────────────────────────────
  let leaving = null, order = "total";  // the player being replaced, and how the list is sorted
  let incoming = null, position = "";  // side list only: the player to buy, chosen first, and the position listed
  const market = $("pl-market");

  // The list stands beside the pitch where the window is wide enough; on a phone it is a pop-up.
  const wide = window.matchMedia("(min-width: 900px)");
  const sideList = () => wide.matches;
  function arrange() {
    if (market.open) market.close();
    leaving = incoming = null;
    (sideList() ? $("pl-side") : market).append($("pl-market-body"));
    $("pl-side").hidden = !sideList();
    $("view-planner").classList.toggle("side", sideList());
    draw();
  }

  // One player leaves and another arrives; a player bought this week gives his place to the new one.
  function replace(id, by) {
    const bought = current().made.find((m) => m.in === id);
    leaving = incoming = null;
    transfer((moves) => Transfers.bringIn(Transfers.takeOut(moves, id), bought ? bought.out : id, by));
  }

  function openMarket(id) {
    hideTip();
    leaving = id;
    incoming = null;
    $("pl-market-find").value = "";
    if (sideList()) draw();
    else {
      drawMarket();
      if (!market.open) market.showModal();
    }
    $("pl-market-body").querySelector(".pl-market-list").scrollTop = 0;
  }

  function drawMarket() {
    const week = current(), out = leaving === null ? null : week.player(leaving), open = week.open.includes(leaving), last = weeks().at(-1).gw;
    const from = data.rounds.indexOf(week.gw), to = data.rounds.indexOf(last);
    const spend = out ? budget(week, leaving) : Transfers.tenths(week.bank);
    // With no one leaving yet, a player is affordable if selling someone of his position would pay for him.
    const most = (pos) => Math.max(...week.squad.filter((id) => week.player(id).pos === pos).map((id) => budget(week, id)));
    const limits = Object.fromEntries([..."GDMF"].map((pos) => [pos, out ? spend : most(pos)]));
    $("pl-market-title").textContent = out ? `Replace ${out.name}` : "Players";
    $("pl-market-money").innerHTML = !out ? `<b>${spend < 0 ? "−" : ""}£${money(Math.abs(spend) / 10)}</b> in the bank. Choose a player here or on the pitch.`
      : `<b>£${money(Math.max(0, spend) / 10)}</b> to spend` + (week.open.length > 1 ? ` on ${week.open.length} players` : "") +
        (spend < 0 ? ` <span class="down">(£${money(-spend / 10)} over budget)</span>` : "") +
        ` · <button type="button" class="link" id="pl-market-keep">${open ? `restore ${esc(out.name)}` : "cancel"}</button>`;
    $("pl-market-pos").hidden = Boolean(out);
    $("pl-market-pos").innerHTML = [["", "All"], ...Object.entries(SLOT)].map(([pos, text]) =>
      `<button type="button" class="chip${pos === position ? " on" : ""}" data-pos="${pos}" aria-pressed="${pos === position}">${text}</button>`).join("");
    const term = plain($("pl-market-find").value.trim()), afford = $("pl-market-afford").checked;
    const found = [...players.values()].map((p) => (week.made.some((m) => m.out === p.id) ? week.player(p.id) : p))
      .filter((p) => p.pos === (out ? out.pos : position || p.pos) && !week.squad.includes(p.id) && (!term || plain(`${p.name} ${p.team}`).includes(term)))
      .map((p) => {
        const points = projection(p).points;
        return { ...p, week: points[from] || 0, total: points.slice(from, to + 1).reduce((a, b) => a + b, 0) };
      });
    const cheap = found.filter((p) => !afford || Transfers.tenths(p.now) <= limits[p.pos]);
    const list = cheap.sort((a, b) => b[order] - a[order]).slice(0, 50);
    $("pl-market-week").textContent = `GW${week.gw}`;
    $("pl-market-total").textContent = from === to ? "Total" : `GW${week.gw}–${last}`;
    for (const b of $("pl-market-body").querySelectorAll("[data-order]")) b.closest("th").setAttribute("aria-sort", b.dataset.order === order ? "descending" : "none");
    const clubs = {};
    for (const id of week.squad) if (!week.open.includes(id) && id !== leaving) clubs[week.player(id).team] = (clubs[week.player(id).team] || 0) + 1;
    $("pl-market-rows").innerHTML = list.map((p) => {
      const games = ((data.fixtures.get(p.team) || [])[from] || []).map((g) => `${g.opp} (${g.venue})`).join(", ") || "no fixture";
      const full = clubs[p.team] >= Transfers.MAX_PER_CLUB ? ` <span class="down">${clubs[p.team]} from ${esc(p.team)} already</span>` : "";
      return `<tr data-buy="${p.id}"${p.id === incoming ? ' class="on"' : ""}><td class="left"><button type="button" data-buy="${p.id}">${esc(p.name)}</button><small>${out ? "" : `${SLOT[p.pos]} · `}${esc(p.team)} · ${games}${full}</small></td>` +
        `<td class="${Transfers.tenths(p.now) > limits[p.pos] ? "down" : ""}">£${money(p.now)}</td><td>${p.week.toFixed(1)}</td><td>${p.total.toFixed(1)}</td></tr>`;
    }).join("");
    $("pl-market-note").textContent = !list.length ? (found.length ? "No one you can afford. Untick the box to see everyone." : "No player found.")
      : cheap.length > list.length ? `The first ${list.length} of ${cheap.length}. Search to find others.` : "";
  }

  function closeMarket(id) {
    market.close();
    focusPlayer(id);
    hideTip();
  }

  // ── Substitutions ─────────────────────────────────────────────────────────
  // Returns whether the click was part of a substitution.
  function substitute(e) {
    const arrows = e.target.closest("[data-swap]"), main = e.target.closest(".pl-main");
    const id = arrows ? Number(arrows.dataset.swap) : main ? Number(main.dataset.id) : null;
    if (swapping === null && !arrows) return false;
    if (swapping === null) swapping = id;
    else if (id === swapping || e.target.closest("[data-cancel]")) swapping = null;
    else if (id !== null) {
      const week = current();
      if (week.open.includes(id) || !Lineup.partners(week, swapping, (x) => week.player(x).pos).includes(id)) return true;
      change(Lineup.swap(week, swapping, id));
      swapping = null;
    } else return false;
    draw();
    if (e.detail === 0 && id !== null) {  // by keyboard: drawing replaced the button that had the focus
      $("pl-board").querySelector(arrows ? `[data-swap="${id}"]` : `.pl-main[data-id="${id}"]`).focus();
      hideTip();
    }
    return true;
  }

  // ── Expected minutes and price on hover or focus; a click adds the player's menu ─────
  let menuOf = null;  // the player whose menu is open
  function hideTip() { menuOf = null; $("pl-tip").hidden = true; }
  function showTip(e) {
    const click = e.type === "click", button = e.target.closest(".pl-main[data-tip]");
    if (menuOf !== null && !click) return;
    if (!button || swapping !== null || (click && menuOf === Number(button.dataset.id))) { hideTip(); return; }
    const tip = $("pl-tip"), id = Number(button.dataset.id);
    if (click && sideList() && leaving !== id) {  // the list shows who could replace him
      const { detail } = e;
      openMarket(id);
      focusPlayer(id);
      showTip({ type: "click", detail, target: $("pl-board").querySelector(`.pl-main[data-id="${id}"]`) });
      return;
    }
    tip.textContent = button.dataset.tip;
    tip.classList.toggle("menu", click);
    if (click) {
      menuOf = id;
      const week = current(), bought = week.made.find((m) => m.in === id);
      const armband = (which, text) => `<button type="button" data-armband="${which}" data-player="${id}" aria-pressed="${week[which] === id}" ` +
        `${week[which] === id ? "disabled" : ""}>${text}</button>`;
      const choices = (week.lineup.includes(id) ? armband("captain", "Captain") + armband("vice", "Vice-captain") : "") +
        `<button type="button" data-sub="${id}">Substitute</button>` +
        `<button type="button" data-out="${id}">Transfer out</button>` +
        (bought ? `<button type="button" data-undo="${bought.out}">Undo transfer</button>` : "");
      tip.innerHTML = `<b>${esc(week.player(id).name)}</b> <span>${tip.innerHTML}</span><div class="pl-menu">${choices}</div>`;
    }
    tip.hidden = false;
    const box = button.getBoundingClientRect();
    const width = sideList() ? $("pl-pitch").getBoundingClientRect().right + 6 : document.documentElement.clientWidth;
    tip.style.left = `${Math.min(Math.max(6, box.left + (box.width - tip.offsetWidth) / 2), width - tip.offsetWidth - 6) + window.scrollX}px`;
    const above = click && box.bottom + 6 + tip.offsetHeight > window.innerHeight;
    tip.style.top = `${(above ? box.top - tip.offsetHeight - 6 : box.bottom + 6) + window.scrollY}px`;
    if (click && e.detail === 0) tip.querySelector("button:not(:disabled)").focus();  // opened by keyboard
  }
  const focusPlayer = (id) => { const b = $("pl-pitch").parentElement.querySelector(`.pl-main[data-id="${id}"]`); if (b) b.focus(); };

  // ── Loading a team ────────────────────────────────────────────────────────
  async function load(id) {
    asked = true;
    $("pl-load").disabled = true;
    try {
      if (!await window.SolverLink.ready) {
        $("pl-msg").textContent = "Teams can't be loaded just now: the solver service can't be reached. Try again later.";
        $("pl-msg").className = "s-notice error";
        $("pl-msg").hidden = false;
        return;
      }
      if (await window.SolverLink.load(id, "pl-msg")) $("pl-load-card").dataset.open = "";
    } finally {
      $("pl-load").disabled = false;
    }
    draw();
  }

  // A returning visitor's team loads when the page is opened, not before: each load asks FPL for the squad.
  function opened() {
    if (location.hash !== "#planner") { hideTip(); return; }
    const saved = $("pl-id").value.trim();
    if (!asked && !team && saved) load(saved);
  }

  function save() {
    const kept = { made: data && data.made, plans, team: team ? { squad: squadKey(team), changes: teamChanges } : restored };
    try { sessionStorage.setItem(PLANS_KEY, JSON.stringify(kept)); } catch { /* storage off or full */ }
  }

  // Changes belong to one squad: another team, or a transfer entered for this week, clears them.
  const squadKey = (loaded) => loaded.squad.map((p) => p.id).sort((a, b) => a - b).join();
  let restored = null;  // {squad, changes} from before a reload, until that squad is loaded again

  // ── Called by solver.js ───────────────────────────────────────────────────
  function setTeam(loaded, planWeeksOpen) {
    if (!team || squadKey(team) !== squadKey(loaded) || team.chip !== loaded.chip) {
      teamChanges = !team && restored && restored.squad === squadKey(loaded) && !loaded.chip ? restored.changes : {};
    }
    team = loaded;
    swapping = null;
    gws = planWeeksOpen;
    asked = true;
    $("pl-id").value = loaded.team.team_id || "";
    $("pl-warning").textContent = (loaded.warnings || []).join("\n");
    $("pl-warning").hidden = !$("pl-warning").textContent;
    draw();
  }
  function setPlans(made) {
    plans = made.map(({ plan, team: id }) => plans.find((p) => p.plan === plan) || { plan, team: id, changes: {},
      ...(team ? { chips: team.team.chips, played: team.chip } : {}) });
    swapping = null;
    loading.then(save, () => {});
    draw();
  }
  function setPlayers(list) {
    offered = list.map((p) => ({ ...p, now: p.price }));
    if (data) { addPlayers(offered); draw(); }
  }
  function open(number) {
    view = number;
    swapping = null;
    gameweek = plans[number].plan.gws[0];
    draw();
    location.hash = "planner";
    window.scrollTo(0, 0);
  }

  // ── Start ─────────────────────────────────────────────────────────────────
  $("pl-id").value = store.get(TEAM_KEY) || "";
  $("pl-load").addEventListener("click", () => load($("pl-id").value.trim()));
  $("pl-id").addEventListener("keydown", (e) => { if (e.key === "Enter") load($("pl-id").value.trim()); });
  $("pl-team").addEventListener("click", (e) => {
    if (e.target.id !== "pl-change") return;
    const box = $("pl-load-card");
    box.dataset.open = box.dataset.open === "1" ? "" : "1";
    box.hidden = box.dataset.open !== "1";
    if (!box.hidden) $("pl-id").focus();
  });
  $("pl-views").addEventListener("click", (e) => {
    const b = e.target.closest("[data-view]");
    if (b) { swapping = leaving = incoming = null; view = b.dataset.view === "team" ? "team" : Number(b.dataset.view); draw(); }
  });
  $("pl-weeks").addEventListener("click", (e) => {
    const b = e.target.closest("[data-gw]");
    if (b) { swapping = leaving = incoming = null; gameweek = Number(b.dataset.gw); draw(); }
  });
  const step = (by) => { swapping = leaving = incoming = null; const all = weeks(); gameweek = all[all.findIndex((w) => w.gw === gameweek) + by].gw; draw(); };
  $("pl-prev").addEventListener("click", () => step(-1));
  $("pl-next").addEventListener("click", () => step(1));
  for (const event of ["mouseover", "focusin"]) $("view-planner").addEventListener(event, showTip);
  document.addEventListener("click", (e) => {
    if (e.target.closest("dialog, #pl-side")) return;
    const undo = e.target.closest(".pl-undo, .pl-restore");
    if (undo) { focusPlayer(choose(undo)); hideTip(); return; }
    const main = e.target.closest(".pl-main");
    if (incoming !== null) {
      if (main) { const by = incoming; replace(Number(main.dataset.id), by); if (e.detail === 0) { focusPlayer(by); hideTip(); } return; }
      incoming = null;
      draw();
      if (!e.target.closest("[data-swap]")) return;
    }
    if (sideList() && leaving !== null && !e.target.closest(".pl-menu, [data-replace]") && (!main || Number(main.dataset.id) === leaving)) {
      leaving = null;  // the same player again, or anywhere else, cancels
      draw();
      if (!e.target.closest("[data-swap]")) return;
    }
    const gone = e.target.closest("[data-replace]");
    if (gone && !gone.disabled) { swapping = null; openMarket(Number(gone.dataset.replace)); return; }
    const choice = e.target.closest(".pl-menu button");
    if (choice) {
      const id = choose(choice);
      if (e.detail === 0 && !market.open) { focusPlayer(id); hideTip(); }
    } else if (!e.target.closest("#pl-tip") && !substitute(e)) showTip(e);
  });
  $("pl-chips").addEventListener("click", (e) => {
    const b = e.target.closest("[data-chip]");
    if (!b) return;
    playChip(b.dataset.chip);
    if (e.detail === 0) $("pl-chips").querySelector(`[data-chip="${b.dataset.chip}"]`).focus();  // by keyboard
  });
  $("pl-reset").addEventListener("click", resetWeek);
  $("pl-reset-all").addEventListener("click", () => {
    swapping = null;
    for (const gw of Object.keys(changesOf(view))) delete changesOf(view)[gw];
    save();
    draw();
  });
  $("pl-market-find").addEventListener("input", drawMarket);
  $("pl-market-afford").addEventListener("change", drawMarket);
  market.addEventListener("cancel", (e) => { e.preventDefault(); closeMarket(leaving); });  // Escape
  market.addEventListener("click", (e) => { if (e.target === market) closeMarket(leaving); });
  $("pl-market-body").addEventListener("click", (e) => {
    e.stopPropagation();  // drawing replaces the row clicked, so the page's own handler couldn't tell it was in the list
    const buy = e.target.closest("[data-buy]"), by = e.target.closest("[data-order]"), pos = e.target.closest("[data-pos]");
    if (buy) {
      const id = Number(buy.dataset.buy);
      if (leaving !== null) {
        replace(leaving, id);
        if (market.open) closeMarket(id);
        else if (e.detail === 0) { focusPlayer(id); hideTip(); }
      } else {
        swapping = null;
        incoming = incoming === id ? null : id;
        draw();
        if (e.detail === 0) $("pl-market-rows").querySelector(`button[data-buy="${id}"]`).focus();
      }
    } else if (by) { order = by.dataset.order; drawMarket(); }
    else if (pos) { position = pos.dataset.pos; incoming = null; draw(); }
    else if (e.target.id === "pl-market-keep") {
      const kept = leaving;
      if (current().open.includes(kept)) transfer((moves) => Transfers.undo(moves, kept));
      if (market.open) closeMarket(kept);
      else { leaving = null; draw(); }
    } else if (e.target.id === "pl-market-close") closeMarket(leaving);
  });
  wide.addEventListener("change", arrange);
  arrange();
  $("view-planner").addEventListener("mouseleave", () => { if (menuOf === null) hideTip(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (menuOf !== null && $("pl-tip").contains(document.activeElement)) focusPlayer(menuOf);
    hideTip();
    if (swapping !== null || (sideList() && (leaving !== null || incoming !== null))) { swapping = leaving = incoming = null; draw(); }
  });
  window.addEventListener("hashchange", opened);

  loading.then(() => {
    // Plans survive a reload in this tab, until new projections or a deadline make them out of date.
    let saved = null;
    try { saved = JSON.parse(sessionStorage.getItem(PLANS_KEY)); } catch { /* storage off */ }
    if (saved && saved.made === data.made) {
      if (!plans.length) plans = saved.plans.filter(({ plan }) => !passed(data.deadlines, plan.gws[0])).map((p) => ({ changes: {}, ...p }));
      if (!team) restored = saved.team || null;
    }
    draw();
  }).catch((error) => {
    $("view-planner").innerHTML = `<p class="note">Could not load the projections (${esc(error.message)}).</p>`;
  });

  const refresh = () => loading.then(read).then(draw).catch(() => {});  // after the user edits the model (edits.js)

  return { setTeam, setPlans, setPlayers, open, opened, refresh };
})();
