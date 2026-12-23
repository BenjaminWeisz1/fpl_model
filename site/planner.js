// Planner page: the team week by week on a pitch, either the loaded squad without transfers (every projected week) or a
// plan from the Solver page. solver.js owns the squad and the plans and hands them over through window.Planner; loading
// a team here goes through window.SolverLink, so both pages always hold the same squad.
// A plan keeps the solver's own line-up, bench, captain and vice; without transfers, lineup.js picks them. The user can
// then swap players (the arrows on a shirt) and choose the captain and vice (a player's menu); a change applies to that
// week of that view only.
"use strict";

window.Planner = (function () {
  const $ = (id) => document.getElementById(id);
  const PLANS_KEY = "planner.plans", TEAM_KEY = "solver.id";  // solver.js saves the team ID
  const POSITION = { G: "goalkeeper", D: "defender", M: "midfielder", F: "forward" };
  const SLOT = { G: "GK", D: "DEF", M: "MID", F: "FWD" };
  const CHIP = { wc: "Wildcard", fh: "Free Hit", bb: "Bench Boost", tc: "Triple Captain" };
  const LINES = `<svg class="pl-lines" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">` +
    `<path d="M3 100V2H97V100M27 2V21H73V2M39 2V9H61V2M43 21Q50 26 57 21M3 97H97"/></svg>`;

  const SWAP = `<svg viewBox="0 0 24 24" aria-hidden="true"><path class="on" d="M8 19V6M4 10l4-4 4 4"/><path class="off" d="M16 5v13M12 14l4 4 4-4"/></svg>`;

  let data = null;     // {rounds, made, byId, byName, fixtures, deadlines, scale}
  let team = null;     // /api/solver/team result
  let plans = [];      // {plan, team, changes}, in the order they were made
  let teamChanges = {};  // the user's changes without transfers: gameweek -> {lineup, bench, captain, vice}, the armbands
                         // only if chosen by hand; each plan has its own
  let swapping = null; // the player being substituted
  let view = "team";   // "team", or a plan's number from 0
  let gameweek = null; // the week shown, kept when the view changes
  let gws = null;      // the weeks the solver can plan: from the next deadline on
  let asked = false;   // a saved team has been loaded (or tried) since the page opened

  const loading = Promise.all([fetchJson("data/projections.json"), fetchJson("data/teams.json"), deadlinesLoaded])
    .then(([projections, teams, deadlines]) => {
      const points = projections.players.flatMap((p) => p.points);
      data = {
        rounds: projections.meta.rounds, made: projections.meta.generated_utc, deadlines,
        byId: new Map(projections.players.filter((p) => p.id).map((p) => [p.id, p])),
        byName: new Map(projections.players.map((p) => [`${p.name}|${p.team}`, p])),  // data exported before it had ids
        fixtures: new Map(teams.fixtures.map((t) => [t.team, t.weeks])),
        scale: Heatmap.scale(points),  // Projections' colours
      };
    });

  // ── What to draw ──────────────────────────────────────────────────────────
  const projection = (p) => data.byId.get(p.id) || data.byName.get(`${p.name}|${p.team}`);

  function teamWeeks() {
    let fts = team.fts;
    return (gws || data.rounds).filter((gw) => data.rounds.includes(gw)).map((gw, i) => {
      const chip = i === 0 ? team.chip : null;  // one already played this week
      const j = data.rounds.indexOf(gw);
      const points = new Map(team.squad.map((p) => [p.id, (projection(p) || { points: [] }).points[j] || 0]));
      const week = { gw, chip, fts, transfers: 0, hits: 0, bank: team.bank, in: [], out: [], ...Lineup.best(team.squad, (id) => points.get(id), chip) };
      week.player = (id) => ({ ...team.squad.find((p) => p.id === id), points: points.get(id) });
      fts = Lineup.nextFreeTransfers(fts, chip);
      return week;
    });
  }

  function planWeeks({ plan }) {
    return plan.weeks.map((week, i) => ({
      ...week, player: (id) => ({ id, ...plan.players[id], points: plan.players[id].points[i] }),
    }));
  }

  // A week with the user's changes, if any; `chosen` is its points before them.
  function changed(week, changes) {
    const change = changes[week.gw];
    if (!change) return week;
    const points = (id) => week.player(id).points;
    const bands = Lineup.armbands(change.lineup, change.captain || week.captain, change.vice || week.vice, points);
    const score = (lineup, captain) => lineup.reduce((sum, id) => sum + points(id), 0) + points(captain) * (week.chip === "tc" ? 2 : 1);
    return { ...week, ...change, ...bands, chosen: week.xp, xp: week.xp + score(change.lineup, bands.captain) - score(week.lineup, week.captain) };
  }

  const changesOf = (which) => (which === "team" ? teamChanges : plans[which].changes);
  const weeksOf = (which) => (which === "team" ? teamWeeks() : planWeeks(plans[which])).map((w) => changed(w, changesOf(which)));
  const weeks = () => weeksOf(view);
  const total = (which) => weeksOf(which).reduce((sum, w) => sum + w.xp, 0);

  // ── Drawing ───────────────────────────────────────────────────────────────
  // options: while a player is being substituted, who he can swap with; otherwise null.
  function card(id, week, slot, options) {
    const p = week.player(id), j = data.rounds.indexOf(week.gw);
    const games = (data.fixtures.get(p.team) || [])[j] || [];
    const more = projection(p);
    const minutes = more && more.minutes[j] !== null ? Math.round(more.minutes[j]) : 0;
    const mark = id === week.captain ? (week.chip === "tc" ? "TC" : "C") : id === week.vice ? "V" : "";
    const games_text = games.map((g) => `${g.opp} (${g.venue})${g.p ? ` ${Math.max(1, Math.round(g.p * 100))}%` : ""}`);
    const arrived = week.chip !== "fh" && week.in.includes(id);
    const role = { C: "captain", TC: "triple captain", V: "vice-captain" }[mark];
    const spoken = [p.name, `${p.team} ${POSITION[p.pos]}`, role, slot && "on the bench", arrived && "bought this week",
      `${p.points.toFixed(1)} points`, games_text.join(" and ") || "no fixture", `${minutes} expected minutes`].filter(Boolean).join(", ");
    const state = !options ? "" : id === swapping ? " leaving" : options.includes(id) ? " option" : " faded";
    const action = !state ? "" : id === swapping ? "Cancel substituting " : `Swap ${week.player(swapping).name} with `;
    return `<div class="pl-card${state || (arrived ? " new" : "")}"><button type="button" class="pl-main" data-id="${id}" ` +
      `aria-label="${esc(action + spoken)}" ${state === " faded" ? "disabled" : ""} ` +
      `data-tip="${minutes} expected minutes · £${p.now.toFixed(1)}m">` + (slot ? `<span class="pl-slot">${slot}</span>` : "") +
      `<span class="pl-shirt">${Kits.svg(p.team, p.pos)}${mark ? `<b class="pl-badge${mark === "V" ? " vice" : ""}">${mark}</b>` : ""}</span>` +
      `<span class="pl-box"><span class="pl-name">${esc(p.name)}</span>` +
      `<span class="pl-value" style="background:${Heatmap.colour(p.points, data.scale)}"><b>${games.length ? p.points.toFixed(1) : "–"}</b>` +
      (games_text.length ? games_text : ["No fixture"]).map((g) => `<span>${g}</span>`).join("") + `</span></span></button>` +
      (week.bench.length ? `<button type="button" class="pl-swap${slot ? " low" : ""}" data-swap="${id}" ${state === " faded" ? "disabled" : ""} ` +
        `aria-label="${state === " leaving" ? "Cancel substituting" : "Substitute"} ${esc(p.name)}">${SWAP}</button>` : "") + `</div>`;
  }

  const row = (cards) => `<div class="pl-row${cards.length > 4 ? " five" : ""}">${cards.join("")}</div>`;

  function movesText(week) {
    if (week.chip === "fh") return `<span class="label">Free Hit: this squad plays this week only, then yours returns.</span>`;
    if (!week.out.length) return `<span class="label">No transfers this week</span>`;
    return week.out.map((id, k) => `<span class="pl-move"><span class="down">${esc(week.player(id).name)}</span> → ` +
      `<b class="up">${esc(week.player(week.in[k]).name)}</b></span>`).join("") +
      (week.hits ? `<span class="s-hit">hit −${week.hits * 4}</span>` : "");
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
    $("pl-views").innerHTML = [...(team ? [["team", "My team, no transfers"]] : []),
      ...plans.map((p, k) => [k, `Plan ${k + 1} (${total(k).toFixed(1)} pts)`])]
      .map(([key, text]) => `<button type="button" class="chip${key === view ? " on" : ""}" data-view="${key}" aria-pressed="${key === view}">${text}</button>`).join("");

    $("pl-gw").innerHTML = `Gameweek ${week.gw}${week.chip ? ` <span class="s-chip-tag">${CHIP[week.chip]}</span>` : ""}`;
    const deadline = data.deadlines[week.gw];
    $("pl-deadline").textContent = deadline ? `Deadline ${new Date(deadline).toLocaleString(undefined,
      { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}` : "";
    $("pl-prev").disabled = at === 0;
    $("pl-next").disabled = at === shown.length - 1;
    $("pl-weeks").innerHTML = shown.map((w) => `<button type="button" data-gw="${w.gw}" class="${w === week ? "on" : ""}${w.in.length ? " moves" : ""}" ` +
      `aria-label="Gameweek ${w.gw}${w.in.length ? ", with transfers" : ""}" ${w === week ? 'aria-current="true"' : ""}>${w.gw}</button>`).join("");
    const free = week.chip === "wc" || week.chip === "fh";
    const change = week.chosen === undefined ? "" : week.xp.toFixed(1) - week.chosen.toFixed(1);  // as shown
    $("pl-stats").innerHTML = [
      [week.xp.toFixed(1), "Predicted points", change !== "" ? `${change < -0.05 ? "−" : change > 0.05 ? "+" : "±"}${Math.abs(change).toFixed(1)} after changes`
        : week.hits ? "after the hit" : ""],
      [week.fts, "Free transfers", week.transfers && !free ? `${week.transfers} made` : ""],
      [`£${week.bank.toFixed(1)}m`, "In the bank", week.transfers ? "after transfers" : ""],
    ].map(([value, name, sub]) => `<div><b>${value}</b><span>${name}</span>${sub ? `<span>${sub}</span>` : ""}</div>`).join("");
    const moves = view !== "team" ? movesText(week)
      : week.chip === "fh" ? `<span class="label">FPL hides Free Hit squads until the deadline, so this is your usual squad.</span>` : "";
    $("pl-moves").hidden = !moves;
    $("pl-moves").innerHTML = moves;

    const points = (id) => week.player(id).points;
    if (![...week.lineup, ...week.bench].includes(swapping)) swapping = null;
    const options = swapping === null ? null : Lineup.partners(week, swapping, (id) => week.player(id).pos);
    $("pl-pitch").innerHTML = LINES + [..."GDMF"].map((pos) => row(week.lineup.filter((id) => week.player(id).pos === pos)
      .sort((a, b) => points(b) - points(a)).map((id) => card(id, week, "", options)))).join("");
    let place = 0;
    $("pl-bench").innerHTML = week.bench.length
      ? row(week.bench.map((id) => { const { pos } = week.player(id); return card(id, week, pos === "G" ? SLOT.G : `${++place}. ${SLOT[pos]}`, options); }))
      : `<p class="note">Bench Boost: all fifteen players count.</p>`;
    $("pl-hint").innerHTML = options
      ? (options.length ? `<b>Swap ${esc(week.player(swapping).name)}:</b> choose a highlighted player. ` : `<b>No one can swap with ${esc(week.player(swapping).name)}.</b> `) +
        `<button type="button" class="link" data-cancel>cancel</button>`
      : `Tap a player for minutes, price and captaincy` + (week.bench.length ? `, or the arrows on a shirt to substitute that player.` : ".");
    $("pl-reset").hidden = week.chosen === undefined;
  }

  // ── The user's changes ────────────────────────────────────────────────────
  // Adds to this week's changes; a week changed back to how it started has none.
  function change(update) {
    const start = (view === "team" ? teamWeeks() : planWeeks(plans[view])).find((w) => w.gw === gameweek);
    const now = { lineup: start.lineup, bench: start.bench, ...changesOf(view)[gameweek], ...update };
    const same = start.bench.join() === now.bench.join() && start.lineup.every((id) => now.lineup.includes(id)) &&
      (now.captain || start.captain) === start.captain && (now.vice || start.vice) === start.vice;
    if (same) delete changesOf(view)[gameweek];
    else changesOf(view)[gameweek] = now;
    save();
  }

  // A choice in a player's menu.
  function choose({ dataset: { armband, player, sub } }) {
    const id = Number(player || sub);
    if (sub) swapping = id;
    else change(Lineup.giveArmband(weeks().find((w) => w.gw === gameweek), id, armband));
    draw();
    return id;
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
      const week = weeks().find((w) => w.gw === gameweek);
      if (!Lineup.partners(week, swapping, (x) => week.player(x).pos).includes(id)) return true;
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
    const click = e.type === "click", button = e.target.closest(".pl-main");
    if (menuOf !== null && !click) return;
    if (!button || swapping !== null || (click && menuOf === Number(button.dataset.id))) { hideTip(); return; }
    const tip = $("pl-tip"), id = Number(button.dataset.id);
    tip.textContent = button.dataset.tip;
    tip.classList.toggle("menu", click);
    if (click) {
      menuOf = id;
      const week = weeks().find((w) => w.gw === gameweek);
      const armband = (which, text) => `<button type="button" data-armband="${which}" data-player="${id}" aria-pressed="${week[which] === id}" ` +
        `${week[which] === id ? "disabled" : ""}>${text}</button>`;
      const choices = (week.lineup.includes(id) ? armband("captain", "Captain") + armband("vice", "Vice-captain") : "") +
        (week.bench.length ? `<button type="button" data-sub="${id}">Substitute</button>` : "");
      tip.innerHTML = `<b>${esc(week.player(id).name)}</b> <span>${tip.innerHTML}</span><div class="pl-menu">${choices}</div>`;
    }
    tip.hidden = false;
    const box = button.getBoundingClientRect(), width = document.documentElement.clientWidth;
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

  // Substitutions belong to one squad: another team, or a transfer entered for this week, clears them.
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
    plans = made.map(({ plan, team: id }) => plans.find((p) => p.plan === plan) || { plan, team: id, changes: {} });
    swapping = null;
    loading.then(save, () => {});
    draw();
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
    if (b) { swapping = null; view = b.dataset.view === "team" ? "team" : Number(b.dataset.view); draw(); }
  });
  $("pl-weeks").addEventListener("click", (e) => {
    const b = e.target.closest("[data-gw]");
    if (b) { swapping = null; gameweek = Number(b.dataset.gw); draw(); }
  });
  const step = (by) => { swapping = null; const all = weeks(); gameweek = all[all.findIndex((w) => w.gw === gameweek) + by].gw; draw(); };
  $("pl-prev").addEventListener("click", () => step(-1));
  $("pl-next").addEventListener("click", () => step(1));
  for (const event of ["mouseover", "focusin"]) $("view-planner").addEventListener(event, showTip);
  document.addEventListener("click", (e) => {
    const choice = e.target.closest(".pl-menu button");
    if (choice) {
      const id = choose(choice);
      if (e.detail === 0) { focusPlayer(id); hideTip(); }
    } else if (!e.target.closest("#pl-tip") && !substitute(e)) showTip(e);
  });
  $("pl-reset").addEventListener("click", () => { swapping = null; delete changesOf(view)[gameweek]; save(); draw(); });
  $("view-planner").addEventListener("mouseleave", () => { if (menuOf === null) hideTip(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (menuOf !== null && $("pl-tip").contains(document.activeElement)) focusPlayer(menuOf);
    hideTip();
    if (swapping !== null) { swapping = null; draw(); }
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

  return { setTeam, setPlans, open, opened };
})();
