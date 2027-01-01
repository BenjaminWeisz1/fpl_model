// Personal website (website_plan.md). One page; the navbar switches views. Data comes from site/data/,
// written by part 3 (run_site_export.py). No framework, no build step.
"use strict";

const fetchJson = (path) => fetch(path, { cache: "no-store" }).then((r) => {
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
});

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const plain = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();  // for searching names without accents
const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const store = {
  get(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage off: lasts the session */ } },
};

// Phones (style.css uses the same width): Pos, Team and Price fold into the player cell, and fewer columns show at
// first. Read once at load, as the column defaults below are.
const PHONE = window.matchMedia("(max-width: 640px)").matches;
const PHONE_WEEKS = 4;  // week columns shown at first on a phone (Projections, Fixtures): with Total, they fit 360 px
const PHONE_HIDDEN_RATINGS = ["share", "npg", "cs", "defcon"];

// ── Navigation ───────────────────────────────────────────────────────────────
function showView() {
  const name = (location.hash || "#projections").slice(1);
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  document.querySelectorAll(".navbar a").forEach((a) => a.classList.toggle("active", a.dataset.view === name));
}
window.addEventListener("hashchange", showView);

// ── Gameweeks whose deadline has passed ─────────────────────────────────────────────────────────────────────────
// data/deadlines.json (fpl_model/site_export/deadlines.py) is rewritten by every public build, so a week drops off
// Projections and Fixtures once its deadline passes, even before part 3 runs again. Without the file nothing drops.
const deadlinesLoaded = fetchJson("data/deadlines.json").then((d) => d.deadlines).catch(() => ({}));
const passed = (deadlines, round) => Boolean(deadlines[round]) && Date.parse(deadlines[round]) <= Date.now();
// The weeks still to come, or every week if all have passed (an old export is better than an empty table).
const openRounds = (rounds, deadlines) => {
  const open = rounds.filter((r) => !passed(deadlines, r));
  return open.length ? open : rounds;
};

// When the data was made, and whether a deadline has passed since (so that week's results aren't in it yet).
function showUpdated(meta, deadlines) {
  const made = new Date(meta.generated_utc);
  if (Number.isNaN(made.getTime())) return;
  const when = made.toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  const since = meta.rounds.filter((r) => passed(deadlines, r) && Date.parse(deadlines[r]) > made.getTime());
  document.getElementById("updated").textContent = `Updated ${when}` + (since.length
    ? `, before the GW${since[since.length - 1]} deadline: its results and injuries aren't in yet.` : "");
}

// ── Hideable columns (weeks on Projections and Fixtures, stat columns on Player ratings) ────────────────────
// Each hideable header carries a small × above its label. While any are hidden, the restore box lists them as
// chips ("+ GW15"): click one to bring that one back, or "show all". Hidden weeks drop out of Total.
// labelOf(key) names a key; storageKey (optional) remembers the choice in this browser; defaultHidden applies when
// nothing is remembered.
function hideable(keys, restoreBox, labelOf, onChange, storageKey, defaultHidden = []) {
  const remembered = storageKey ? store.get(storageKey) : null;
  const hidden = new Set((remembered ?? defaultHidden).filter((k) => keys.includes(k)));
  const save = () => { if (storageKey) store.set(storageKey, [...hidden]); };
  function drawRestore() {
    const list = keys.filter((k) => hidden.has(k));
    restoreBox.innerHTML = list.length
      ? `<span class="label">Hidden:</span>` +
        list.map((k) => `<button class="chip restore" data-show="${esc(k)}" title="Show ${esc(labelOf(k))} again">+ ${esc(labelOf(k))}</button>`).join("") +
        (list.length > 1 ? `<button class="link" data-show-all>show all</button>` : "")
      : "";
  }
  restoreBox.addEventListener("click", (e) => {
    const one = e.target.closest("[data-show]");
    if (one) hidden.delete(one.dataset.show);
    else if (e.target.hasAttribute("data-show-all")) hidden.clear();
    else return;
    save(); drawRestore(); onChange();
  });
  drawRestore();
  return {
    shown: () => keys.filter((k) => !hidden.has(k)),
    x: (k, what) => `<button class="x" data-hide="${esc(k)}" title="Hide ${esc(what)}">×</button>`,
    // Call from the table's click handler; true when the click was a ×.
    click(e) {
      const b = e.target.closest("[data-hide]");
      if (!b) return false;
      hidden.add(b.dataset.hide); save(); drawRestore(); onChange();
      return true;
    },
  };
}

// ── Filters: one row of dropdowns, a price slider and a search box ───────────
function selectFilter(select, options, onChange) {
  select.innerHTML = options.map(([v, label]) => `<option value="${esc(v)}">${esc(label)}</option>`).join("");
  select.addEventListener("change", onChange);
  return { has: (value) => select.value === "" || value === select.value, all: () => select.value === "" };
}

const POSITIONS = [["", "All positions"], ["G", "Goalkeepers"], ["D", "Defenders"], ["M", "Midfielders"], ["F", "Forwards"]];
const teamOptions = (teams) => [["", "All teams"], ...teams.map((t) => [t, t])];

function priceSlider(container, min, max, onChange) {
  const step = 0.1;
  container.innerHTML =
    `<span class="val" data-v="lo"></span>` +
    `<span class="dual"><span class="track"></span><span class="fill"></span>` +
    `<input type="range" data-h="lo" min="${min}" max="${max}" step="${step}" value="${min}" aria-label="Minimum price">` +
    `<input type="range" data-h="hi" min="${min}" max="${max}" step="${step}" value="${max}" aria-label="Maximum price"></span>` +
    `<span class="val" data-v="hi"></span>`;
  const lo = container.querySelector('[data-h="lo"]'), hi = container.querySelector('[data-h="hi"]');
  const fill = container.querySelector(".fill");
  function sync(e) {
    if (Number(lo.value) > Number(hi.value)) {
      if (e && e.target === lo) lo.value = hi.value; else hi.value = lo.value;
    }
    const pct = (v) => (max > min ? (v - min) / (max - min) * 100 : 0);
    fill.style.left = `${pct(Number(lo.value))}%`;
    fill.style.width = `${pct(Number(hi.value)) - pct(Number(lo.value))}%`;
    container.querySelector('[data-v="lo"]').textContent = `£${Number(lo.value).toFixed(1)}m`;
    container.querySelector('[data-v="hi"]').textContent = `£${Number(hi.value).toFixed(1)}m`;
  }
  container.addEventListener("input", (e) => { sync(e); onChange(); });
  sync();
  return { range: () => [Number(lo.value) - 1e-9, Number(hi.value) + 1e-9] };
}

// The player cell: the name, and on a phone (style.css) the team, position and price under it, whose own columns
// are hidden there.
function playerCell(p) {
  return `<td class="left name"><span class="nm">${esc(p.name)}</span>` +
    `<span class="sub on-phone">${esc(p.team)} · ${p.pos} · £${p.price.toFixed(1)}</span></td>`;
}

// The phone-only "Sort by" menu: it sorts by the folded columns, and shows which one is in use.
function phoneSort(select, state, onChange) {
  select.addEventListener("change", () => {
    if (!select.value) return;
    state.sortKey = select.value;
    state.sortAsc = ["name", "pos", "team"].includes(select.value);
    onChange();
  });
  return () => { select.value = ["name", "team", "pos", "price"].includes(state.sortKey) ? state.sortKey : ""; };
}

// Header cell: sortable unless noSort; `extra` goes above the label (a hide ×).
function headerCell(state, key, label, { cls = "", extra = "", style = "" } = {}) {
  const sorted = state.sortKey === key ? ` sorted${state.sortAsc ? " asc" : ""}` : "";
  return `<th data-key="${esc(key)}" class="${cls}${sorted}"${style ? ` style="${style}"` : ""}>${extra}<span class="h">${label}</span></th>`;
}

// ── Editable cells (local site only: edits.js) ───────────────────────────────
const canEdit = () => Boolean(window.Edits && window.Edits.available());

// An editable cell. `text` is the figure in use, `model` the model's own when it differs; key is what commit() gets.
function editCell(key, text, { model, background = "", title = "", under = "", cls = "" } = {}) {
  const tip = [title, model === undefined ? "" : `Model: ${model}`].filter(Boolean).join("\n");
  return `<td class="edit ${cls}${model === undefined ? "" : " edited"}" style="background:${background}" title="${esc(tip)}">` +
    `<input type="text" inputmode="decimal" value="${text}" data-edit="${esc(key)}" data-model="${model ?? text}">${under}</td>`;
}

// What the model says where an edit has moved a figure: a tooltip line, and the class that marks the cell.
const movedFrom = (text, model) => (model === undefined || model === text ? null : model);

// Handles a table's editable cells: commit(key, number or null for the model's) runs when one is left or Enter is
// pressed. redraw(draw) keeps the cell being typed in, since the recalculated figures arrive while the user types on.
function editing(table, commit) {
  let drawing = false;
  const send = (input) => {
    if (drawing || !input.matches("input[data-edit]") || input.value === input.defaultValue) return;
    const typed = input.value.trim().replace(",", ".").replace(/%$/, "");
    if (typed !== "" && !Number.isFinite(Number(typed))) { input.value = input.defaultValue; return; }
    input.defaultValue = input.value;
    commit(input.dataset.edit, typed === "" || typed === input.dataset.model ? null : Number(typed));
  };
  table.addEventListener("focusin", (e) => { if (!drawing && e.target.matches("input[data-edit]")) e.target.select(); });
  table.addEventListener("focusout", (e) => send(e.target));
  table.addEventListener("keydown", (e) => {
    if (!e.target.matches("input[data-edit]")) return;
    if (e.key === "Escape") e.target.value = e.target.defaultValue;
    if (e.key === "Enter" || e.key === "Escape") e.target.blur();
  });
  return (draw) => {
    const active = table.contains(document.activeElement) && document.activeElement.matches("input[data-edit]") ? document.activeElement : null;
    const kept = active && { key: active.dataset.edit, typed: active.value === active.defaultValue ? null : active.value, from: active.selectionStart, to: active.selectionEnd };
    drawing = true;
    draw();
    const again = kept && [...table.querySelectorAll("input[data-edit]")].find((i) => i.dataset.edit === kept.key);
    if (again) {
      again.focus({ preventScroll: true });
      if (kept.typed !== null) again.value = kept.typed;
      again.setSelectionRange(kept.typed === null ? 0 : kept.from, kept.typed === null ? again.value.length : kept.to);
    }
    drawing = false;
  };
}

// ── Projections ──────────────────────────────────────────────────────────────
// Probabilities show as % per week; their Total is the expected count (a sum). Penalty share: average.
const STATS = {
  points:  { week: (v) => v.toFixed(1), total: (v) => v.toFixed(1), totalLabel: "Total" },
  minutes: { week: (v) => v.toFixed(0), total: (v) => v.toFixed(0), totalLabel: "Total" },
  start:   { week: (v) => (v * 100).toFixed(0), total: (v) => (v * 100).toFixed(0), totalLabel: "Average", average: true, playedOnly: true },
  goals:   { week: (v) => v.toFixed(2), total: (v) => v.toFixed(2), totalLabel: "Total" },
  assists: { week: (v) => v.toFixed(2), total: (v) => v.toFixed(2), totalLabel: "Total" },
  pens:    { week: (v) => v.toFixed(2), total: (v) => v.toFixed(2), totalLabel: "Average", average: true },
  cs:      { week: (v) => (v * 100).toFixed(0), total: (v) => v.toFixed(2), totalLabel: "Total" },
  defcon:  { week: (v) => (v * 100).toFixed(0), total: (v) => v.toFixed(2), totalLabel: "Total" },
};

function projectionsPage(data, deadlines) {
  const rounds = data.meta.rounds;  // every exported week; values are indexed by it
  let players = data.players;
  const id = (p) => `${p.name}|${p.team}`;
  const prices = players.map((p) => p.price);
  const state = { stat: "points", search: "", sortKey: "total", sortAsc: false };
  let held = null;  // the rows' order while the user edits, so a row doesn't jump away from under them

  const render = () => draw();
  const weekKeys = openRounds(rounds, deadlines).map(String);
  // Any change of stat, filter or weeks returns the table to its default order, Total descending.
  const resort = () => { state.sortKey = "total"; state.sortAsc = false; held = null; draw(); };
  const weeks = hideable(weekKeys, document.getElementById("p-restore"), (k) => `GW${k}`, resort, null,
    PHONE ? weekKeys.slice(PHONE_WEEKS) : []);
  const showSort = phoneSort(document.getElementById("p-sort"), state, () => { held = null; draw(); });
  const team = selectFilter(document.getElementById("p-team"), teamOptions(data.teams), resort);
  const pos = selectFilter(document.getElementById("p-pos"), POSITIONS, resort);
  const price = priceSlider(document.getElementById("p-price"), Math.min(...prices), Math.max(...prices), resort);
  document.getElementById("p-stat").addEventListener("change", (e) => { state.stat = e.target.value; resort(); });
  document.getElementById("p-search").addEventListener("input", (e) => { state.search = norm(e.target.value.trim()); resort(); });

  const table = document.getElementById("p-table");
  table.addEventListener("click", (e) => {
    if (weeks.click(e) || e.target.closest("input")) return;
    const th = e.target.closest("th[data-key]");
    if (!th) return;
    const key = th.dataset.key;
    if (state.sortKey === key) state.sortAsc = !state.sortAsc;
    else { state.sortKey = key; state.sortAsc = ["name", "pos", "team"].includes(key); }
    held = null;
    render();
  });
  // Start %: a week's cell, or the average's to set every week shown.
  const redraw = editing(table, (key, value) => {
    const [player, week] = key.split("#");
    const p = players.find((x) => id(x) === player);
    const shown = weeks.shown().map(Number).filter((r) => p.start[rounds.indexOf(r)] !== null);
    window.Edits.change([{ stat: "start", id: p.id, weeks: week === "all" ? shown : [Number(week)], value: value === null ? null : value / 100 }]);
  });

  let order = [];
  function draw() {
    showSort();
    const shown = weeks.shown().map((r) => rounds.indexOf(Number(r)));
    const fmt = STATS[state.stat];
    const [pLo, pHi] = price.range();

    const rows = [];
    for (const p of players) {
      if (!team.has(p.team) || !pos.has(p.pos) || p.price < pLo || p.price > pHi) continue;
      if (state.search && !norm(p.name).includes(state.search)) continue;
      if (!p[state.stat]) continue;  // no start chances: a player FPL Review doesn't list
      const values = shown.map((i) => p[state.stat][i]);
      const sum = values.reduce((a, v) => a + (v ?? 0), 0);
      const games = fmt.playedOnly ? values.filter((v) => v !== null).length : shown.length;
      const total = games ? (fmt.average ? sum / games : sum) : 0;
      rows.push({ p, values, total });
    }

    const key = state.sortKey;
    const sortValue = (r) => key === "total" ? r.total : key === "price" ? r.p.price
      : key === "name" || key === "pos" || key === "team" ? r.p[key] : r.values[shown.indexOf(rounds.indexOf(Number(key)))] ?? -Infinity;
    rows.sort((a, b) => {
      const x = sortValue(a), y = sortValue(b);
      const c = typeof x === "string" ? x.localeCompare(y) : x - y;
      return (state.sortAsc ? c : -c) || b.total - a.total;
    });
    if (held) rows.sort((a, b) => (held.get(id(a.p)) ?? Infinity) - (held.get(id(b.p)) ?? Infinity) || 0);
    order = rows.map((r) => id(r.p));

    // Scales follow the rows and columns shown: all week columns together, Total separately.
    const weekScale = Heatmap.scale(rows.flatMap((r) => r.values));
    const totalScale = Heatmap.scale(rows.map((r) => r.total));
    // Points: bold each week's highest projection among all players (the captain pick). It is bold only when that
    // player is on screen, so a filtered group (defenders, one team) shows no bold unless it contains the captain.
    const best = state.stat === "points"
      ? shown.map((i) => Math.max(...players.map((p) => p.points[i] ?? -Infinity))) : [];

    // Pos, Team and Price grow with the space: about 0.6 of a value column's width, whatever number of weeks is shown.
    // Pos and Team are left out when one position or one team is selected (they would repeat the filter).
    const showPos = pos.all(), showTeam = team.all();
    const idCols = 1 + showPos + showTeam;
    const idWidth = `width:${Math.min(9, 52.8 / (shown.length + 1 + 0.6 * idCols)).toFixed(1)}%`;
    const idCell = (k, label) => headerCell(state, k, label, { cls: "id fold", style: idWidth });
    let html = `<thead><tr><th class="rank">#</th>` + headerCell(state, "name", "Player", { cls: "left name" }) + (showPos ? idCell("pos", "Pos") : "") +
      (showTeam ? idCell("team", "Team") : "") + idCell("price", "Price") +
      shown.map((i) => headerCell(state, String(rounds[i]), `GW${rounds[i]}`, { cls: "wk", extra: weeks.x(String(rounds[i]), `GW${rounds[i]}`) })).join("") +
      headerCell(state, "total", fmt.totalLabel, { cls: "wk" }) + "</tr></thead><tbody>";
    rows.forEach((r, n) => {
      const p = r.p;
      html += `<tr><td class="rank">${n + 1}</td>${playerCell(p)}${showPos ? `<td class="fold">${p.pos}</td>` : ""}` +
        `${showTeam ? `<td class="fold">${p.team}</td>` : ""}<td class="fold">${p.price.toFixed(1)}</td>`;
      shown.forEach((i, j) => {
        const v = r.values[j];
        if (v === null || p.fixtures[i] === 0) { html += `<td class="blank" title="No fixture">–</td>`; return; }
        // Expected fixtures: 2 for a double, 1.06 with a possible match at 6%. Only whole matches are marked (×2 for
        // 2 or 2.06); a possible match shows in the tooltip only.
        const dgw = p.fixtures[i] >= 2 ? `<sup class="dgw">×${Math.floor(p.fixtures[i])}</sup>` : "";
        const model = p.model && p.model[state.stat] ? p.model[state.stat] : null;  // the model's own, where edits moved them
        const from = model && model[i] !== null ? movedFrom(fmt.week(v), fmt.week(model[i])) : null;
        const games = p.opponents[i].join(", "), background = Heatmap.colour(v, weekScale);
        if (state.stat === "start") {
          const minutes = `${p.minutes[i].toFixed(0)} min`;
          html += canEdit() && p.id ? editCell(`${id(p)}#${rounds[i]}`, fmt.week(v), { model: from ?? undefined, background, title: games, under: `<small>${minutes}</small>` })
            : `<td title="${esc(games)}" style="background:${background}">${fmt.week(v)}<small>${minutes}</small></td>`;
          return;
        }
        const cls = [best.length && v === best[j] ? "best" : "", from === null ? "" : "moved"].filter(Boolean).join(" ");
        html += `<td${cls ? ` class="${cls}"` : ""} title="${esc(games)}${from === null ? "" : `\nModel: ${from}`}" style="background:${background}">${fmt.week(v)}${dgw}</td>`;
      });
      const modelTotal = p.model && p.model[state.stat] ? shown.reduce((a, i) => a + (p.model[state.stat][i] ?? 0), 0) / (fmt.average ? Math.max(1, fmt.playedOnly ? r.values.filter((v) => v !== null).length : shown.length) : 1) : null;
      const from = modelTotal === null ? null : movedFrom(fmt.total(r.total), fmt.total(modelTotal));
      const background = Heatmap.colour(r.total, totalScale);
      html += (state.stat === "start" && canEdit() && p.id && shown.length
        ? editCell(`${id(p)}#all`, fmt.total(r.total), { model: from ?? undefined, background, title: "Sets every week shown", cls: "total" })
        : `<td class="total${from === null ? "" : " moved"}"${from === null ? "" : ` title="Model: ${from}"`} style="background:${background}">${fmt.total(r.total)}</td>`) + "</tr>";
    });
    table.innerHTML = html + "</tbody>";
  }

  draw();
  return {
    update(fresh, hold) {
      players = fresh.players;
      // Start % takes the place of minutes, which its cells show too, once there are start chances.
      const minutes = document.querySelector('#p-stat option[value="minutes"]');
      if (minutes && players.some((p) => p.start)) {
        minutes.value = "start"; minutes.textContent = "Start %";
        if (state.stat === "minutes") state.stat = "start";
      }
      held = hold ? new Map(order.map((k, n) => [k, n])) : null;
      redraw(draw);
    },
  };
}

// ── Player ratings ───────────────────────────────────────────────────────────
// Goals = NPG + share × team penalty attempts /90 × conversion, all per 90; the page recomputes it after a share
// edit. Edits live in localStorage until the next part 3 (a new generated_utc), then are cleared.
const EDITS_KEY = "fpl-site-share-edits", HIDDEN_KEY = "fpl-site-ratings-hidden-cols";

const RATING_COLUMNS = [
  { key: "minutes", label: "Minutes", fmt: (v) => v.toFixed(0) },
  { key: "share", label: "Penalty share", fmt: (v) => v.toFixed(2) },
  { key: "npg", label: "NPG", fmt: (v) => v.toFixed(2) },
  { key: "goals", label: "Goals", fmt: (v) => v.toFixed(2) },
  { key: "assists", label: "Assists", fmt: (v) => v.toFixed(2) },
  { key: "ga", label: "G+A", fmt: (v) => v.toFixed(2) },
  { key: "cs", label: "CS %", fmt: (v) => (v * 100).toFixed(0) },
  { key: "defcon", label: "Defcon %", fmt: (v) => (v * 100).toFixed(0) },
];

// Goals per 90 with a given share (website_plan.md "Player ratings"); test_export_site_data.py checks the pieces.
function goalsPer90(p, share) { return p.npg + share * p.team_att90 * p.conversion; }

const MINUTE_THRESHOLDS = [0, 30, 45, 60];  // 0 = no filter

const START_THRESHOLDS = [0, 25, 50, 75];
const PERCENT_STATS = ["defcon"];
const EDITED_STATS = ["npg", "assists", "defcon", "share"];

function ratingsPage(data) {
  let players = data.players;
  let starts = false;  // the local site shows start chances in place of minutes
  let held = null, order = [];  // as on Projections
  const id = (p) => `${p.name}|${p.team}`;
  const saved = store.get(EDITS_KEY);
  const fresh = saved && saved.generated === data.meta.generated_utc;
  const edits = fresh ? saved.edits : {};
  if (!fresh) store.set(EDITS_KEY, { generated: data.meta.generated_utc, edits });
  const state = { search: "", sortKey: "ga", sortAsc: false };
  const prices = players.map((p) => p.price);

  const render = () => { held = null; draw(); };
  const labels = Object.fromEntries(RATING_COLUMNS.map((c) => [c.key, c.label]));
  const cols = hideable(RATING_COLUMNS.map((c) => c.key), document.getElementById("r-restore"), (k) => labels[k], render, HIDDEN_KEY,
    PHONE ? PHONE_HIDDEN_RATINGS : []);
  const showSort = phoneSort(document.getElementById("r-sort"), state, render);
  const team = selectFilter(document.getElementById("r-team"), teamOptions(data.teams), render);
  const pos = selectFilter(document.getElementById("r-pos"), POSITIONS, render);
  const price = priceSlider(document.getElementById("r-price"), Math.min(...prices), Math.max(...prices), render);
  // Minutes filter (user, 2026-11-11): keep players whose expected minutes (the Minutes column) are above the threshold
  const minutesSelect = document.getElementById("r-mins");
  minutesSelect.innerHTML = MINUTE_THRESHOLDS.map((m) => `<option value="${m}">${m ? `Minutes over ${m}` : "All minutes"}</option>`).join("");
  minutesSelect.addEventListener("change", render);
  document.getElementById("r-search").addEventListener("input", (e) => { state.search = norm(e.target.value.trim()); render(); });
  const save = () => store.set(EDITS_KEY, { generated: data.meta.generated_utc, edits });
  const reset = document.getElementById("r-reset");
  reset.addEventListener("click", () => { for (const k of Object.keys(edits)) delete edits[k]; save(); render(); });

  const table = document.getElementById("r-table");
  table.addEventListener("click", (e) => {
    if (cols.click(e) || e.target.closest("input")) return;
    const th = e.target.closest("th[data-key]");
    if (!th) return;
    const key = th.dataset.key;
    if (state.sortKey === key) state.sortAsc = !state.sortAsc;
    else { state.sortKey = key; state.sortAsc = ["name", "pos", "team"].includes(key); }
    render();
  });
  const redraw = editing(table, (key, value) => {
    const [player, stat] = key.split("#");
    const p = players.find((x) => id(x) === player);
    window.Edits.change([{ stat, id: p.id, value: value !== null && PERCENT_STATS.includes(stat) ? value / 100 : value }]);
  });
  table.addEventListener("change", (e) => {
    const input = e.target.closest("input[data-player]");
    if (!input) return;
    const p = players.find((x) => id(x) === input.dataset.player);
    const v = Number(input.value.replace(",", "."));  // a text field, so the browser locale never adds a comma
    if (input.value.trim() === "" || !Number.isFinite(v) || Math.abs(v - p.share) < 1e-9) delete edits[id(p)];
    else edits[id(p)] = Math.max(0, v);
    save(); render();
  });

  function values(p) {
    const share = window.Edits ? p.share : edits[id(p)] ?? p.share;
    const goals = goalsPer90(p, share);
    return { minutes: starts ? p.start : p.minutes, share, npg: p.npg, goals, assists: p.assists, ga: goals + p.assists, cs: p.cs, defcon: p.defcon };
  }

  function draw() {
    showSort();
    reset.hidden = Object.keys(edits).length === 0;
    const [pLo, pHi] = price.range();
    const rows = players
      .filter((p) => team.has(p.team) && pos.has(p.pos) && p.price >= pLo && p.price <= pHi && (!state.search || norm(p.name).includes(state.search))
        && (!Number(minutesSelect.value) || (starts ? 100 * (p.start ?? 0) : p.minutes) > Number(minutesSelect.value)))
      .map((p) => ({ p, v: values(p) }));

    if (labels[state.sortKey] && !cols.shown().includes(state.sortKey)) { state.sortKey = "ga"; state.sortAsc = false; }
    const key = state.sortKey;
    const sortValue = (r) => ["name", "pos", "team", "price"].includes(key) ? r.p[key] : r.v[key] ?? -Infinity;
    rows.sort((a, b) => {
      const x = sortValue(a), y = sortValue(b);
      const c = typeof x === "string" ? x.localeCompare(y) : x - y;
      return (state.sortAsc ? c : -c) || b.v.ga - a.v.ga;
    });
    if (held) rows.sort((a, b) => (held.get(id(a.p)) ?? Infinity) - (held.get(id(b.p)) ?? Infinity) || 0);
    order = rows.map((r) => id(r.p));

    // Each column on its own scale, over the rows shown.
    const shownKeys = new Set(cols.shown());
    const shownCols = RATING_COLUMNS.filter((c) => shownKeys.has(c.key));
    const scales = Object.fromEntries(shownCols.map((c) => [c.key, Heatmap.scale(rows.map((r) => r.v[c.key]))]));
    const showPos = pos.all(), showTeam = team.all();  // no Pos / Team column when one position / team is selected
    let html = `<thead><tr><th class="rank">#</th>` + headerCell(state, "name", "Player", { cls: "left name" }) +
      (showPos ? headerCell(state, "pos", "Pos", { cls: "fold" }) : "") +
      (showTeam ? headerCell(state, "team", "Team", { cls: "fold" }) : "") + headerCell(state, "price", "Price", { cls: "fold" }) +
      shownCols.map((c) => headerCell(state, c.key, c.label, { cls: "stat", extra: cols.x(c.key, c.label) })).join("") +
      "</tr></thead><tbody>";
    rows.forEach(({ p, v }, n) => {
      html += `<tr><td class="rank">${n + 1}</td>${playerCell(p)}${showPos ? `<td class="fold">${p.pos}</td>` : ""}` +
        `${showTeam ? `<td class="fold">${p.team}</td>` : ""}<td class="fold">${p.price.toFixed(1)}</td>`;
      for (const c of shownCols) {
        const value = v[c.key];
        const bg = Heatmap.colour(value, scales[c.key]);
        const model = p.model ? { ...values({ ...p, ...p.model }) }[c.key] : undefined;
        const from = value === null || value === undefined || model === undefined || model === null ? null : movedFrom(c.fmt(value), c.fmt(model));
        if (value !== null && value !== undefined && EDITED_STATS.includes(c.key) && canEdit() && p.id) {
          html += editCell(`${id(p)}#${c.key}`, c.fmt(value), { model: from ?? undefined, background: bg });
        } else if (c.key === "share" && !window.Edits) {
          const edited = id(p) in edits;
          html += `<td class="edit${edited ? " edited" : ""}" style="background:${bg}" title="${edited ? `Model: ${p.share.toFixed(2)}` : "Edit to test a different share"}">` +
            `<input type="text" inputmode="decimal" value="${value.toFixed(2)}" data-player="${esc(id(p))}"></td>`;
        } else if (value === null || value === undefined) {
          html += `<td class="blank">–</td>`;
        } else {
          html += `<td${from === null ? "" : ` class="moved" title="Model: ${from}"`} style="background:${bg}">${c.fmt(value)}</td>`;
        }
      }
      html += "</tr>";
    });
    table.innerHTML = html + "</tbody>";
  }

  draw();
  return {
    update(fresh, hold) {
      players = fresh.players;
      if (!starts && players.some((p) => typeof p.start === "number")) {
        starts = true;
        const column = RATING_COLUMNS.find((c) => c.key === "minutes");
        column.label = labels.minutes = "Start %";
        column.fmt = (v) => (100 * v).toFixed(0);
        minutesSelect.innerHTML = START_THRESHOLDS.map((m) => `<option value="${m}">${m ? `Start over ${m}%` : "All players"}</option>`).join("");
      }
      held = hold ? new Map(order.map((k, n) => [k, n])) : null;
      redraw(draw);
    },
  };
}

// ── Team ratings ─────────────────────────────────────────────────────────────
// A small sortable heatmap table with a rank column (1 = first row in the current order). Columns are
// {key, label, fmt, lowerBetter, heat, edit}; each heat column on its own scale. Sorting a column puts its best first.
// An `edit` column is editable on the local site.
function rankedTable(table, rows, columns, sortKey, sortable = true) {
  const state = { key: sortKey, asc: false };
  const redraw = editing(table, (key, value) => {
    const [team, stat] = key.split("#");
    window.Edits.change([{ stat, team, value }]);
  });
  const cell = (r, c, background) => {
    const text = c.fmt(r[c.key]), from = r.model && c.key in r.model ? movedFrom(text, c.fmt(r.model[c.key])) : null;
    if (c.edit && canEdit()) return editCell(`${r.team}#${c.key}`, text, { model: from ?? undefined, background });
    return `<td${from === null ? "" : ` class="moved" title="Model: ${from}"`}${background ? ` style="background:${background}"` : ""}>${text}</td>`;
  };
  const textKeys = new Set(columns.filter((c) => !c.fmt).map((c) => c.key));
  function draw() {
    const col = columns.find((c) => c.key === state.key);
    const better = col.lowerBetter ? 1 : -1;
    const sorted = [...rows].sort((a, b) => {
      const x = a[state.key], y = b[state.key];
      const c = textKeys.has(state.key) ? String(x).localeCompare(String(y)) : (x - y) * better;
      return state.asc ? -c : c;
    });
    const scales = Object.fromEntries(columns.filter((c) => c.heat).map((c) => [c.key, Heatmap.scale(rows.map((r) => r[c.key]), c.lowerBetter)]));
    let html = `<thead><tr><th class="rank">#</th>` + columns.map((c) =>
      `<th data-key="${c.key}" class="${c.fmt ? "" : "left"}${sortable ? "" : " fixed"}${sortable && state.key === c.key ? " sorted" + (state.asc ? " asc" : "") : ""}"><span class="h">${c.label}</span></th>`).join("") +
      "</tr></thead><tbody>";
    sorted.forEach((r, n) => {
      html += `<tr><td class="rank">${n + 1}</td>` + columns.map((c) => !c.fmt ? `<td class="left">${esc(r[c.key])}</td>`
        : cell(r, c, c.heat ? Heatmap.colour(r[c.key], scales[c.key]) : "")).join("") + "</tr>";
    });
    table.innerHTML = html + "</tbody>";
  }
  if (sortable) table.addEventListener("click", (e) => {
    const th = e.target.closest("th[data-key]");
    if (!th) return;
    if (state.key === th.dataset.key) state.asc = !state.asc;
    else { state.key = th.dataset.key; state.asc = textKeys.has(state.key); }
    draw();
  });
  draw();
  return { update(fresh) { rows = fresh; redraw(draw); } };
}

function teamsPage(data) {
  const f2 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2), f1 = (v) => v.toFixed(1);
  const ratings = rankedTable(document.getElementById("t-ratings"), data.ratings, [
    { key: "name", label: "Team" },
    { key: "attack", label: "Attack", fmt: f2, heat: true, edit: true },
    { key: "defense", label: "Defense", fmt: f2, heat: true, lowerBetter: true, edit: true },
    { key: "overall", label: "Overall", fmt: f2, heat: true },
  ], "overall");
  const table = rankedTable(document.getElementById("t-table"), data.table, [
    { key: "name", label: "Team" },
    { key: "Predicted_Points", label: "Predicted points", fmt: f1, heat: true },
  ], "Predicted_Points", false);
  return { update(fresh) { ratings.update(fresh.ratings); table.update(fresh.table); } };
}

// ── Fixtures (fixture ticker) ────────────────────────────────────────────────
// Each cell's value: Overall = gf + clean-sheet chance, Attack = gf, Defense = clean-sheet chance (exp(−ga), as the
// points model). None is ever negative, so a double always adds: in FPL two matches beat one, whatever the opponents.
const csChance = (f) => Math.exp(-f.ga);
const FIXTURE_MODES = {
  overall: { label: "Overall", value: (f) => f.gf + csChance(f), lowerBetter: false,
             note: "As the fixture-ticker images: the goals an average team would score v that opponent at that venue, plus its chance of a clean sheet. A double gameweek counts both matches." },
  attack: { label: "Attack", value: (f) => f.gf, lowerBetter: false,
            note: "Opposition defence: the goals an average team would score v that opponent at that venue (fixtures for attackers). A double gameweek counts both matches." },
  defense: { label: "Defense", value: csChance, lowerBetter: false,
             note: "Opposition attack: an average team's chance of a clean sheet v that opponent at that venue (fixtures for defenders and keepers). A double gameweek counts both chances." },
};

function fixturesPage(data, deadlines) {
  const rounds = data.meta.rounds;  // every exported week; values are indexed by it
  const names = Object.fromEntries(data.ratings.map((r) => [r.team, r.name]));
  const modeSelect = document.getElementById("f-mode");
  modeSelect.innerHTML = Object.entries(FIXTURE_MODES).map(([k, m]) => `<option value="${k}">${m.label}</option>`).join("");
  modeSelect.addEventListener("change", () => draw());
  const weekKeys = openRounds(rounds, deadlines).map(String);
  const weeks = hideable(weekKeys, document.getElementById("f-restore"), (k) => `GW${k}`, () => draw(), null,
    PHONE ? weekKeys.slice(PHONE_WEEKS) : []);
  const table = document.getElementById("f-table");
  table.addEventListener("click", (e) => weeks.click(e));

  function draw() {
    const m = FIXTURE_MODES[modeSelect.value];
    const shown = weeks.shown().map((r) => rounds.indexOf(Number(r)));
    const rows = data.fixtures.map((t) => {
      // A match FPL Review isn't sure is played that gameweek counts at its chance p.
      const values = shown.map((i) => t.weeks[i].length ? t.weeks[i].reduce((a, f) => a + (f.p ?? 1) * m.value(f), 0) : null);
      return { t, values, total: values.reduce((a, v) => a + (v ?? 0), 0) };
    });
    rows.sort((a, b) => m.lowerBetter ? a.total - b.total : b.total - a.total);
    // Scaled over single matches: a double's sum would take the green end and leave the easiest matches yellow.
    const matches = rows.flatMap((r) => shown.flatMap((i) => r.t.weeks[i].map(m.value)));
    const weekScale = Heatmap.scale(matches, m.lowerBetter);
    const totalScale = Heatmap.scale(rows.map((r) => r.total), m.lowerBetter);

    let html = `<thead><tr><th class="left name">Team</th>` +
      shown.map((i) => `<th class="wk">${weeks.x(String(rounds[i]), `GW${rounds[i]}`)}<span class="h">GW${rounds[i]}</span></th>`).join("") +
      `<th class="wk"><span class="h">Total</span></th></tr></thead><tbody>`;
    for (const r of rows) {
      html += `<tr><td class="left name"><span class="off-phone">${esc(names[r.t.team] || r.t.team)}</span>` +
        `<span class="on-phone">${esc(r.t.team)}</span></td>`;
      shown.forEach((i, j) => {
        const games = r.t.weeks[i];
        if (!games.length) { html += `<td class="fx blank" title="Blank gameweek">–</td>`; return; }
        const chance = (f) => f.p === undefined ? "" : `, ${Math.round(100 * f.p)}% to be played this gameweek`;
        const tip = games.map((f) => `${f.opp} (${f.venue}), average team: ${f.gf.toFixed(2)} goals for, ${f.ga.toFixed(2)} against, clean sheet ${Math.round(100 * csChance(f))}%${chance(f)}`).join("\n");
        if (games.some((f) => f.p !== undefined)) {
          // Split: each match in its own colour, an unconfirmed one with its chance under it.
          const parts = games.map((f) => `<span class="part" style="background:${Heatmap.colour(m.value(f), weekScale)}">` +
            `<span class="opp">${f.opp.toLowerCase()} (${f.venue})</span>` +
            (f.p === undefined ? "" : `<span class="chance">${Math.round(100 * f.p)}%</span>`) + `</span>`).join("");
          html += `<td class="fx split" title="${esc(tip)}"><span class="parts">${parts}</span></td>`;
          return;
        }
        const label = games.map((f) => `<span class="opp">${f.opp.toLowerCase()} (${f.venue})</span>`).join("");
        const dgw = games.length > 1 ? `<sup class="dgw">×${games.length}</sup>` : "";
        html += `<td class="fx" title="${esc(tip)}" style="background:${Heatmap.colour(r.values[j], weekScale)}">${label}${dgw}</td>`;
      });
      html += `<td class="total" style="background:${Heatmap.colour(r.total, totalScale)}">${r.total.toFixed(2)}</td></tr>`;
    }
    table.innerHTML = html + "</tbody>";
  }
  draw();
  return { update(fresh) { data = fresh; draw(); } };
}

// ── Start ────────────────────────────────────────────────────────────────────
showView();
const loadError = (ids, what) => (err) => {
  for (const id of ids) {
    document.getElementById(id).innerHTML =
      `<p class="note">Could not load the ${what} (${esc(err.message)}). Run <code>python run_site_export.py</code>.</p>`;
  }
};
const pagesLoaded = [Promise.all([fetchJson("data/projections.json"), deadlinesLoaded])
  .then(([data, deadlines]) => { showUpdated(data.meta, deadlines); return [["projections", projectionsPage(data, deadlines)]]; })
  .catch(loadError(["view-projections"], "projections")),
fetchJson("data/ratings.json").then((data) => [["ratings", ratingsPage(data)]]).catch(loadError(["view-ratings"], "player ratings")),
Promise.all([fetchJson("data/teams.json"), deadlinesLoaded])
  .then(([data, deadlines]) => [["teams", teamsPage(data)], ["teams", fixturesPage(data, deadlines)]])
  .catch(loadError(["view-teams", "view-fixtures"], "team data"))];

// The local site's edits (edits.js, loaded after this file): draw every page again with the recalculated figures.
window.addEventListener("DOMContentLoaded", async () => {
  if (!window.Edits) return;
  const pages = (await Promise.all(pagesLoaded)).filter(Boolean).flat();
  let latest = 0;
  window.Edits.onChange(async (hold) => {
    const turn = latest += 1;
    const names = [...new Set(pages.map(([name]) => name))];
    const fresh = Object.fromEntries(await Promise.all(names.map(async (name) => [name, await fetchJson(`data/${name}.json`)])));
    if (turn === latest) for (const [name, page] of pages) page.update(fresh[name], hold);
    if (window.Planner) await window.Planner.refresh();
    if (window.SolverLink) window.SolverLink.edited();
  });
  window.Edits.start();
});
