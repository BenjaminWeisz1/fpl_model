// Solver page (website_plan.md step 5, §228). Talks to site/server.py's /api/solver/* routes, which run
// fpl_model/optimizer/solver_jobs.py: load a squad (FPL team ID, plus changes made this week), pick the horizon, the
// solve mode and any fixed chip weeks or forced decisions, run one background solve, and draw the replay-checked plan
// (plan.json, §282): the coming gameweek's moves and XI, then every week's squad as a heatmap.
// On the public site (§283) build_public_site sets window.SOLVER_API = {api, solve}: the two Cloud Run services
// (fpl_model/optimizer/cloud_service.py). A solve there is one streamed request (NDJSON events) instead of a background
// job and polling; closing it (Cancel, or leaving the page) stops the solve.
"use strict";

(function () {
  const root = document.getElementById("view-solver");
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const plain = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
  const two = (n) => String(Math.floor(n)).padStart(2, "0");
  const clock = (s) => (s >= 3600 ? `${Math.floor(s / 3600)}:${two((s % 3600) / 60)}` : `${Math.floor(s / 60)}`) + `:${two(s % 60)}`;
  const keep = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage off */ } },
  };
  const API = window.SOLVER_API || null;  // the cloud services on the public site; null on the local site
  const url = (path) => (API ? (path === "/api/solver/solve" ? API.solve : API.api) : "") + path;
  const post = (path, body) => fetch(url(path), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => r.json());
  const SOLVES_AT_ONCE = API && API.solves_at_once;  // set by the deploy (tools/deploy_solver.py SERVICES)
  // Cloud Run's own "busy" reply carries no CORS headers, so the page can't tell it from a failed connection (§283).
  const longest = () => Math.ceil(Math.max(...state.modes.map((m) => m.solver_s || 0)) / 60);
  const unreachable = () => `Both solvers are probably busy: ${SOLVES_AT_ONCE} solves can run at a time, and a Deep solve can ` +
    `take up to ${longest()} minutes. Try again in a few minutes. (Or the solver couldn't be reached.)`;

  let state = null;       // /api/solver/state
  let loaded = null;      // /api/solver/team result
  let base = [];          // the loaded squad's player ids before this week's changes
  let made = [];          // transfers already made this week, {out, in}: FPL hides them until the deadline (§324)
  let unsaved = false;    // changes entered but not yet applied to the squad
  const hold = [], avoid = [], moves = [];
  const when = new Map();  // player id -> "week" (this week only) or "every" (every planned week); §322
  let polling = null;
  let mode = null;        // the chosen solve mode
  let request = null;     // the solve request behind the plans on screen; another plan repeats it (§325)
  let plans = [];         // the plans made for it, {plan, finished}, in the order they were made
  let showing = 0;        // the one on screen
  let adding = false;     // the running solve is for another plan, so the ones already made stay on screen
  let drawn = null;       // the finished run whose plan is on screen ("started:status")
  let following = false;  // a run started, or seen running, since this page opened; the page opens blank otherwise
  let streaming = null;   // the cloud solve's AbortController while it runs

  const player = (id) => state.players.find((p) => p.id === id);
  const label = (p) => `${p.name} (${p.team} ${p.pos})`;
  const weeks = () => state.gws.slice(0, Number($("s-horizon").value));

  function notice(id, message, kind = "error") {
    const box = $(id);
    box.textContent = message || "";
    box.className = `s-notice ${kind}`;
    box.hidden = !message;
  }

  // ── Player picker (hold / avoid / moves) ──────────────────────────────────
  function picker(placeholder, onPick, initial, offered = () => true) {
    const wrap = document.createElement("div");
    wrap.className = "s-pick";
    wrap.innerHTML = `<input type="search" placeholder="${esc(placeholder)}"><div class="s-list"></div>`;
    const input = wrap.querySelector("input"), list = wrap.querySelector(".s-list");
    if (initial) input.value = label(initial);
    let shown = [], active = -1;
    const owned = () => new Set(loaded ? loaded.squad.map((p) => p.id) : []);
    function draw() {
      const term = plain(input.value.trim()), mine = owned();
      shown = state.players.filter((p) => offered(p) && (!term || plain(`${p.name} ${p.team}`).includes(term)));
      shown.sort((a, b) => (mine.has(b.id) - mine.has(a.id)) || b.xp - a.xp);
      shown = shown.slice(0, 40);
      active = -1;
      list.innerHTML = shown.map((p, i) => `<div class="s-opt" data-i="${i}"><span>${esc(p.name)}${mine.has(p.id) ? " ★" : ""}</span>` +
        `<small>${esc(p.team)} ${p.pos} £${p.price.toFixed(1)} · ${p.xp.toFixed(1)} xP</small></div>`).join("");
      list.classList.toggle("open", shown.length > 0);
    }
    function choose(p) { list.classList.remove("open"); onPick(p, input); }
    function mark() {
      [...list.children].forEach((row, i) => row.classList.toggle("active", i === active));
      if (list.children[active]) list.children[active].scrollIntoView({ block: "nearest" });
    }
    list.addEventListener("mousedown", (e) => {
      const row = e.target.closest(".s-opt");
      if (row) { e.preventDefault(); choose(shown[Number(row.dataset.i)]); }
    });
    input.addEventListener("focus", () => { input.select(); draw(); });
    input.addEventListener("input", () => { if (input.value === "") onPick(null, input); draw(); });
    input.addEventListener("blur", () => list.classList.remove("open"));
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { active = Math.min(active + 1, shown.length - 1); mark(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); mark(); e.preventDefault(); }
      else if (e.key === "Enter" && shown.length) { choose(shown[Math.max(active, 0)]); e.preventDefault(); }
      else if (e.key === "Escape") list.classList.remove("open");
    });
    return wrap;
  }

  function drawChosen(box, ids) {
    const scope = (id, key, text) => `<button type="button" data-when="${key}" data-for="${id}" class="${when.get(id) === key ? "on" : ""}" ` +
      `aria-pressed="${when.get(id) === key}">${text}</button>`;
    box.innerHTML = ids.length ? ids.map((id) => `<span class="s-tag"><span class="s-tag-name">${esc(label(player(id)))}</span>` +
      `<span class="s-when" role="group" aria-label="When">${scope(id, "week", "this week")}${scope(id, "every", "every week")}</span>` +
      `<button data-id="${id}" title="Remove" aria-label="Remove">×</button></span>`).join("")
      : `<span class="label">None</span>`;
  }
  function addTo(ids, other, box, otherBox, scope) {
    return (p, input) => {
      if (!p) return;
      if (!ids.includes(p.id)) { ids.push(p.id); when.set(p.id, scope); }
      if (other.includes(p.id)) other.splice(other.indexOf(p.id), 1);
      input.value = "";
      drawChosen(box, ids); drawChosen(otherBox, other);
    };
  }

  function drawMoves() {
    const box = $("s-moves");
    if (!moves.length) { box.innerHTML = `<span class="label">None: the planner chooses every transfer.</span>`; return; }
    box.replaceChildren(...moves.map((move) => {
      const row = document.createElement("div");
      row.className = "s-move";
      const gw = document.createElement("select");
      gw.innerHTML = weeks().map((w) => `<option value="${w}" ${w === move.gw ? "selected" : ""}>GW${w}</option>`).join("");
      if (!weeks().includes(move.gw)) move.gw = weeks()[0];
      gw.addEventListener("change", () => { move.gw = Number(gw.value); });
      const side = (key, text) => picker(text, (p, input) => { move[key] = p ? p.id : null; if (p) input.value = label(p); },
        move[key] ? player(move[key]) : null);
      const x = document.createElement("button");
      x.className = "link"; x.textContent = "remove";
      x.addEventListener("click", () => { moves.splice(moves.indexOf(move), 1); drawMoves(); });
      row.append(gw, side("out", "Transfer out"), side("in", "Transfer in"), x);
      return row;
    }));
  }

  // ── Squad ─────────────────────────────────────────────────────────────────
  // Rebuild the squad for a team ID, with the changes the user entered; true if it loaded.
  async function fetchTeam(body, messageBox) {
    notice(messageBox, "Loading…", "info");
    try {
      const result = await post("/api/solver/team", body);
      if (!result.ok) { notice(messageBox, result.message); return false; }
      loaded = result;
    } catch (error) {
      notice(messageBox, `Lost contact with the server: ${error.message}`);
      return false;
    }
    notice(messageBox, "");
    return true;
  }

  function squadReady() {
    unsaved = false;
    $("s-plan-card").classList.remove("s-locked");
    notice("s-team-msg", (loaded.warnings || []).join("\n"), "warn");
    drawSquad();
    drawChips();
    $("s-run").disabled = Boolean(streaming);
  }

  async function loadTeam() {
    const id = $("s-id").value.trim();
    keep.set("solver.id", id);
    if (!await fetchTeam({ id }, "s-team-msg")) return;
    base = loaded.squad.map((p) => p.id);
    made = [];
    $("s-bank").value = "";
    $("s-chip-now").innerHTML = `<option value="">none</option>` + state.chips.filter((c) => loaded.chips_now.includes(c.key))
      .map((c) => `<option value="${c.key}">${esc(c.label)}</option>`).join("");
    notice("s-changes-msg", "");
    drawMade();
    squadReady();
  }

  async function applyChanges() {
    const text = $("s-bank").value.trim().replace(/^£/, "").replace(/m$/i, "").replace(",", ".");
    if (text && !/^\d+(\.\d)?$/.test(text)) { notice("s-changes-msg", "Enter the bank in £m, like 1.5."); return false; }
    if (made.some((m) => !m.out || !m.in)) { notice("s-changes-msg", "Each transfer needs a player out and a player in."); return false; }
    const changes = { moves: made.map((m) => ({ ...m })), bank: text ? Math.round(Number(text) * 10) : null, chip: $("s-chip-now").value || null };
    if (!await fetchTeam({ id: loaded.team.team_id, changes }, "s-changes-msg")) return false;
    squadReady();
    notice("s-changes-msg", "Squad updated.", "info");
    return true;
  }

  function changed() { unsaved = true; notice("s-changes-msg", ""); }

  function drawMade() {
    $("s-made").replaceChildren(...made.map((move) => {
      const row = document.createElement("div");
      row.className = "s-move s-made";
      const others = (key) => made.filter((m) => m !== move).map((m) => m[key]);
      const side = (key, text, offered) => picker(text, (p, input) => { move[key] = p ? p.id : null; if (p) input.value = label(p); changed(); },
        move[key] ? player(move[key]) : null, offered);
      const position = (id) => (id ? player(id).pos : null);
      const x = document.createElement("button");
      x.className = "link"; x.textContent = "remove";
      x.addEventListener("click", () => { made.splice(made.indexOf(move), 1); changed(); drawMade(); });
      row.append(
        side("out", "Player out", (p) => (base.includes(p.id) || others("in").includes(p.id)) && !(move.in && position(move.in) !== p.pos)),
        side("in", "Player in", (p) => p.id !== move.out && !others("in").includes(p.id) && !(base.includes(p.id) && !others("out").includes(p.id)) && !(move.out && position(move.out) !== p.pos)), x);
      return row;
    }));
  }

  function drawSquad() {
    const s = loaded;
    $("s-squad-head").innerHTML = `<b>${esc(s.source)}</b> · ${s.fts} free transfer${s.fts === 1 ? "" : "s"}` +
      (s.made ? ` (${s.made} already made this week)` : "") + ` · bank £${s.bank.toFixed(1)}m`;
    $("s-squad").innerHTML = `<thead><tr><th class="left">Pos</th><th class="left">Player</th><th class="left">Team</th>` +
      `<th>Sell</th><th>Now</th><th>xP GW${state.gws[0]}–${state.gws[state.gws.length - 1]}</th></tr></thead><tbody>` +
      s.squad.map((p) => `<tr><td class="left">${p.pos}</td><td class="left">${esc(p.name)}</td><td class="left">${esc(p.team)}</td>` +
        `<td>${p.sell.toFixed(1)}</td><td>${p.now.toFixed(1)}</td><td>${p.xp.toFixed(1)}</td></tr>`).join("") + "</tbody>";
    $("s-squad-wrap").hidden = false;
  }

  // ── Settings ──────────────────────────────────────────────────────────────
  function drawChips() {
    const open = loaded ? loaded.chip_weeks : {};
    const shown = new Set(weeks());
    $("s-chips").innerHTML = state.chips.map((c) => {
      const options = (open[c.key] || []).filter((w) => shown.has(w));
      const played = loaded && loaded.chip === c.key;  // already played this week: fixed, not a choice
      const select = $(`s-chip-${c.key}`);
      const old = select && !select.dataset.played ? select.value : "";
      if (played) return `<label>${esc(c.label)} <select id="s-chip-${c.key}" data-played="1" disabled><option value="${state.gws[0]}">GW${state.gws[0]} (played)</option></select></label>`;
      return `<label>${esc(c.label)} <select id="s-chip-${c.key}" ${options.length ? "" : "disabled"}>` +
        `<option value="">${options.length ? "none" : loaded ? "not available" : "load a squad"}</option>` +
        options.map((w) => `<option value="${w}" ${String(w) === old ? "selected" : ""}>GW${w}</option>`).join("") + `</select></label>`;
    }).join("");
  }

  function drawMode() {
    $("s-mode").querySelectorAll("[data-mode]").forEach((b) => {
      b.classList.toggle("on", b.dataset.mode === mode);
      b.setAttribute("aria-checked", String(b.dataset.mode === mode));
    });
    $("s-mode-note").textContent = MODE_NOTES[mode] || "";
    drawEstimate();
  }

  // The time beside the Solve button: this mode at this horizon (solve_modes.RUN_MINUTES, §320). An older server
  // without per-horizon times shows the mode's own sentence.
  function drawEstimate() {
    const m = state.modes.find((x) => x.name === mode);
    const h = Number($("s-horizon").value);
    const range = m.minutes && m.minutes[String(h)];
    let time = m.measured;
    if (range) {
      const [low, high] = range;
      time = high < 0.9 ? "under a minute" : high <= 1.5 ? "about a minute"
        : `about ${Math.max(1, Math.round(low))}–${Math.round(high)} minutes`;
    }
    $("s-est").innerHTML = `<b>${esc(modeName(mode))}</b>, ${h} week${h === 1 ? "" : "s"}: ${esc(time)}`;
  }

  // ── Run and progress ──────────────────────────────────────────────────────
  async function run() {
    notice("s-run-msg", "");
    if (unsaved && !await applyChanges()) {
      $("s-changes").open = true;
      notice("s-run-msg", "This week's changes in step 1 couldn't be added to your squad: fix them there first.");
      return;
    }
    if (moves.some((m) => !m.out && !m.in)) { notice("s-run-msg", "Each planned move needs a transfer out or a transfer in."); return; }
    const chips = Object.fromEntries(state.chips.map((c) => [c.key, $(`s-chip-${c.key}`).value ? Number($(`s-chip-${c.key}`).value) : null]));
    const body = { team: loaded.team, horizon: Number($("s-horizon").value), mode, chips,
                   hold: hold.filter((id) => when.get(id) === "every"), hold_week: hold.filter((id) => when.get(id) !== "every"),
                   avoid: avoid.filter((id) => when.get(id) === "every"), avoid_week: avoid.filter((id) => when.get(id) !== "every"),
                   moves: moves.map((m) => ({ ...m })), prices: $("s-prices").checked };
    request = body; plans = []; adding = false;
    submit(body);
  }

  // One more plan for the same squad and settings, different from every plan already made (alternatives.py).
  function another() {
    if (!request || !plans.length) return;
    adding = true;
    notice("s-run-msg", "");
    submit({ ...request, previous: plans.map(({ plan }) => plan.weeks.map((w) => ({ gw: w.gw, in: w.in, out: w.out, lineup: w.lineup }))) });
  }

  async function submit(body) {
    if (API) { runStream(body); return; }
    const result = await post("/api/solver/solve", body);
    if (!result.ok) { notice("s-run-msg", result.message); return; }
    $("s-result").hidden = !adding;
    drawn = null;
    following = true;
    poll();
    setTimeout(() => $("s-progress").scrollIntoView({ behavior: "smooth", block: "start" }), 300);
  }

  // A phone that sleeps or leaves the page closes the solve's request and its plan is lost (§283), so the screen is kept
  // on while a cloud solve runs (Screen Wake Lock; browsers without it just skip this). The browser drops the lock when
  // the page is hidden, so it is asked for again when the page is shown while the solve still runs.
  const awake = {
    lock: null,
    async on() {
      if (!("wakeLock" in navigator) || document.visibilityState !== "visible") return;
      try { this.lock = await navigator.wakeLock.request("screen"); } catch { this.lock = null; }
    },
    off() { if (this.lock) this.lock.release().catch(() => {}); this.lock = null; },
  };
  document.addEventListener("visibilitychange", () => { if (streaming && document.visibilityState === "visible") awake.on(); });

  // The cloud solve: one request whose response streams start / progress / ping / done / failed events (cloud_service.py).
  // The page keeps its own job record in the shape drawJob() reads from the local server's polling.
  async function runStream(body) {
    const controller = new AbortController();
    streaming = controller;
    const m = state.modes.find((x) => x.name === body.mode);
    const job = { status: "running", mode: body.mode, horizon: body.horizon, started: Date.now() / 1000, elapsed_s: 0,
                  limit_s: m.limit_s, progress: "Connecting to the solver" };
    $("s-result").hidden = !adding;
    drawn = null;
    following = true;
    drawJob(job);
    setTimeout(() => $("s-progress").scrollIntoView({ behavior: "smooth", block: "start" }), 300);
    const tick = setInterval(() => { job.elapsed_s = Math.round(Date.now() / 1000 - job.started); drawJob(job); }, 1000);
    awake.on();
    $("s-keep").hidden = false;
    try {
      const response = await fetch(url("/api/solver/solve"), { method: "POST", headers: { "Content-Type": "application/json" },
                                                                body: JSON.stringify(body), signal: controller.signal });
      if (!response.ok) {
        const reply = await response.json().catch(() => ({}));
        if (response.status === 429) job.busy = true;
        throw new Error(reply.message || (response.status === 429 ? unreachable() : `The solver answered HTTP ${response.status}.`));
      }
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += value;
        let end;
        while ((end = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, end).trim();
          buffer = buffer.slice(end + 1);
          if (!line) continue;
          const event = JSON.parse(line);
          if (event.event === "start") job.limit_s = event.limit_s;
          else if (event.event === "progress") job.progress = event.text;
          else if (event.event === "done") Object.assign(job, { status: "done", plan: event.plan });
          else if (event.event === "failed") Object.assign(job, { status: "failed", message: event.message });
        }
      }
      if (job.status === "running") Object.assign(job, { status: "failed", message: "The connection to the solver closed before the plan arrived." });
    } catch (error) {
      if (controller.signal.aborted) {
        // Cloud Run doesn't pass a closed request on to the solver (§283), so the solve runs to its end there.
        const minutes = Math.max(1, Math.ceil((job.limit_s - (Date.now() / 1000 - job.started)) / 60));
        Object.assign(job, { status: "failed", left: true, message: `The solve still runs to its end on the solver, ` +
          `within ${minutes} minute${minutes === 1 ? "" : "s"}; until then it may be busy for others. Its plan won't be shown here.` });
      } else {
        Object.assign(job, { status: "failed", busy: job.busy || error instanceof TypeError,
                             message: error instanceof TypeError ? unreachable() : error.message });
      }
    } finally {
      clearInterval(tick);
      streaming = null;
      awake.off();
      $("s-keep").hidden = true;
    }
    job.finished = Date.now() / 1000;
    job.elapsed_s = Math.round(job.finished - job.started);
    drawJob(job);
  }

  function poll() {
    clearTimeout(polling);
    fetch("/api/solver/job", { cache: "no-store" }).then((r) => r.json()).then((job) => {
      drawJob(job);
      if (job.status === "running") polling = setTimeout(poll, 1000);
    }).catch(() => { polling = setTimeout(poll, 3000); });
  }

  const modeName = (m) => `${m[0].toUpperCase()}${m.slice(1)}`;

  function drawJob(job) {
    const running = job.status === "running";
    if (running) following = true;
    if (!following) return;
    $("s-run").disabled = $("s-another").disabled = running || !loaded;
    $("s-progress").hidden = job.status === "idle";
    if (job.status === "idle") return;
    const share = Math.min(1, (job.elapsed_s || 0) / job.limit_s);
    const kept = job.status === "done" || ((job.status === "stopped" || job.status === "failed") && job.partial);
    $("s-progress-text").innerHTML = running
      ? `<b>Solving</b> · ${esc(modeName(job.mode))}, ${job.horizon} week${job.horizon === 1 ? "" : "s"} · ` +
        `${esc(job.progress || "")} · ${clock(job.elapsed_s || 0)} <span class="label">(stops at ${clock(job.limit_s)})</span>`
      : job.status === "done" ? `<b>Done</b> in ${clock(job.elapsed_s)}. The plan below passed the replay check.`
      : kept ? `<b>Stopped</b> after ${clock(job.elapsed_s || 0)}; the plan solved before it stopped is below, replay-checked.`
      : job.left ? `<b>Stopped watching</b> after ${clock(job.elapsed_s || 0)}.`
      : job.busy ? `<b>Not started</b>: no solver was free.`
      : `<b>Failed</b> after ${clock(job.elapsed_s || 0)}.`;
    $("s-bar").style.width = `${(running ? share : 1) * 100}%`;
    $("s-bar").className = `s-bar ${job.status === "stopped" ? "done" : job.status}`;
    $("s-cancel").hidden = !running;
    notice("s-run-msg", job.status === "failed" ? job.message : "", job.left || job.busy ? "info" : "error");
    const key = `${job.started}:${job.status}`;
    if (kept && drawn !== key) { drawn = key; showPlan(job); }
    else if (running && !adding) $("s-result").hidden = true;
  }

  // ── The plan ──────────────────────────────────────────────────────────────
  // Fixtures for the cells' tooltips and double/blank marks, from Projections' data (keyed by FPL id; by name
  // and club for data exported before it carried ids, where namesakes such as "C. Palmer" don't match).
  let fixtures = null;
  function loadFixtures() {
    if (fixtures) return Promise.resolve(fixtures);
    return fetch("data/projections.json", { cache: "no-store" }).then((r) => r.json()).then((d) => {
      fixtures = { rounds: d.meta.rounds, byId: new Map(d.players.filter((p) => p.id).map((p) => [p.id, p])),
                   byKey: new Map(d.players.map((p) => [`${p.name}|${p.team}`, p])) };
      return fixtures;
    }).catch(() => ({ rounds: [], byId: new Map(), byKey: new Map() }));
  }

  async function showPlan(job) {
    let plan = job.plan;  // the cloud solve's plan came in its stream
    try {
      if (plan) {
        await loadFixtures();
      } else {
        const [response] = await Promise.all([fetch("/api/solver/plan", { cache: "no-store" }), loadFixtures()]);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        plan = await response.json();
      }
    } catch (error) {
      notice("s-run-msg", `The plan could not be read: ${error.message}`);
      return;
    }
    if (!adding) plans = [];
    plans.push({ plan, finished: job.finished });
    showNumber(plans.length - 1);
    $("s-result").hidden = false;
  }

  const points = (plan) => sum(plan.weeks.map((w) => w.xp));

  function showNumber(i) {
    showing = i;
    const { plan, finished } = plans[i], where = plan.differs_in;
    drawPlan(plan, { finished });
    $("s-tabs").hidden = plans.length < 2;
    $("s-tabs").innerHTML = plans.map((p, k) => {
      const d = points(p.plan) - points(plans[0].plan);
      return `<button type="button" class="chip${k === i ? " on" : ""}" data-plan="${k}" aria-pressed="${k === i}">Plan ${k + 1} ` +
        `<small>${points(p.plan).toFixed(1)} pts${k ? ` (${signed(d)})` : ""}</small></button>`;
    }).join("");
    $("s-another-wrap").hidden = !request || !where;
    if (where) {
      $("s-another-note").textContent = `Same squad and settings as Plan 1, but ` +
        (where.by === "lineup" ? `a different GW${where.gw} starting XI` : `different GW${where.gw} transfers`) +
        ` from every plan so far. Takes about as long as the first.`;
    }
  }

  const POS_NAMES = { G: "Goalkeepers", D: "Defenders", M: "Midfielders", F: "Forwards" };
  const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;
  const money = (v) => `£${v.toFixed(1)}m`;
  const sum = (xs) => xs.reduce((a, b) => a + b, 0);

  function drawPlan(plan, job) {
    const P = (id) => plan.players[id];
    const gws = plan.gws, weeks = plan.weeks, now = weeks[0];
    const span = gws.length > 1 ? `GW${gws[0]}–${gws[gws.length - 1]}` : `GW${gws[0]}`;
    const fix = (id, i) => {
      const f = fixtures && (fixtures.byId.get(Number(id)) || fixtures.byKey.get(`${P(id).name}|${P(id).team}`));
      const j = f ? fixtures.rounds.indexOf(gws[i]) : -1;
      return j < 0 ? null : { count: f.fixtures[j], opponents: f.opponents[j] };
    };

    $("s-result-title").textContent = plans.length > 1 ? `Plan ${showing + 1} for ${span}` : `Plan for ${span}`;
    const quality = plan.mode === "deep"
      ? (plan.proven ? (showing ? "proven best of the plans left" : "proven best") : `not proven best: stopped at its time limit, within ${(plan.gap * 100).toFixed(2)}%`)
      : "an approximation";
    $("s-result-meta").textContent = `${modeName(plan.mode)} · ${quality} · checked by replay` +
      (job.finished ? ` · ${new Date(job.finished * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}` : "");
    $("s-result-meta").title = plan.measured || "";

    // Headline numbers: points as projected (after hits), not the solver's decayed objective.
    const total = sum(weeks.map((w) => w.xp)), gain = total - sum(weeks.map((w) => w.baseline_xp));
    const bought = sum(weeks.filter((w) => w.chip !== "wc" && w.chip !== "fh").map((w) => w.transfers));
    const hits = sum(weeks.map((w) => w.hits));
    const wildcard = weeks.find((w) => w.chip === "wc");
    $("s-stats").innerHTML = [
      ["Projected points", total.toFixed(1), `${span}, after hits`],
      ["Against no transfers", signed(gain), `the squad you have, best XI each week`],
      ["Transfers", String(bought), (hits ? `${hits} hit${hits === 1 ? "" : "s"} (−${hits * 4})` : "no hits") +
        (wildcard ? `, plus a Wildcard in GW${wildcard.gw}` : "")],
      ...(plan.price ? [["Price changes", `${signed(plan.price.credit)} pts`,
        `this week's moves before ${new Date(plan.price.deadline).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" })}; ` +
        `0.1M = ${plan.price.value_per_tenth.toFixed(2)} pts`]] : []),
    ].map(([k, v, sub]) => `<div class="s-stat"><div class="label">${k}</div><div class="s-stat-v${k.startsWith("Against") ? (gain >= 0 ? " up" : " down") : ""}">${v}</div>` +
      `<div class="label">${esc(sub)}</div></div>`).join("");

    $("s-now").innerHTML = drawNow(plan, P, fix);
    $("s-timeline").innerHTML = drawTimeline(plan, P);
    $("s-plan").innerHTML = drawTable(plan, P, fix);
  }

  // The coming gameweek: what to do before the deadline.
  function drawNow(plan, P, fix) {
    const gws = plan.gws, w = plan.weeks[0], next = plan.weeks[1];
    const span = gws.length > 1 ? `GW${gws[0]}–${gws[gws.length - 1]}` : `GW${gws[0]}`;
    const horizonXp = (id) => sum(P(id).points);
    const who = (id) => `<span class="s-who">${esc(P(id).team)} ${P(id).pos}</span>`;
    const chip = w.chip ? `<span class="s-chip-tag">${esc(state.chips.find((c) => c.key === w.chip).label)}</span>` : "";
    const status = w.chip === "wc" || w.chip === "fh"
      ? `${w.transfers} transfer${w.transfers === 1 ? "" : "s"}, free with the chip`
      : `${w.transfers} of ${w.fts} free transfer${w.fts === 1 ? "" : "s"} used` + (w.hits ? ` · <span class="s-hit">hit −${w.hits * 4}</span>` : " · no hit");
    let moves;
    if (w.chip === "fh") {
      moves = `<p class="s-roll">Free Hit: the squad below plays this week only; your squad returns in GW${gws[0] + 1}.</p>`;
    } else if (!w.out.length) {
      moves = `<p class="s-roll">No transfer: save it${next ? `. You'll have ${next.fts} free transfer${next.fts === 1 ? "" : "s"} in GW${next.gw}` : ""}.</p>`;
    } else {
      const pairs = w.out.map((o, k) => [o, w.in[k]]).sort((a, b) => "GDMF".indexOf(P(a[0]).pos) - "GDMF".indexOf(P(b[0]).pos));
      moves = `<div class="s-moves">` + pairs.map(([o, i]) => {
        const d = horizonXp(i) - horizonXp(o);
        return `<div class="s-move-row">` +
          `<div class="s-side"><span class="s-tagline out">Out</span><b>${esc(P(o).name)}</b> ${who(o)}` +
          `<div class="label">sells ${money(P(o).sell ?? P(o).now)} · ${horizonXp(o).toFixed(1)} xP</div></div>` +
          `<div class="s-arrow" aria-hidden="true">→</div>` +
          `<div class="s-side"><span class="s-tagline in">In</span><b>${esc(P(i).name)}</b> ${who(i)}` +
          `<div class="label">costs ${money(P(i).now)} · ${horizonXp(i).toFixed(1)} xP</div></div>` +
          `<div class="s-delta ${d >= 0 ? "up" : "down"}" title="Projected points over ${span}, in minus out">${signed(d)}<span class="label"> xP</span></div>` +
          `</div>`;
      }).join("") + `</div>`;
    }
    const pts = (id) => P(id).points[0];
    const lineup = [...w.lineup].sort((a, b) => "GDMF".indexOf(P(a).pos) - "GDMF".indexOf(P(b).pos) || pts(b) - pts(a));
    const formation = ["D", "M", "F"].map((pos) => lineup.filter((id) => P(id).pos === pos).length).join("-");
    const tag = (id, cls = "") => {
      const f = fix(id, 0);
      const mark = id === w.captain ? (w.chip === "tc" ? " TC" : " C") : id === w.vice ? " V" : "";
      return `<span class="s-p ${cls}" title="${esc(f ? f.opponents.join(", ") || "No fixture" : "")}">${esc(P(id).name)}` +
        `${mark ? `<b class="s-cv">${mark.trim()}</b>` : ""} <span class="s-pts">${pts(id).toFixed(1)}</span></span>`;
    };
    const rows = ["G", "D", "M", "F"].map((pos) => `<div class="s-line">${lineup.filter((id) => P(id).pos === pos).map((id) => tag(id)).join("")}</div>`).join("");
    const bench = w.bench.length ? `<div class="s-line s-benchline"><span class="label">Bench</span>${w.bench.map((id) => tag(id, "bench")).join("")}</div>`
      : `<div class="s-line s-benchline"><span class="label">Bench Boost: all fifteen play</span></div>`;
    return `<div class="s-now-head"><h2>GW${w.gw}: before the deadline ${chip}</h2>` +
      `<span class="label">${status} · ${money(w.bank)} in the bank after</span></div>` + moves +
      `<div class="s-xi-head"><span>Starting XI <span class="label">${formation}</span></span>` +
      `<span class="label">${w.xp.toFixed(1)} xP${w.hits ? " after the hit" : ""}</span></div>` +
      `<div class="s-xi">${rows}${bench}</div>`;
  }

  // One card per week: the transfers to make (or a roll), free transfers, any hit and the bank, read left to right.
  function drawTimeline(plan, P) {
    const weeks = plan.weeks;
    const chipLabel = (c) => esc(state.chips.find((x) => x.key === c).label);
    return weeks.map((w, i) => {
      const next = weeks[i + 1];
      const free = w.chip === "wc" || w.chip === "fh";
      const head = `<div class="s-wk-head"><b>GW${w.gw}</b>${w.chip ? `<span class="s-chip-tag">${chipLabel(w.chip)}</span>` : ""}</div>`;
      let body, kind;
      if (w.chip === "fh") {
        kind = "chip";
        body = `<div class="s-wk-big">Free Hit</div><div class="label">a one-week squad; yours returns in GW${w.gw + 1}</div>`;
      } else if (!w.out.length) {
        kind = "roll";
        body = `<div class="s-wk-big">Roll</div><div class="label">${next ? `${next.fts} free transfer${next.fts === 1 ? "" : "s"} in GW${next.gw}` : "save the transfer"}</div>`;
      } else {
        kind = "move";
        body = w.out.map((o, k) => `<div class="s-wk-move"><span class="s-wk-tag out">Out</span><span class="s-wk-out">${esc(P(o).name)}</span>` +
          `<span class="s-wk-tag in">In</span><span class="s-wk-in">${esc(P(w.in[k]).name)}</span></div>`).join("");
      }
      const foot = free ? (w.chip === "wc" ? `${w.transfers} free with the Wildcard` : "")
        : w.out.length ? `${w.transfers} of ${w.fts} free${w.hits ? ` · <span class="s-hit">hit −${w.hits * 4}</span>` : ""}` : "";
      return `<div class="s-wk ${kind}">${head}${body}<div class="s-wk-foot label">${foot}${foot ? " · " : ""}${money(w.bank)} in the bank</div></div>`;
    }).join("");
  }

  // Every player the plan holds, by week: heatmap for starters, grey for the bench, edges where bought and sold.
  function drawTable(plan, P, fix) {
    const gws = plan.gws, weeks = plan.weeks;
    const ids = [...new Set(weeks.flatMap((w) => w.playing))].map(Number);
    const firstWeek = (id) => weeks.findIndex((w) => w.playing.includes(id));
    const opening = new Set(plan.opening.squad);
    const counted = (id, i) => {
      const w = weeks[i];
      if (!w.lineup.includes(id)) return 0;
      return P(id).points[i] * (id === w.captain ? (w.chip === "tc" ? 3 : 2) : 1);
    };
    const totalOf = (id) => sum(gws.map((_, i) => counted(id, i)));
    ids.sort((a, b) => "GDMF".indexOf(P(a).pos) - "GDMF".indexOf(P(b).pos) || (opening.has(b) - opening.has(a)) ||
      firstWeek(a) - firstWeek(b) || totalOf(b) - totalOf(a));
    // Colours on Projections' scale: every player's projection in these weeks, so a cell reads as it does there (a
    // good asset stays green beside a better one). Only the squad's own starters if Projections' data is missing.
    const all = fixtures ? gws.map((gw) => fixtures.rounds.indexOf(gw)).filter((j) => j >= 0)
      .flatMap((j) => [...fixtures.byKey.values()].map((p) => p.points[j])) : [];
    const scale = Heatmap.scale(all.length ? all : weeks.flatMap((w, i) => w.lineup.map((id) => P(id).points[i])));
    const n = gws.length + 2;

    let html = `<thead><tr><th class="name left fixed">Player</th>` +
      weeks.map((w) => `<th class="wk fixed">GW${w.gw}${w.chip ? `<span class="s-th-chip">${esc(w.chip.toUpperCase())}</span>` : ""}</th>`).join("") +
      `<th class="stat fixed" title="Points while starting, the captain's counted twice">Total</th></tr></thead><tbody>`;

    let pos = null;
    for (const id of ids) {
      const p = P(id);
      if (p.pos !== pos) { pos = p.pos; html += `<tr class="s-group"><td class="name left">${POS_NAMES[pos]}</td><td colspan="${n - 1}"></td></tr>`; }
      html += `<tr><td class="name left"><span class="nm">${esc(p.name)}</span><span class="sub">${esc(p.team)} · ${money(p.now)}</span></td>`;
      weeks.forEach((w, i) => {
        if (!w.playing.includes(id)) { html += `<td class="s-off"></td>`; return; }
        const f = fix(id, i);
        const classes = [];
        if (w.chip !== "fh") {
          if (w.in.includes(id)) classes.push("s-buy");
          const next = weeks[i + 1];
          if (next && next.chip !== "fh" && next.out.includes(id)) classes.push("s-sell");
          if (next && next.chip === "fh" && weeks[i + 2] && weeks[i + 2].out.includes(id)) classes.push("s-sell");  // sold after the Free Hit
        }
        const v = p.points[i];
        const blank = f && f.count === 0;
        const dgw = f && f.count >= 2 ? `<sup class="dgw">×${Math.floor(f.count)}</sup>` : "";
        const mark = id === w.captain ? (w.chip === "tc" ? "TC" : "C") : id === w.vice ? "V" : "";
        const tip = f ? (f.opponents.join(", ") || "No fixture") : "";
        const starting = w.lineup.includes(id);
        if (!starting) classes.push("s-bench");
        const style = starting ? ` style="background:${Heatmap.colour(v, scale)}"` : "";
        html += `<td class="${classes.join(" ")}" title="${esc(tip)}"${style}>${blank ? "–" : v.toFixed(1)}${dgw}` +
          `${mark ? `<b class="s-cv">${mark}</b>` : ""}</td>`;
      });
      html += `<td class="total">${totalOf(id).toFixed(1)}</td></tr>`;
    }
    const total = sum(weeks.map((w) => w.xp)), base = sum(weeks.map((w) => w.baseline_xp));
    html += `</tbody><tfoot>` +
      `<tr><td class="name left"><b>Team xP</b><span class="sub">after hits</span></td>${weeks.map((w) => `<td><b>${w.xp.toFixed(1)}</b></td>`).join("")}<td class="total">${total.toFixed(1)}</td></tr>` +
      `<tr><td class="name left">No transfers</td>${weeks.map((w) => `<td class="label">${w.baseline_xp.toFixed(1)}</td>`).join("")}<td class="total">${base.toFixed(1)}</td></tr>` +
      `<tr><td class="name left">Gain</td>${weeks.map((w) => { const d = w.xp - w.baseline_xp; return `<td class="${d >= 0 ? "up" : "down"}">${signed(d)}</td>`; }).join("")}` +
      `<td class="total ${total - base >= 0 ? "up" : "down"}">${signed(total - base)}</td></tr></tfoot>`;
    return html;
  }

  // ── Start ─────────────────────────────────────────────────────────────────
  // ── Explanations: (i) tips on hover, focus or tap, and the ? help panel ──────
  const MODE_NOTES = {
    deep: "Proven best plan for the model's projections.",
    fast: "A quick approximation: transfers in the first 4 weeks only.",
  };
  function tips() {
    const box = $("s-tipbox");
    let owner = null;
    const hide = () => { box.hidden = true; owner = null; };
    const show = (b) => {
      owner = b;
      box.textContent = b.dataset.tip;
      box.hidden = false;
      const r = b.getBoundingClientRect(), w = box.offsetWidth, gap = 8;
      const left = Math.min(Math.max(gap, r.left + r.width / 2 - w / 2), document.documentElement.clientWidth - w - gap);
      const below = r.bottom + gap + box.offsetHeight < window.innerHeight;
      box.style.left = `${left + window.scrollX}px`;
      box.style.top = `${(below ? r.bottom + gap : r.top - gap - box.offsetHeight) + window.scrollY}px`;
    };
    root.querySelectorAll(".s-tip").forEach((b) => {
      b.addEventListener("mouseenter", () => show(b));
      b.addEventListener("mouseleave", () => { if (document.activeElement !== b) hide(); });
      b.addEventListener("focus", () => show(b));
      b.addEventListener("blur", hide);
      b.addEventListener("click", (e) => { e.preventDefault(); if (owner === b && !box.hidden) hide(); else show(b); });
    });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
    window.addEventListener("scroll", hide, { passive: true });
  }
  function help() {
    const panel = $("s-help"), button = $("s-help-btn");
    const set = (open) => { panel.hidden = !open; button.setAttribute("aria-expanded", String(open)); keep.set("solver.help", open ? "1" : "0"); };
    button.addEventListener("click", () => set(panel.hidden));
    $("s-help-close").addEventListener("click", () => set(false));
    set(keep.get("solver.help") === null ? !keep.get("solver.id") : keep.get("solver.help") === "1");  // open on a first visit
  }

  async function start() {
    try {
      state = await (await fetch(url("/api/solver/state"), { cache: "no-store" })).json();
    } catch (error) {
      root.innerHTML = API ? `<p class="note">The solver service can't be reached just now; try again later.</p>`
        : `<p class="note">The Solver needs the site's server (python run_site.py): ${esc(error.message)}</p>`;
      return;
    }
    if (state.error) { root.innerHTML = `<p class="note">The solver can't start: ${esc(state.error)}</p>`; return; }
    // Projections made before a deadline keep serving after it, for the weeks they still cover (run_optimizer.plan_weeks).
    if (state.projected_from && state.projected_from < state.gws[0]) {
      root.insertAdjacentHTML("afterbegin", `<p class="note">These projections were made before the GW${state.projected_from} ` +
        `deadline, so they don't yet include its results or injuries. Plans cover GW${state.gws[0]}–` +
        `${state.gws[state.gws.length - 1]} until the next update.</p>`);
    }
    $("s-horizon").innerHTML = state.gws.map((w, i) => `<option value="${i + 1}" ${i + 1 === state.horizon ? "selected" : ""}>` +
      `${i + 1} (GW${state.gws[0]}${i ? `–${w}` : ""})</option>`).join("");
    mode = state.modes.some((m) => m.name === keep.get("solver.mode")) ? keep.get("solver.mode") : state.default_mode;
    $("s-mode").innerHTML = state.modes.map((m) => `<button class="chip" role="radio" data-mode="${m.name}">${esc(modeName(m.name))}</button>`).join("");
    $("s-id").value = keep.get("solver.id") || "";
    $("s-load").addEventListener("click", loadTeam);
    $("s-add-made").addEventListener("click", () => { made.push({ out: null, in: null }); changed(); drawMade(); });
    for (const id of ["s-bank", "s-chip-now"]) $(id).addEventListener("input", changed);
    $("s-apply").addEventListener("click", applyChanges);
    $("s-id").addEventListener("keydown", (e) => { if (e.key === "Enter") loadTeam(); });
    $("s-horizon").addEventListener("change", () => { drawChips(); drawMoves(); drawEstimate(); });
    $("s-mode").addEventListener("click", (e) => {
      const b = e.target.closest("[data-mode]");
      if (b) { mode = b.dataset.mode; keep.set("solver.mode", mode); drawMode(); }
    });
    $("s-hold-pick").append(picker("Add a player to target or hold", addTo(hold, avoid, $("s-hold"), $("s-avoid"), "every")));
    $("s-avoid-pick").append(picker("Add a player to avoid or sell", addTo(avoid, hold, $("s-avoid"), $("s-hold"), "week")));
    for (const [box, ids] of [[$("s-hold"), hold], [$("s-avoid"), avoid]]) {
      box.addEventListener("click", (e) => {
        const scope = e.target.closest("[data-when]");
        if (scope) when.set(Number(scope.dataset.for), scope.dataset.when);
        const b = e.target.closest("[data-id]");
        if (b) ids.splice(ids.indexOf(Number(b.dataset.id)), 1);
        if (scope || b) { drawChosen($("s-hold"), hold); drawChosen($("s-avoid"), avoid); }
      });
    }
    $("s-add-move").addEventListener("click", () => { moves.push({ gw: weeks()[0], out: null, in: null }); drawMoves(); });
    $("s-run").addEventListener("click", run);
    $("s-another").addEventListener("click", another);
    $("s-tabs").addEventListener("click", (e) => {
      const b = e.target.closest("[data-plan]");
      if (b) showNumber(Number(b.dataset.plan));
    });
    // Until a squad is loaded the Plan card is greyed out; a click anywhere on it points to step 1 (§323).
    $("s-plan-card").addEventListener("click", () => {
      if (loaded) return;
      const card = $("s-squad-card");
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      $("s-id").focus({ preventScroll: true });
      card.classList.remove("s-flash"); void card.offsetWidth; card.classList.add("s-flash");
    });
    if (API) {
      $("s-cancel").textContent = "stop watching";  // a cloud solve can't be stopped once started (§283)
      $("s-est-sub").textContent = `The solver is shared: ${SOLVES_AT_ONCE} solves can run at a time. If both are in use, ` +
        `you'll be asked to try again in a few minutes.`;
    } else {
      $("s-est-sub").textContent = "Times are for the online solver; this computer is usually a little faster.";
    }
    tips(); help();
    $("s-cancel").addEventListener("click", () => (API ? streaming && streaming.abort() : post("/api/solver/cancel", {}).then(poll)));
    drawChips(); drawMode(); drawMoves();
    drawChosen($("s-hold"), hold); drawChosen($("s-avoid"), avoid);
    if (!API) poll();  // a solve may already be running (e.g. after a page reload); a finished one is not shown
  }
  start();
})();
