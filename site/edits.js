// The user's edits to the model: start chances, player ratings and team ratings. Local site only: site/server.py
// keeps them and recalculates every page's data (fpl_model/edits), and build_public_site.py leaves this file out, so the
// pages check for window.Edits. The bar at the top lists the edits in use; each page draws its own editable cells
// (editing() in app.js) and sends changes here.
"use strict";

window.Edits = (() => {
  const bar = document.getElementById("edits");
  const listeners = [];
  const SHOWN = 12;      // edits listed before "show all"
  let status = { state: "loading" };
  let message = "", busy = 0, all = false, sure = false;

  const button = (action, text, kind = "link") => `<button type="button" class="${kind}" data-edits="${action}">${text}</button>`;

  function draw() {
    let html = "";
    if (status.state === "loading") html = `<span class="label">Getting the editable figures ready…</span>`;
    else if (status.state === "off") html = `<span class="bad">Editing isn't available: ${esc(status.message)}</span>`;
    else {
      const edits = status.edits, listed = all ? edits : edits.slice(0, SHOWN);
      html = edits.length ? `<b>Your edits for GW${status.gameweek}</b>` +
        listed.map((e, i) => `<span class="edit-chip">${esc(e.text)}<button type="button" data-undo="${i}" aria-label="Undo ${esc(e.text)}">×</button></span>`).join("") +
        (edits.length > listed.length ? button("all", `+ ${edits.length - listed.length} more`) : "") +
        button("reset", sure ? "Click again to remove them all" : "Reset all")
        : `<span class="label">No edits for GW${status.gameweek}: these are the model's figures.</span>`;
      if (status.previous) {
        html += button("restore", `Bring back my GW${status.previous.gameweek} edits${edits.length ? " (replaces these)" : ""}`);
      }
      if (busy) html += `<span class="label">Recalculating…</span>`;
    }
    bar.innerHTML = html + (message ? `<span class="bad" role="alert">${esc(message)}</span>` : "");
    bar.hidden = false;
  }

  async function send(body) {
    busy += 1; message = ""; sure = false;
    draw();
    try {
      const response = await fetch("/api/edits", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const { ok, message: problem, ...rest } = await response.json();
      if (ok) status = rest;
      else message = problem;
    } catch (error) {
      message = `The edit wasn't saved (${error.message}). Is the site's server running?`;
    }
    busy -= 1;
    draw();
    if (!busy) await tell(Boolean(body.changes));
  }

  // hold: keep the tables' row order, so an edited row stays where it is.
  const tell = (hold) => Promise.all(listeners.map((listener) => listener(hold)));

  bar.addEventListener("click", (e) => {
    const undo = e.target.closest("[data-undo]"), action = e.target.closest("[data-edits]");
    if (undo) { send({ changes: [status.edits[Number(undo.dataset.undo)].undo] }); return; }
    if (!action) return;
    if (action.dataset.edits === "all") { all = true; draw(); }
    else if (action.dataset.edits === "restore") send({ restore: true });
    else if (sure) send({ reset: true });
    else { sure = true; draw(); }
  });

  // The model takes a few seconds to load when the server starts; the pages show part 3's files until then.
  async function wait() {
    try {
      status = await (await fetch("/api/edits", { cache: "no-store" })).json();
    } catch (error) {
      status = { state: "off", message: error.message };
    }
    draw();
    if (status.state === "loading") setTimeout(wait, 1000);
    else await tell(false);
  }

  return {
    start() { wait(); },
    onChange(listener) { listeners.push(listener); },
    available: () => status.state === "ready",
    // changes: [{stat, value, id (and weeks, for "start") or team}]; value null goes back to the model's.
    change(changes) { return send({ changes }); },
  };
})();
