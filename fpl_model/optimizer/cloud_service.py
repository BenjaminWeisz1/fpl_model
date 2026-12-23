"""The Solver as a web service on Google Cloud Run, for the public site on Cloudflare Pages (AGENDA "Solver on Cloud Run", §283).

    python -u -X utf8 -m fpl_model.optimizer.cloud_service      # listens on 0.0.0.0:$PORT (default 8080)

Routes:
    GET     /                     "ok" (a health check)
    GET     /api/solver/state     weeks, modes and players for the pickers, as site/server.py
    POST    /api/solver/team      {"id": n, "changes": {...}} -> the squad, as site/server.py (no team_data.json)
    POST    /api/solver/solve     one solve as one streamed response (below)
    OPTIONS any route             the CORS preflight

Cloud Run gives a container CPU only while a request is open and counts a container busy by its open requests, so the
local site's background job and polling (solver_jobs.Job) do not carry over: a solve is one long request. Its response
is NDJSON, one JSON object a line, each with "event" and "elapsed_s":
    start     {"mode", "horizon", "limit_s"}
    progress  {"text"}            the solver's [progress] lines, and the replay step
    ping      {}                  after KEEPALIVE_S without another event, so no proxy closes a quiet connection
    done      {"plan"}            the replay-checked plan.json (replay_plans.site_plan), as the local page draws it
    failed    {"message"}
Closing the request cancels the solve: before each event the service checks whether the client has closed its side
(at least every KEEPALIVE_S), and if so the solver's whole process group is killed.

Each solve runs run_optimizer.py and then replay_plans.py in its own temporary folder (on Cloud Run /tmp is memory and
counts toward the container's memory; the files are small), stopped at solve_modes.time_limit(mode), which the image
caps under Cloud Run's 60-minute request limit (SOLVER_RUN_LIMIT_S). Deep's own solver limit (2,400 s since §320) is below that cap, so
a Deep plan still unproven then is kept and marked, as on the local site (§277). One solve per process at a time:
a second one gets 429 here, as it does from Cloud Run when every solver container is busy.

Request bodies (team IDs, squads) are never logged, and nothing a solve prints goes to the service's log: it goes
only to the request's own stream. The log gets one line per solve (log_solve: mode, horizon, outcome, seconds). CORS allows only ALLOWED_ORIGINS. SOLVER_SERVICE_ROLE picks which routes the service
answers, so one image serves both Cloud Run services: "solve" for the solver containers, "api" for the quick calls.
"""
import contextlib
import json
import os
import queue
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fpl_model import config, paths
from fpl_model.optimizer import run_optimizer, solve_modes, solver_jobs, team_source

ALLOWED_ORIGINS = (
    "https://benjamins-fpl-model.pages.dev",   # the public site, Cloudflare Pages since 2026-12-14 (§291)
    "http://127.0.0.1:8767",   # tools/preview_public_site.py
    "http://localhost:8767",
)
KEEPALIVE_S = 10
MAX_BODY = 1_000_000
KEEP_LINES = 40
BUSY_MESSAGE = "The solver is busy: two solves can run at a time and both are in use. Try again in a few minutes."
SOLVE_ROUTE = "/api/solver/solve"
API_ROUTES = ("/api/solver/state", "/api/solver/team")
STOPPED = "stopped"  # run_step's code when the deadline killed the step

# A new process group (session) per step, so a kill reaches the solver's children too.
_GROUP = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
_SOLVE_LOCK = threading.Lock()


def default_steps(folder, mode, horizon):
    """The two steps of a solve: (progress text or None, module arguments, message prefix when the step fails)."""
    return [
        (None, ["-m", "fpl_model.optimizer.run_optimizer", "--team", str(folder / "request_team.json"),
                "--horizon", str(horizon), "--mode", mode, "--constraints", str(folder / "request_constraints.json"),
                "--out", str(folder)], "The solve failed: "),
        ("Checking the plan", ["-m", "fpl_model.optimizer.replay_plans", str(folder)],
         "The plan failed the replay check:\n"),
    ]


def kill_tree(process):
    """Kill a step and every process it started."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def run_step(args, deadline, send, keepalive_s=KEEPALIVE_S):
    """Run one step to its end, sending its [progress] lines and a ping whenever keepalive_s pass without an event.
    Returns (exit code, or STOPPED at the deadline; the step's other output lines). If send raises (the client has
    gone), the step is killed and the error re-raised."""
    process = subprocess.Popen([sys.executable, "-W", "ignore", "-u", "-X", "utf8", *args], cwd=paths.ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                               errors="replace", **_GROUP)
    lines = queue.Queue()

    def read():
        for line in process.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    kept, last_sent = [], time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if now >= deadline:
                kill_tree(process)
                return STOPPED, kept
            try:
                line = lines.get(timeout=max(0.05, min(1.0, keepalive_s, deadline - now)))
            except queue.Empty:
                line = ""
            if line is None:
                return process.wait(), kept
            if line.startswith(solve_modes.PROGRESS):
                send("progress", text=line[len(solve_modes.PROGRESS):].strip())
                last_sent = time.monotonic()
            elif line:
                kept.append(line)
                del kept[:-KEEP_LINES]
            if time.monotonic() - last_sent >= keepalive_s:
                send("ping")
                last_sent = time.monotonic()
    except BaseException:
        kill_tree(process)
        raise


def solve_stats(folder):
    """What the log keeps about a finished solve (solver_summary.json): the plan's status and gap, the phase times, the
    player pool and whether cover and the price option were on. Nothing about the squad."""
    try:
        summary = json.loads((folder / "solver_summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    plan = (summary.get("plans") or [{}])[0]
    seconds = summary.get("seconds", {})
    return {"status": plan.get("solve_status"), "gap": plan.get("mip_gap"), "prepare_s": seconds.get("prepare"),
            "solve_s": seconds.get("solve"), "pool": summary.get("pool_size"), "cover_passes": summary.get("cover_passes"),
            "prices": summary.get("prices")}


def solve_stream(request, emit, steps=None, limit_s=None, keepalive_s=None, stats=None):
    """Run one solve, calling emit(event dict) for each event of the stream; returns the last event. An error raised by
    emit (the client has gone) kills the running step and propagates. steps, limit_s and keepalive_s default to
    default_steps, solve_modes.time_limit(mode) and KEEPALIVE_S (tests pass small ones). A dict passed as stats gets
    each step's seconds and, once the solve step has run, solve_stats."""
    started = time.monotonic()
    stats = {} if stats is None else stats
    steps = steps or default_steps
    keepalive_s = keepalive_s or KEEPALIVE_S

    def send(event, **values):
        message = {"event": event, **values, "elapsed_s": round(time.monotonic() - started)}
        emit(message)
        return message

    try:
        mode, horizon, team, constraints = solver_jobs.check_request(request)
    except ValueError as error:
        return send("failed", message=str(error))
    limit = limit_s or solve_modes.time_limit(mode)
    deadline = started + limit
    with tempfile.TemporaryDirectory(prefix="solve-", ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        (folder / "request_team.json").write_text(json.dumps(team), encoding="utf-8")
        (folder / "request_constraints.json").write_text(json.dumps(constraints), encoding="utf-8")
        send("start", mode=mode, horizon=horizon, limit_s=limit)
        send("progress", text="Getting FPL's data and your squad ready")
        for text, args, failure in steps(folder, mode, horizon):
            if text:
                send("progress", text=text)
            step_started = time.monotonic()
            code, lines = run_step(args, deadline, send, keepalive_s)
            stats.setdefault("steps_s", []).append(round(time.monotonic() - step_started))
            if failure.startswith("The solve"):
                stats.update(solve_stats(folder))
            if code == STOPPED:
                return send("failed", message=f"Stopped at the time limit ({round(limit / 60)} minutes) before a "
                                              "checked plan was ready.")
            if code == run_optimizer.INFEASIBLE_EXIT and failure.startswith("The solve"):
                return send("failed", message=solver_jobs.infeasible_message(constraints))
            if code != 0:
                return send("failed", message=failure + solver_jobs.error_tail(lines))
        plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        return send("done", plan=plan)


def allowed(path, role=None):
    """Whether this service's role answers the route."""
    role = role or config.get("SOLVER_SERVICE_ROLE")
    if path == SOLVE_ROUTE:
        return role in ("both", "solve")
    if path in API_ROUTES:
        return role in ("both", "api")
    return False


def log_solve(body, outcome, started, stats=None):
    """One log line per solve: its mode, horizon, outcome and duration, then (since §319's addendum) the solve's stats
    as key=value pairs (solve_stats; steps_s = seconds of the solve and replay steps). Nothing else from the request."""
    mode = body.get("mode") if body.get("mode") in solve_modes.MODES else "?"
    horizon = body.get("horizon") if isinstance(body.get("horizon"), int) else "?"
    extra = " ".join(f"{k}={'/'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in (stats or {}).items()
                     if v is not None)
    print(f"solve: {mode}, {horizon} weeks, {outcome} after {time.monotonic() - started:.0f} s" + (f"; {extra}" if extra else ""),
          flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # chunked responses for the stream
    server_version = "fpl-solver"
    sys_version = ""

    def _origin(self):
        origin = self.headers.get("Origin")
        return origin if origin in ALLOWED_ORIGINS else None

    def _cors(self):
        origin = self._origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")

    def _json(self, value, status=200):
        data = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _refuse(self, status):
        self.send_response(status)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_OPTIONS(self):
        if not self._origin():
            return self._refuse(403)
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            data = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/solver/state" and allowed(path):
            self._json(solver_jobs.page_state())
        else:
            self._refuse(404)

    def do_POST(self):
        path = self.path.split("?")[0]
        if self.headers.get("Origin") and not self._origin():
            return self._refuse(403)
        if not allowed(path):
            return self._refuse(404)
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._refuse(415)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.close_connection = True
            return self._refuse(413)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json({"ok": False, "message": "The request is not valid JSON."}, 400)
        if not isinstance(body, dict):
            return self._json({"ok": False, "message": "The request must be a JSON object."}, 400)
        if path == "/api/solver/team":
            try:
                self._json({"ok": True, **solver_jobs.load_team(body, allow_file=False)})
            except (team_source.TeamError, ValueError, OSError, KeyError, TypeError) as error:
                self._json({"ok": False, "message": str(error) or type(error).__name__})
        else:
            self._solve(body)

    def _client_gone(self):
        """True once the client has closed its side. A proxy in between (Docker's port forwarding; possibly Cloud Run's
        front end) passes the close on as a half-close, after which writes still succeed, so a failed write alone
        never notices it: an end-of-stream on the request's socket does."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _chunk(self, event):
        if self._client_gone():
            raise ConnectionAbortedError("the client closed the request")
        data = (json.dumps(event) + "\n").encode("utf-8")
        self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _solve(self, body):
        started = time.monotonic()
        stats = {}
        if not _SOLVE_LOCK.acquire(blocking=False):
            return self._json({"ok": False, "busy": True, "message": BUSY_MESSAGE}, 429)
        try:
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = solve_stream(body, self._chunk, stats=stats)
            log_solve(body, last["event"], started, stats)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True   # the client left; solve_stream has already killed the solver
            log_solve(body, "cancelled (the client left)", started, stats)
        finally:
            _SOLVE_LOCK.release()

    def log_message(self, *_args):
        pass   # Cloud Run logs each request's method, path and status itself; never the body


def main():
    port = config.get("PORT")
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Solver service ({config.get('SOLVER_SERVICE_ROLE')}) on port {port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
