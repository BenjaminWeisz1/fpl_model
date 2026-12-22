"""The cloud Solver service (cloud_service.py, §283): the streamed solve, cancelling by closing the request, the time
limit, CORS and the routes each role answers. Steps are small Python scripts standing in for the solver."""
import http.client
import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from fpl_model.optimizer import cloud_service, run_optimizer, solve_modes, solver_jobs

REQUEST = {"team": {"picks": []}, "mode": "fast", "horizon": 1}
ORIGIN = cloud_service.ALLOWED_ORIGINS[0]


def script(code, text=None, failure="The solve failed: "):
    """A step running `code` with `folder` (the solve's temp folder) defined."""
    return lambda folder: (text, ["-c", f"from pathlib import Path\nfolder = Path({str(folder)!r})\n{code}"], failure)


def steps_of(*makers):
    return lambda folder, _mode, _horizon: [make(folder) for make in makers]


WRITE_PLAN = script("import json, time\nprint('[progress] plan 1 started', flush=True)\ntime.sleep(0.4)\n"
                    "(folder / 'plan.json').write_text(json.dumps({'gws': [15]}))")
# Writes a heartbeat file every 50 ms, from a child process too, until killed (or 60 s pass, should a test fail).
HEARTBEAT = ("import subprocess, sys, time\n"
             "child = subprocess.Popen([sys.executable, '-c', 'import pathlib, sys, time\\nend = time.time() + 60\\nwhile time.time() < end:\\n    "
             "pathlib.Path(sys.argv[1]).write_text(str(time.time())); time.sleep(0.05)', str(folder / 'child')])\n"
             "print('[progress] plan 1 started', flush=True)\n"
             "end = time.time() + 60\nwhile time.time() < end:\n    (folder / 'parent').write_text(str(time.time())); time.sleep(0.05)\n")


def beating(path):
    """True if the heartbeat file at path is still being rewritten."""
    if not path.exists():
        return False
    before = path.read_text()
    time.sleep(0.4)
    return path.read_text() != before


def test_stream_sends_progress_pings_and_the_plan():
    events = []
    last = cloud_service.solve_stream(REQUEST, events.append, steps=steps_of(WRITE_PLAN), keepalive_s=0.1)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and events[0]["mode"] == "fast" and events[0]["horizon"] == 1
    assert {"event": "progress", "text": "plan 1 started"}.items() <= next(e for e in events if e.get("text") == "plan 1 started").items()
    assert "ping" in kinds
    assert last["event"] == "done" and last["plan"] == {"gws": [15]} and events[-1] is last
    assert all("elapsed_s" in e for e in events)


def test_a_bad_request_fails_before_any_step():
    events = []
    last = cloud_service.solve_stream({**REQUEST, "mode": "nope"}, events.append, steps=lambda *_: pytest.fail("ran"))
    assert last["event"] == "failed" and "Unknown solve mode" in last["message"] and len(events) == 1


def test_infeasible_and_failed_steps_say_why():
    last = cloud_service.solve_stream(REQUEST, lambda _e: None,
                                      steps=steps_of(script(f"raise SystemExit({run_optimizer.INFEASIBLE_EXIT})")))
    assert last == {**last, "event": "failed", "message": solver_jobs.INFEASIBLE_MESSAGE}
    last = cloud_service.solve_stream(REQUEST, lambda _e: None,
                                      steps=steps_of(script("raise ValueError('GW40 is outside the horizon')")))
    assert last["message"] == "The solve failed: GW40 is outside the horizon"
    replay = script("raise AssertionError('Plan 1: replay and solver differ')", "checking", "The plan failed the replay check:\n")
    last = cloud_service.solve_stream(REQUEST, lambda _e: None, steps=steps_of(script("pass"), replay))
    assert last["message"] == "The plan failed the replay check:\nPlan 1: replay and solver differ"


def test_the_time_limit_kills_the_solver(tmp_path):
    folders = []
    steps = steps_of(lambda folder: folders.append(folder) or script(HEARTBEAT)(folder))
    started = time.monotonic()
    last = cloud_service.solve_stream(REQUEST, lambda _e: None, steps=steps, limit_s=2, keepalive_s=0.2)
    assert last["event"] == "failed" and "time limit" in last["message"]
    assert time.monotonic() - started < 15


def test_a_client_that_leaves_cancels_the_solve(tmp_path):
    """emit fails once the client has gone: the step, and the process it started, are killed."""
    folders = []

    def keep(folder):
        folders.append(folder)
        return script(HEARTBEAT)(folder)

    seen = []

    def emit(event):
        seen.append(event["event"])
        if event["event"] == "ping" and folders and (folders[0] / "child").exists():
            raise BrokenPipeError
    with pytest.raises(BrokenPipeError):
        cloud_service.solve_stream(REQUEST, emit, steps=steps_of(keep), limit_s=30, keepalive_s=0.3)
    assert "start" in seen
    # The temp folder is gone with the solve; its heartbeat files would be rewritten if anything survived.
    assert not folders[0].exists() or not (beating(folders[0] / "parent") or beating(folders[0] / "child"))


def test_roles():
    assert cloud_service.allowed(cloud_service.SOLVE_ROUTE, "solve") and not cloud_service.allowed("/api/solver/team", "solve")
    assert cloud_service.allowed("/api/solver/state", "api") and not cloud_service.allowed(cloud_service.SOLVE_ROUTE, "api")
    assert all(cloud_service.allowed(r, "both") for r in (cloud_service.SOLVE_ROUTE, *cloud_service.API_ROUTES))
    assert not cloud_service.allowed("/api/solver/job", "both")   # the local site's polling routes don't exist here


def test_cloud_time_caps(monkeypatch):
    monkeypatch.delenv("SOLVER_RUN_LIMIT_S", raising=False)
    deep = solve_modes.time_limit("deep")
    monkeypatch.setenv("SOLVER_RUN_LIMIT_S", "3480")
    assert solve_modes.time_limit("deep") == 3480 < deep
    assert solve_modes.solver_options("deep")["secs"] < 3480 - solve_modes.PREP_SECONDS   # the solver stops first
    assert solve_modes.time_limit("fast") == 2 * 60 + solve_modes.PREP_SECONDS


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("SOLVER_SERVICE_ROLE", "both")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), cloud_service.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def post(port, path, body, origin=ORIGIN):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    headers = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
    connection.request("POST", path, json.dumps(body), headers)
    return connection.getresponse()


def test_http_stream_with_cors(server, monkeypatch):
    monkeypatch.setattr(cloud_service, "default_steps", steps_of(WRITE_PLAN))
    response = post(server, cloud_service.SOLVE_ROUTE, REQUEST)
    assert response.status == 200 and response.getheader("Access-Control-Allow-Origin") == ORIGIN
    assert response.getheader("Content-Type").startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.read().decode().splitlines()]
    assert events[0]["event"] == "start" and events[-1] == {**events[-1], "event": "done", "plan": {"gws": [15]}}


def test_http_refuses_other_origins_and_a_second_solve(server):
    assert post(server, cloud_service.SOLVE_ROUTE, REQUEST, origin="https://example.com").status == 403
    connection = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    connection.request("OPTIONS", cloud_service.SOLVE_ROUTE, headers={"Origin": "https://example.com"})
    assert connection.getresponse().status == 403
    connection = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
    connection.request("OPTIONS", cloud_service.SOLVE_ROUTE, headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    response = connection.getresponse()
    assert response.status == 204 and response.getheader("Access-Control-Allow-Origin") == ORIGIN
    assert "Content-Type" in response.getheader("Access-Control-Allow-Headers")
    assert post(server, "/api/solver/team", {"file": True}).status == 200   # answered, but refused below
    assert not json.loads(post(server, "/api/solver/team", {"file": True}).read())["ok"]
    with cloud_service._SOLVE_LOCK:
        response = post(server, cloud_service.SOLVE_ROUTE, REQUEST)
        assert response.status == 429 and json.loads(response.read())["busy"]


@pytest.mark.parametrize("how", ["close", "half-close"])
def test_http_disconnect_kills_the_solver(server, monkeypatch, how):
    """A client that closes the connection, or (as a proxy such as Docker's port forwarding passes a close on) only
    its sending side, cancels the solve."""
    folders = []

    def keep(folder):
        folders.append(folder)
        return script(HEARTBEAT)(folder)

    monkeypatch.setattr(cloud_service, "default_steps", steps_of(keep))
    monkeypatch.setattr(cloud_service, "KEEPALIVE_S", 0.1)
    sock = socket.create_connection(("127.0.0.1", server), timeout=10)
    body = json.dumps(REQUEST).encode()
    sock.sendall(b"POST " + cloud_service.SOLVE_ROUTE.encode() + b" HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    received = b""
    for _ in range(100):
        received += sock.recv(4096)
        if folders and (folders[0] / "child").exists() and b"ping" in received:
            break
    assert b"plan 1 started" in received
    if how == "close":
        sock.close()
    else:
        sock.shutdown(socket.SHUT_WR)   # writes to this socket would still succeed
    for _ in range(100):   # the server notices at its next ping and kills the solver; the lock is then free
        if not cloud_service._SOLVE_LOCK.locked():
            break
        time.sleep(0.1)
    assert not cloud_service._SOLVE_LOCK.locked()
    assert not folders[0].exists() or not (beating(folders[0] / "parent") or beating(folders[0] / "child"))
    if how == "half-close":
        sock.close()


def test_log_line_keeps_the_old_prefix_and_adds_stats(capsys):
    cloud_service.log_solve({"mode": "deep", "horizon": 6}, "done", time.monotonic(),
                            {"steps_s": [80, 5], "status": "Optimal", "gap": 0.0, "pool": 120, "prices": False, "cover_passes": None})
    line = capsys.readouterr().out.strip()
    assert line.startswith("solve: deep, 6 weeks, done after 0 s; ")
    assert "steps_s=80/5" in line and "status=Optimal" in line and "prices=False" in line and "cover_passes" not in line


def test_solve_stats_reads_the_summary(tmp_path):
    (tmp_path / "solver_summary.json").write_text(json.dumps(
        {"plans": [{"solve_status": "Optimal", "mip_gap": 0.0}], "seconds": {"prepare": 9.5, "solve": 70.2},
         "pool_size": 140, "cover_passes": 2, "prices": True}), encoding="utf-8")
    assert cloud_service.solve_stats(tmp_path) == {"status": "Optimal", "gap": 0.0, "prepare_s": 9.5, "solve_s": 70.2,
                                                   "pool": 140, "cover_passes": 2, "prices": True}
    assert cloud_service.solve_stats(tmp_path / "missing") == {}
