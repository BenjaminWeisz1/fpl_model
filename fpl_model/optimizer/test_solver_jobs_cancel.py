"""Starting and cancelling a Solver page job, with a stand-in for the solver process."""
import sys
import time

import pytest

from fpl_model.optimizer import solver_jobs

SLEEP = ["-c", "import time; print('started', flush=True); time.sleep(60)"]


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(solver_jobs, "FOLDER", tmp_path / "site")
    monkeypatch.setattr(solver_jobs, "TEAM_FILE", tmp_path / "site" / "request_team.json")
    monkeypatch.setattr(solver_jobs, "CONSTRAINTS_FILE", tmp_path / "site" / "request_constraints.json")
    monkeypatch.setattr(solver_jobs, "check_request", lambda _request: ("deep", 2, {}, {}))
    monkeypatch.setattr(solver_jobs, "infeasible_message", lambda _constraints: "")
    monkeypatch.setattr(solver_jobs, "_projections", None)
    job = solver_jobs.Job()
    step = job._step
    monkeypatch.setattr(job, "_step", lambda _args, deadline: step(SLEEP, deadline))
    return job


def finished(job, seconds=15):
    """The job's state once it has ended."""
    end = time.time() + seconds
    while job.status()["status"] == "running" and time.time() < end:
        time.sleep(.05)
    return job.status()


@pytest.mark.skipif(sys.platform != "win32", reason="the local site stops a solve with taskkill")
@pytest.mark.parametrize("wait", [0, 1.5])
def test_cancel_stops_a_solve_at_any_moment(job, wait):
    assert job.start({}) is None
    time.sleep(wait)
    assert job.cancel() is None
    state = finished(job)
    assert state["status"] == "failed" and "cancelled" in state["message"]
    assert job.cancel() == "No solve is running."


@pytest.mark.skipif(sys.platform != "win32", reason="the local site stops a solve with taskkill")
def test_a_leftover_folder_does_not_stop_the_start(job, tmp_path, monkeypatch):
    edited = tmp_path / "edited"
    edited.mkdir()
    (edited / "minutes.csv").write_text("new")
    (solver_jobs.FOLDER / "projections").mkdir(parents=True)
    (solver_jobs.FOLDER / "partial" / "1").mkdir(parents=True)
    monkeypatch.setattr(solver_jobs, "_projections", edited)
    monkeypatch.setattr(solver_jobs.shutil, "rmtree", lambda *_args, **_kwargs: None)  # Windows kept both folders
    assert job.start({}) is None
    assert (solver_jobs.FOLDER / "projections" / "minutes.csv").read_text() == "new"
    job.cancel()
    assert "cancelled" in finished(job)["message"]


def test_a_failed_start_does_not_stay_running(job, monkeypatch):
    def refuse(*_args):
        raise PermissionError("in use")
    monkeypatch.setattr(job, "_prepare", refuse)
    assert "in use" in job.start({})
    assert job.status()["status"] == "failed"
