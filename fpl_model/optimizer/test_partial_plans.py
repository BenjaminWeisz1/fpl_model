"""Plans shown as they finish (run_optimizer.py --partial, solver_jobs.py, render_plans_html.py); no solver, no network."""
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from fpl_model.optimizer import render_plans_html, run_optimizer, solver_jobs


def result(score):
    return {"score": score, "picks": pd.DataFrame({"id": [1], "week": [13]}), "solve_status": "Optimal", "mip_gap": 0.0,
            "ft_end": 2.0, "buy": "-", "sell": "-", "chip": "-"}


class PartialWriterTests(unittest.TestCase):
    def test_each_plan_gets_its_own_ranked_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in run_optimizer.SHARED_FILES:
                (out / name).write_text("{}", encoding="utf-8")
            on_solution = run_optimizer.partial_writer(out, {"mode": "standard"}, 3)
            on_solution([result(10.0)])
            on_solution([result(10.0), result(12.0)])
            first = json.loads((out / "partial/1/solver_summary.json").read_text(encoding="utf-8"))
            second = json.loads((out / "partial/2/solver_summary.json").read_text(encoding="utf-8"))
            self.assertEqual((first["plans_expected"], len(first["plans"])), (3, 1))
            self.assertEqual([p["score"] for p in second["plans"]], [12.0, 10.0])
            self.assertTrue(all((out / "partial/2" / name).exists() for name in (*run_optimizer.SHARED_FILES, "plan_2.csv")))

    def test_final_summary_has_no_expected_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_optimizer.write_plans(Path(tmp), [result(1.0)], {"mode": "fast"})
            self.assertNotIn("plans_expected", json.loads((Path(tmp) / "solver_summary.json").read_text(encoding="utf-8")))


class PendingColumnsTests(unittest.TestCase):
    def test_unfinished_plans_are_loading_columns(self):
        week = {"gw": 13, "hits": 0, "transfers": 0, "fts": 1, "bank": 0, "out": [], "in": [], "lineup": [1], "bench": [],
                "captain": 1, "vice": 1, "raw": 5.0}
        inputs = {"gws": [13], "names": {1: "A"}, "points": {(1, 13): 5.0}, "live": {1: {"element_type": 4}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.html"
            render_plans_html.write_html(path, {1: {"objective": 5.0, "weeks": [week]}}, {"objective": 4.0}, inputs,
                                         {"hold": [], "avoid": [], "moves": []}, pending=2)
            page = path.read_text(encoding="utf-8")
        self.assertIn("PLAN 1", page)
        self.assertEqual(page.count('class="spinner"'), 2)
        self.assertIn("Solving plan 3", page)


class JobTests(unittest.TestCase):
    def test_plan_ready_line_publishes_the_replayed_folder(self):
        job = solver_jobs.Job()
        job.state = {"status": "running", "started": 1.0, "plans": 3, "partial": 0, "lines": []}
        ok = subprocess.CompletedProcess([], 0, "", "")
        with patch.object(solver_jobs.subprocess, "run", return_value=ok) as run:
            job._line(f"{run_optimizer.PLAN_READY} 1 C:/x/partial/1")
            for _ in range(100):
                if job.status().get("partial") == 1:
                    break
                time.sleep(0.02)
        self.assertEqual(job.status()["partial"], 1)
        self.assertEqual(job.plans_page(), Path("C:/x/partial/1/plans.html"))
        self.assertIn("C:\\x\\partial\\1", " ".join(run.call_args.args[0]).replace("/", "\\"))
        job.state["status"] = "done"
        self.assertEqual(job.plans_page(), solver_jobs.FOLDER / "plans.html")

    def test_failed_replay_is_not_shown(self):
        job = solver_jobs.Job()
        job.state = {"status": "running", "started": 1.0, "plans": 3, "partial": 0, "lines": []}
        with patch.object(solver_jobs.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "")):
            job._line(f"{run_optimizer.PLAN_READY} 1 C:/x/partial/1")
            for _ in range(50):
                if not job._replaying:
                    break
                time.sleep(0.02)
        self.assertEqual(job.status()["partial"], 0)
        self.assertEqual(job.plans_page(), solver_jobs.FOLDER / "plans.html")

    def test_stopped_run_keeps_its_solved_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for k in (1, 2):
                (folder / "partial" / str(k)).mkdir(parents=True)
                (folder / "partial" / str(k) / "solver_summary.json").write_text(
                    json.dumps({"plans": [{"plan": n} for n in range(1, k + 1)], "plans_expected": 3}), encoding="utf-8")
            job = solver_jobs.Job()
            job.state = {"status": "running", "started": 1.0, "plans": 3, "partial": 1, "lines": [], "stopped": "cancelled"}
            ok = subprocess.CompletedProcess([], 0, "", "")
            with patch.object(solver_jobs, "FOLDER", folder), patch.object(solver_jobs.subprocess, "run", return_value=ok):
                job._stopped()
            summary = json.loads((folder / "partial/2/solver_summary.json").read_text(encoding="utf-8"))
            self.assertNotIn("plans_expected", summary)  # replayed without loading columns
            self.assertEqual((job.status()["status"], job.status()["partial"]), ("stopped", 2))
            self.assertEqual(job.plans_page(), folder / "partial/2/plans.html")

    def test_failed_run_keeps_its_solved_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "partial" / "1").mkdir(parents=True)
            (folder / "partial" / "1" / "solver_summary.json").write_text(
                json.dumps({"plans": [{"plan": 1}], "plans_expected": 3}), encoding="utf-8")
            job = solver_jobs.Job()
            job.state = {"status": "running", "started": 1.0, "plans": 3, "partial": 1, "lines": []}
            ok = subprocess.CompletedProcess([], 0, "", "")
            with patch.object(solver_jobs, "FOLDER", folder), patch.object(solver_jobs.subprocess, "run", return_value=ok):
                job._failed("The plans failed the replay check:\nx")
            self.assertEqual((job.status()["status"], job.status()["partial"]), ("failed", 1))
            self.assertEqual(job.plans_page(), folder / "partial/1/plans.html")

    def test_stop_before_any_plan_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = solver_jobs.Job()
            job.state = {"status": "running", "started": 1.0, "plans": 3, "partial": 0, "lines": [], "stopped": "cancelled"}
            with patch.object(solver_jobs, "FOLDER", Path(tmp)):
                job._stopped()
            self.assertEqual(job.status()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
