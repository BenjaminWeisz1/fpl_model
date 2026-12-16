"""Deploy the Solver to Google Cloud Run for the public site (AGENDA "Solver on Cloud Run", §283).

    python -u -X utf8 -m tools.deploy_solver            # check, build the image, deploy both services, record them
    python -u -X utf8 -m tools.deploy_solver --local    # build and run the image with Docker at http://127.0.0.1:8080
    python -u -X utf8 -m tools.deploy_solver --stage    # only write the build folder and print where it is

Run after part 2 (and part 3) each week: the image carries that week's projections, so a deploy is needed whenever
they change. Then rebuild the public site (build_public_site keeps the Solver tab once data/cloud/solver_api.json
exists) and upload it to Cloudflare Pages.

The build folder holds only cloud/Dockerfile, cloud/requirements.txt, the fpl_model package (no tests or caches) and
the three files the solver reads: predicted_points.csv, players_current.csv and minutes.csv, plus
zero_minute_chances.csv, computed here for the cover terms Deep solves use (§297). No other data goes up.
Before building, the projections are checked against FPL's next gameweek, as run_optimizer does, so a stale week can't
ship.

Two services from one image (SERVICES): fpl-solver-run takes the long solves, one per container; fpl-solver-api answers
the quick state and team calls, so they never wait for a solver container. --max-instances caps how many containers
each may run at once, which caps the bill. Beside it (user decisions 2026-12-11/12, set in the console, not here): the
project's Cloud Run CPU quota in REGION is 9,000 milli-vCPU, room for a new revision to start beside the old one (6,000
made a redeploy fail while containers were warm), and an enforced monthly spend cap on Cloud Run pauses the services
when reached (a deploy then fails until the cap is lifted). The Artifact Registry
repository keeps the newest KEEP_IMAGES images. Needs the gcloud CLI, signed in, with the project and region set
(gcloud config set project ...; the repository is REPOSITORY in REGION).
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from fpl_model import paths

REGION = "europe-west1"
REPOSITORY = "fpl-solver"
IMAGE_NAME = "solver"
KEEP_IMAGES = 2
CLOUD_DIR = paths.ROOT / "cloud"
DATA_FILES = ("predicted_points.csv", "players_current.csv", "minutes.csv")
RECORD = paths.CLOUD / "solver_api.json"
SERVICES = {
    "fpl-solver-run": {"role": "solve", "cpu": "2", "memory": "4Gi", "concurrency": 1, "max_instances": 2,
                       "timeout": 3600},
    "fpl-solver-api": {"role": "api", "cpu": "1", "memory": "1Gi", "concurrency": 20, "max_instances": 2,
                       "timeout": 60},
}
IGNORE = shutil.ignore_patterns("__pycache__", "test_*.py", "*.patch", ".cache", "*.pyc")


def check_projections():
    """The projections must cover FPL's next gameweek. Ones made before the latest deadline may ship (the Solver then
    plans the weeks they still cover, run_optimizer.plan_weeks); the run says so."""
    from fpl_model.optimizer import run_optimizer
    fpl = run_optimizer.fetch(f"{run_optimizer.BASE_URL}/bootstrap-static/")
    gws = run_optimizer.plan_weeks(fpl)
    projection = run_optimizer.build_projection(fpl, gws)
    print(f"Projections: GW{gws[0]}-{gws[-1]}, {len(projection)} players")
    first = run_optimizer.forecast_start()
    if first < gws[0]:
        print(f"NOTE: the projections start at GW{first}, before FPL's next gameweek GW{gws[0]}: the Solver plans "
              f"{len(gws)} weeks until part 2 is rerun.")
    return gws[0]


def stage(folder):
    """Write the build folder: Dockerfile, requirements, the package, the three data files and the chances."""
    folder = Path(folder)
    shutil.copy2(CLOUD_DIR / "Dockerfile", folder / "Dockerfile")
    shutil.copy2(CLOUD_DIR / "requirements.txt", folder / "requirements.txt")
    (folder / ".gcloudignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    shutil.copytree(paths.ROOT / "fpl_model", folder / "fpl_model", ignore=IGNORE)
    for name in DATA_FILES:
        source = paths.current_file(name)
        target = folder / source.relative_to(paths.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    # The cover terms (Deep, §297) need each player's chance of 0 minutes; the image gets the computed chances only.
    from fpl_model.optimizer import availability
    chances = folder / paths.current_file(availability.CHANCES_FILE).relative_to(paths.ROOT)
    report = availability.write_chances(chances)
    print(f"Chances of 0 minutes for the cover terms: {report['players']} players, scaling {report.get('factors')}")
    return folder


def gcloud(*args, capture=False):
    exe = shutil.which("gcloud")
    if not exe:
        raise SystemExit("gcloud is not on PATH: install the Google Cloud CLI and open a new terminal.")
    print("> gcloud " + " ".join(args), flush=True)
    done = subprocess.run([exe, *args], check=True, text=True, capture_output=capture)
    return done.stdout.strip() if capture else None


def deploy_args(name, image):
    s = SERVICES[name]
    return ["run", "deploy", name, f"--image={image}", f"--region={REGION}", "--allow-unauthenticated",
            f"--cpu={s['cpu']}", f"--memory={s['memory']}", f"--concurrency={s['concurrency']}",
            f"--max-instances={s['max_instances']}", "--min-instances=0", f"--timeout={s['timeout']}",
            "--cpu-throttling",                 # CPU, and billing, only while a request is open
            "--execution-environment=gen2",
            f"--set-env-vars=SOLVER_SERVICE_ROLE={s['role']}", "--quiet"]


def cleanup_policy():
    return [{"name": f"keep-newest-{KEEP_IMAGES}", "action": {"type": "Keep"},
             "mostRecentVersions": {"keepCount": KEEP_IMAGES}},
            {"name": "delete-the-rest", "action": {"type": "Delete"}, "condition": {"tagState": "any"}}]


def smoke_test(api_url):
    """The API service answers, and reaches FPL from Google's servers (team loading needs it)."""
    with urllib.request.urlopen(f"{api_url}/api/solver/state", timeout=120) as response:
        state = json.loads(response.read())
    if "error" in state:
        print(f"WARNING: the service could not build the page state: {state['error']}")
        return False
    print(f"Smoke test: state answers, GW{state['gws'][0]}-{state['gws'][-1]}, {len(state['players'])} players "
          "(FPL is reachable from Cloud Run)")
    return True


def deploy():
    gameweek = check_projections()
    project = gcloud("config", "get-value", "project", capture=True)
    if not project:
        raise SystemExit("No gcloud project set: gcloud config set project <id>")
    image = f"{REGION}-docker.pkg.dev/{project}/{REPOSITORY}/{IMAGE_NAME}:gw{gameweek:02d}-{time.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="fpl-solver-build-") as tmp:
        stage(tmp)
        gcloud("builds", "submit", tmp, f"--tag={image}")
    with tempfile.TemporaryDirectory() as tmp:
        policy = Path(tmp) / "policy.json"
        policy.write_text(json.dumps(cleanup_policy()), encoding="utf-8")
        gcloud("artifacts", "repositories", "set-cleanup-policies", REPOSITORY, f"--location={REGION}",
               f"--policy={policy}", "--no-dry-run")
    urls = {}
    for name in SERVICES:
        gcloud(*deploy_args(name, image))
        urls[name] = gcloud("run", "services", "describe", name, f"--region={REGION}", "--format=value(status.url)",
                            capture=True)
    run = SERVICES["fpl-solver-run"]
    record = {"api": urls["fpl-solver-api"], "solve": urls["fpl-solver-run"],
              "solves_at_once": run["max_instances"] * run["concurrency"], "image": image, "gameweek": gameweek,
              "deployed_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M")}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Deployed {image}\n  solves: {record['solve']}\n  api:    {record['api']}\nWrote {RECORD}")
    smoke_test(record["api"])
    print("Next: python -m fpl_model.site_export.build_public_site, then upload data/site_public to Cloudflare Pages.")


def run_local():
    """Build and run the image with Docker (both roles in one container), for a test before deploying."""
    check_projections()
    docker = shutil.which("docker")
    if not docker:
        raise SystemExit("docker is not on PATH (start Docker Desktop).")
    with tempfile.TemporaryDirectory(prefix="fpl-solver-build-") as tmp:
        stage(tmp)
        subprocess.run([docker, "build", "-t", "fpl-solver:local", tmp], check=True)
    print("Serving http://127.0.0.1:8080/ (Ctrl+C stops it)", flush=True)
    subprocess.run([docker, "run", "--rm", "-p", "8080:8080", "--cpus=2", "--memory=4g",
                    "-e", "SOLVER_SERVICE_ROLE=both", "fpl-solver:local"], check=False)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--stage" in argv:
        folder = Path(tempfile.mkdtemp(prefix="fpl-solver-build-"))
        stage(folder)
        print(f"Build folder: {folder}")
    elif "--local" in argv:
        run_local()
    else:
        deploy()
    return 0


if __name__ == "__main__":
    sys.exit(main())
