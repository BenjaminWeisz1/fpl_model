"""Deploy the hourly price logger to Google Cloud: a Cloud Run job started by Cloud Scheduler, writing to a bucket.

    python -u -X utf8 -m tools.deploy_price_logger          # set up or update everything, then run the job once
    python -u -X utf8 -m tools.deploy_price_logger --pull   # copy the bucket's new files into data/raw/fpl_prices

The job runs fpl_model/prices/log_prices.py (PRICES.md) at minute 5 of every hour, UTC, and writes one gzipped CSV per
run to the bucket <project>-fpl-prices, mounted at /mnt/prices. The image holds only fpl_model/paths.py and
fpl_model/prices/ (cloud/price_logger/Dockerfile); no data goes up. Unlike the Solver it needs no weekly redeploy:
deploy once, and again only when log_prices.py changes.

What caps the bill: the job runs one task (1 vCPU, 512 MiB) for about 10 seconds, at most 2 minutes, once an hour;
about 720 runs a month sit inside Cloud Run's free allowance. Cloud Scheduler gives 3 jobs free per billing account
(this is one). The bucket grows by about 17 KB an hour, about 150 MB a season. Each redeploy leaves a ~50 MB image in
Artifact Registry (old ones are not deleted). Worst case well under $1 a month. The project's enforced spend cap covers
Cloud Run (the job), not Cloud Storage or Cloud Scheduler, which can cost only cents.

Identity: the job and the scheduler both use the service account fpl-price-logger, which may only write objects to
this bucket (roles/storage.objectUser) and start this job (roles/run.invoker). Needs the gcloud CLI, signed in, with
the project set, as for deploy_solver.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from fpl_model import paths
from tools.deploy_solver import REGION, REPOSITORY, gcloud

JOB = "fpl-price-logger"
SCHEDULE_JOB = "fpl-price-logger-hourly"
SCHEDULE = "5 * * * *"  # minute 5 of every hour, UTC: FPL's nightly price change (about 01:30 UK) falls between two runs
IMAGE_NAME = "price-logger"
ACCOUNT_NAME = "fpl-price-logger"
MOUNT = "/mnt/prices"
DOCKERFILE = paths.ROOT / "cloud" / "price_logger" / "Dockerfile"
RECORD = paths.CLOUD / "price_logger.json"
SERVICES_NEEDED = ("run.googleapis.com", "cloudscheduler.googleapis.com", "cloudbuild.googleapis.com",
                   "artifactregistry.googleapis.com", "storage.googleapis.com", "iam.googleapis.com")
PULL_EXCLUDE = r"(^|/)runs\.log$|\.tmp$"  # the cloud's own run log and unfinished writes stay in the bucket


def bucket_name(project):
    return f"{project}-fpl-prices"


def account_email(project):
    return f"{ACCOUNT_NAME}@{project}.iam.gserviceaccount.com"


def exists(*args):
    """Whether a gcloud describe succeeds (the resource exists)."""
    exe = shutil.which("gcloud")
    return subprocess.run([exe, *args], capture_output=True, text=True).returncode == 0


def stage(folder):
    """The build folder: the Dockerfile, fpl_model/paths.py and fpl_model/prices/ only."""
    folder = Path(folder)
    shutil.copy2(DOCKERFILE, folder / "Dockerfile")
    (folder / "fpl_model").mkdir()
    shutil.copy2(paths.ROOT / "fpl_model" / "paths.py", folder / "fpl_model" / "paths.py")
    shutil.copytree(paths.ROOT / "fpl_model" / "prices", folder / "fpl_model" / "prices",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test_*.py", "*.md"))
    return folder


def job_args(verb, image, bucket, account):
    args = ["run", "jobs", verb, JOB, f"--image={image}", f"--region={REGION}", "--tasks=1", "--parallelism=1",
            "--max-retries=1", "--task-timeout=120s", "--cpu=1", "--memory=512Mi", f"--service-account={account}",
            "--quiet"]  # jobs always run in the second-generation environment, which Cloud Storage volumes need
    if verb == "create":
        args += [f"--add-volume=name=prices,type=cloud-storage,bucket={bucket}",
                 f"--add-volume-mount=volume=prices,mount-path={MOUNT}"]
    return args


def schedule_args(verb, project, account):
    uri = f"https://run.googleapis.com/v2/projects/{project}/locations/{REGION}/jobs/{JOB}:run"
    return ["scheduler", "jobs", verb, "http", SCHEDULE_JOB, f"--location={REGION}", f"--schedule={SCHEDULE}",
            "--time-zone=Etc/UTC", f"--uri={uri}", "--http-method=POST", f"--oauth-service-account-email={account}",
            "--quiet"]


def deploy():
    project = gcloud("config", "get-value", "project", capture=True)
    if not project:
        raise SystemExit("No gcloud project set: gcloud config set project <id>")
    bucket, account = bucket_name(project), account_email(project)
    gcloud("services", "enable", *SERVICES_NEEDED)

    if not exists("storage", "buckets", "describe", f"gs://{bucket}"):
        gcloud("storage", "buckets", "create", f"gs://{bucket}", f"--location={REGION}", "--uniform-bucket-level-access",
               "--public-access-prevention", "--default-storage-class=STANDARD")
    if not exists("iam", "service-accounts", "describe", account):
        gcloud("iam", "service-accounts", "create", ACCOUNT_NAME, "--display-name=FPL price logger")
    gcloud("storage", "buckets", "add-iam-policy-binding", f"gs://{bucket}", f"--member=serviceAccount:{account}",
           "--role=roles/storage.objectUser", "--quiet")

    image = f"{REGION}-docker.pkg.dev/{project}/{REPOSITORY}/{IMAGE_NAME}:{time.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="fpl-price-logger-build-") as tmp:
        stage(tmp)
        gcloud("builds", "submit", tmp, f"--tag={image}")

    job_exists = exists("run", "jobs", "describe", JOB, f"--region={REGION}")
    gcloud(*job_args("update" if job_exists else "create", image, bucket, account))
    gcloud("run", "jobs", "add-iam-policy-binding", JOB, f"--region={REGION}", f"--member=serviceAccount:{account}",
           "--role=roles/run.invoker", "--quiet")

    schedule_exists = exists("scheduler", "jobs", "describe", SCHEDULE_JOB, f"--location={REGION}")
    gcloud(*schedule_args("update" if schedule_exists else "create", project, account))

    gcloud("run", "jobs", "execute", JOB, f"--region={REGION}", "--wait")
    listing = gcloud("storage", "ls", "--recursive", f"gs://{bucket}", capture=True)
    print(listing)

    record = {"job": JOB, "schedule": f"{SCHEDULE} UTC", "bucket": f"gs://{bucket}", "image": image,
              "service_account": account, "deployed_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M")}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Deployed {image}; the job runs at minute 5 of every hour UTC. Wrote {RECORD}")


def pull():
    """Copy the bucket's snapshots into data/raw/fpl_prices; existing local files are never replaced."""
    project = gcloud("config", "get-value", "project", capture=True)
    paths.FPL_PRICES.mkdir(parents=True, exist_ok=True)
    gcloud("storage", "rsync", f"gs://{bucket_name(project)}", str(paths.FPL_PRICES), "--recursive", "--no-clobber",
           f"--exclude={PULL_EXCLUDE}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--pull" in argv:
        pull()
    else:
        deploy()
    return 0


if __name__ == "__main__":
    sys.exit(main())
