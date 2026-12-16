"""The Solver's Cloud Run deploy (tools/deploy_solver.py, §283): what goes into the image and the services' limits."""
import re
import tomllib

import pytest

from fpl_model import paths
from tools import deploy_solver


def test_requirements_match_the_pins_in_pyproject():
    pins = dict(re.match(r"([\w-]+)==(.+)", d).groups()
                for d in tomllib.loads((paths.ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"])
    lines = (deploy_solver.CLOUD_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
    wanted = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert wanted and all(pins[name] == version for name, version in wanted.items())


def test_services_cap_their_containers():
    run, api = deploy_solver.SERVICES["fpl-solver-run"], deploy_solver.SERVICES["fpl-solver-api"]
    assert run["concurrency"] == 1 and run["timeout"] == 3600 and run["role"] == "solve"
    assert api["role"] == "api"
    for name in deploy_solver.SERVICES:
        args = deploy_solver.deploy_args(name, "image")
        assert f"--max-instances={deploy_solver.SERVICES[name]['max_instances']}" in args
        assert "--min-instances=0" in args and "--cpu-throttling" in args


def test_cleanup_keeps_the_newest_images():
    keep, delete = deploy_solver.cleanup_policy()
    assert keep["action"]["type"] == "Keep" and keep["mostRecentVersions"]["keepCount"] == deploy_solver.KEEP_IMAGES
    assert delete["action"]["type"] == "Delete"


@pytest.mark.needs_data
def test_stage_holds_only_the_package_and_three_data_files(tmp_path):
    """The three data files plus the computed chances of 0 minutes for the cover terms (§297)."""
    deploy_solver.stage(tmp_path)
    data = sorted(p.name for p in (tmp_path / "data").rglob("*") if p.is_file())
    assert data == sorted((*deploy_solver.DATA_FILES, "zero_minute_chances.csv"))
    files = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()]
    assert not [f for f in files if "__pycache__" in f or f.rsplit("/", 1)[-1].startswith("test_")]
    assert "fpl_model/optimizer/cloud_service.py" in files and "Dockerfile" in files
    assert "fpl_model/optimizer/open_fpl_solver/comprehensive_settings.json" in files
