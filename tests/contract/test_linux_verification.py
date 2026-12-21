# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check the Linux verification entry points without provisioning native executables."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "native,expected",
    [
        (
            "modelica",
            {
                "test_live_tank_linearization",
                "test_live_offset_models_have_identical_linearizations",
            },
        ),
        ("tapaal", {"test_live_verification_matches_replay"}),
        (
            "storm",
            {
                "test_live_storm_reachability_and_policy",
                "test_live_storm_belief_exploration",
                "test_live_storm_multi_factor_actions",
                "test_live_storm_checks_both_belief_properties",
                "test_live_storm_rejects_a_broken_model",
            },
        ),
        ("prism", {"test_live_storm_agrees_with_prism_on_the_same_bytes"}),
    ],
)
def test_live_selection_excludes_replay_and_separates_engines(native, expected):
    from scripts.check_linux import native_test_args

    args = native_test_args(native)
    plugin = ("-p", "scripts.check_storm") if native in {"storm", "prism"} else ()
    assert args[:-2] == plugin

    selected = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            *args,
            "tests/contract/test_tapaal.py",
            "tests/contract/test_modelica.py",
            "tests/contract/test_storm.py",
        ],
        cwd=ROOT,
        env={k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    ids = [line.split("::")[-1] for line in selected.stdout.splitlines() if "::" in line]
    assert {case.partition("[")[0] for case in ids} == expected


@pytest.mark.parametrize(
    "cases",
    [
        "",
        "<testcase><skipped/></testcase>",
        "<testcase/><testcase><error/></testcase>",
        "<testcase/><testcase><failure/></testcase>",
    ],
)
def test_native_evidence_requires_a_pass_and_no_failures(tmp_path, cases):
    from scripts.check_linux import results

    report = tmp_path / "native.xml"
    report.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    with pytest.raises(ValueError):
        results(report)


def test_optional_skips_do_not_count_as_passes(tmp_path):
    from scripts.check_linux import results

    report = tmp_path / "storm.xml"
    report.write_text("<testsuite><testcase/><testcase><skipped/></testcase></testsuite>")
    assert results(report) == {"passed": 1, "skipped": 1}


def test_linux_mirror_is_manual_read_only_and_covers_supported_python():
    raw = (ROOT / ".github/workflows/linux.yml").read_text()
    workflow = yaml.safe_load(raw)
    assert workflow["on"] == {"workflow_dispatch": None}
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets" not in raw.lower()
    (job,) = workflow["jobs"].values()
    assert "permissions" not in job and "environment" not in job
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["strategy"]["max-parallel"] == 1
    versions = job["strategy"]["matrix"]["python"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    prefix = "Programming Language :: Python :: "
    supported = {
        line.removeprefix(prefix)
        for line in project["classifiers"]
        if line.startswith(prefix + "3.")
    }
    assert all(re.fullmatch(r"3\.\d+\.\d+", version) for version in versions)
    assert {version.rsplit(".", 1)[0] for version in versions} == supported
    checkout, uv = [step for step in job["steps"] if "uses" in step]
    assert re.fullmatch("actions/checkout@[0-9a-f]{40}", checkout["uses"])
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert re.fullmatch("astral-sh/setup-uv@[0-9a-f]{40}", uv["uses"])
    assert re.fullmatch(r"0\.13\.\d+", uv["with"]["version"])
    assert re.fullmatch("[0-9a-f]{64}", uv["with"]["checksum"])
    assert uv["with"]["require-checksums"] is True
    assert uv["with"]["enable-cache"] is False
    assert uv["with"]["github-token"] == ""
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "./run.sh setup" in commands and "./run.sh gnn-env" in commands
    assert "uv run --frozen python scripts/check_linux.py" in commands
