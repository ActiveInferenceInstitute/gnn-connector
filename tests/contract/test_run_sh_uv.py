# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""The gate's uv precondition must name which failure happened."""

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBE_UV = """
import sys

args = sys.argv[1:]
if args == ["--version"]:
    print("uv {version}")
    raise SystemExit(0)
raise SystemExit("unexpected external-tool boundary")
"""

FAILING_PROBE_UV = """
import sys

sys.stderr.write("boom: cannot start\\n")
raise SystemExit(7)
"""

RECORD_UV = """
import json
import sys
from pathlib import Path

args = sys.argv[1:]
if args == ["--version"]:
    print("uv {version}")
    raise SystemExit(0)
with Path({log!r}).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(args) + "\\n")
raise SystemExit(0)
"""


def gate_version() -> str:
    """Return the uv release run.sh requires, so the fixture cannot drift."""
    match = re.search(
        r'^UV_GATE_VERSION="([^"]+)"',
        (ROOT / "run.sh").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert match, "run.sh must declare UV_GATE_VERSION"
    return match.group(1)


def probe_tree(tmp_path: Path, body: str) -> dict[str, str]:
    """Return an environment whose ``uv`` is a script with the given behaviour."""
    tools = tmp_path / "tools"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text("#!" + sys.executable + "\n" + body, encoding="utf-8")
    uv.chmod(0o755)
    return {**os.environ, "PATH": str(tools) + os.pathsep + os.environ["PATH"]}


def run_gate_help(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the help arm through an explicit bash."""
    return subprocess.run(
        ["/bin/bash", str(ROOT / "run.sh"), "help"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_gate_accepts_the_required_uv_version(tmp_path: Path) -> None:
    environment = probe_tree(tmp_path, PROBE_UV.format(version=gate_version()))
    result = run_gate_help(environment)
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout
    for command in ("tool-env", "test-tools", "test-bpl"):
        assert command in result.stdout


def test_gate_refuses_a_different_uv_version(tmp_path: Path) -> None:
    environment = probe_tree(tmp_path, PROBE_UV.format(version="9.9.9"))
    result = run_gate_help(environment)
    assert result.returncode == 2
    assert "found 9.9.9" in result.stderr


def test_gate_reports_uv_probe_failure(tmp_path: Path) -> None:
    result = run_gate_help(probe_tree(tmp_path, FAILING_PROBE_UV))
    assert result.returncode == 3
    assert "failed with exit 7" in result.stderr
    assert "boom: cannot start" in result.stderr


def test_gate_reports_absent_uv(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = run_gate_help({**os.environ, "PATH": str(empty)})
    assert result.returncode == 127
    assert "found none on PATH" in result.stderr


def run_gate(tmp_path: Path, *args: str) -> list[list[str]]:
    log = tmp_path / "uv-calls.jsonl"
    environment = probe_tree(tmp_path, RECORD_UV.format(version=gate_version(), log=str(log)))
    result = subprocess.run(
        ["/bin/bash", str(ROOT / "run.sh"), *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.parametrize("invocation", [("test",), ("all",)])
def test_bare_checks_enforce_the_coverage_floor(
    tmp_path: Path, invocation: tuple[str, ...]
) -> None:
    calls = run_gate(tmp_path, *invocation)
    (pytest_args,) = [args for args in calls if "pytest" in args]
    assert "--cov=gnn_connector" in pytest_args
    assert "--cov-fail-under=0" not in pytest_args


@pytest.mark.parametrize(
    "invocation",
    [
        ("test", "-k", "manifest"),
        ("test", "-m", "opcua"),
        ("test", "tests/contract/test_dec15_reader.py"),
        ("test", "-m", "tapaal and live"),
    ],
)
def test_selector_runs_disable_the_coverage_floor(
    tmp_path: Path, invocation: tuple[str, ...]
) -> None:
    (pytest_args,) = run_gate(tmp_path, *invocation)
    assert "--cov=gnn_connector" in pytest_args
    assert "--cov-fail-under=0" in pytest_args
    selectors = list(invocation[1:])
    assert pytest_args[-len(selectors) :] == selectors


def test_tool_env_dispatches_to_the_registered_builder(tmp_path: Path) -> None:
    (python_args,) = run_gate(tmp_path, "tool-env", "tla")
    assert python_args[:3] == ["run", "--frozen", "python"]
    assert python_args[3] == "-c"
    assert "tools.build" in python_args[4]
    assert python_args[5:] == ["tla"]


def test_test_tools_selects_the_pinned_tool_markers(tmp_path: Path) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected = {
        marker.partition(":")[0]
        for marker in project["tool"]["pytest"]["ini_options"]["markers"]
        if "./run.sh test-tools" in marker
    }
    assert expected
    (pytest_args,) = run_gate(tmp_path, "test-tools")
    assert pytest_args[:3] == ["run", "--frozen", "pytest"]
    markers = pytest_args[pytest_args.index("-m") + 1]
    assert set(markers.split(" or ")) == expected
    assert "--cov-fail-under=0" in pytest_args


def test_test_bpl_selects_the_bpl_marker(tmp_path: Path) -> None:
    (pytest_args,) = run_gate(tmp_path, "test-bpl")
    assert pytest_args[:3] == ["run", "--frozen", "pytest"]
    assert pytest_args[pytest_args.index("-m") + 1] == "bpl"
    assert "--cov-fail-under=0" in pytest_args
