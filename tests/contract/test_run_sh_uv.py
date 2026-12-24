# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""The gate's uv precondition must name which failure happened."""

import os
import re
import subprocess
import sys
from pathlib import Path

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
