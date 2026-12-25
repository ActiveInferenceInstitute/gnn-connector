# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Bounded build and git subprocesses in the tool framework."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

from gnn_connector.runtime import tools


def _script(tmp_path, name: str, body: str):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_run_closes_stdin(tmp_path):
    tools._run(
        [
            sys.executable,
            "-c",
            "import sys; sys.exit(0 if sys.stdin.read() == '' else 1)",
        ],
        tmp_path,
        timeout=10,
    )


def test_run_times_out_and_reaps_descendants(tmp_path):
    started = time.monotonic()
    with pytest.raises(tools.BuildError, match=r"timed out after 0\.2s \(timeout\)"):
        tools._run(
            ["sh", "-c", "sleep 30 & wait"],
            tmp_path,
            timeout=0.2,
        )
    assert time.monotonic() - started < 10


def test_run_reports_bounded_stderr_diagnostic(tmp_path):
    with pytest.raises(tools.BuildError) as error:
        tools._run(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('z' * 5000); sys.exit(4)",
            ],
            tmp_path,
            timeout=10,
        )
    message = str(error.value)
    assert "failed (exit 4)" in message
    assert "zzz" in message
    assert len(message) < 800


def test_invalid_timeout_configuration_is_a_build_error(monkeypatch):
    monkeypatch.setenv(tools.BUILD_TIMEOUT_ENV, "not-a-number")
    with pytest.raises(tools.BuildError, match="positive number"):
        tools.resolve_build_timeout()
    monkeypatch.setenv(tools.BUILD_TIMEOUT_ENV, "0")
    with pytest.raises(tools.BuildError, match="positive number"):
        tools.resolve_build_timeout()


def test_uv_subprocess_is_bounded(tmp_path, monkeypatch):
    _script(tmp_path, "uv", "sleep 30\n")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv(tools.BUILD_TIMEOUT_ENV, "0.2")
    started = time.monotonic()
    with pytest.raises(tools.BuildError) as error:
        tools._uv(["venv", "--python", "3.12", str(tmp_path / "venv")], tmp_path)
    assert "timed out" in str(error.value)
    assert "timeout" in str(error.value)
    assert time.monotonic() - started < 10


def test_git_checkout_is_bounded(tmp_path, monkeypatch):
    _script(tmp_path, "git", "sleep 30\n")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv(tools.BUILD_TIMEOUT_ENV, "0.2")
    dest = tmp_path / "checkout"
    started = time.monotonic()
    with pytest.raises(tools.BuildError) as error:
        tools.git_checkout("https://example.org/repo.git", "a" * 40, dest)
    assert "timed out" in str(error.value)
    assert time.monotonic() - started < 10


def test_build_step_accepts_explicit_timeout(tmp_path, monkeypatch):
    captured = {}

    def fake_run(argv, cwd, log=None, timeout=None, capture=False):
        captured["timeout"] = timeout
        (cwd / "out").write_text("built", encoding="utf-8")
        return b""

    spec = tools.ToolSpec(
        name="timeout_probe",
        kind=tools.EnvKind.SOURCE,
        executable="probe",
        env_var="GNN_CONNECTOR_TIMEOUT_PROBE",
        env_dir=".timeout-probe",
        pin_keys=("commit",),
    )
    root = tmp_path / "root"
    pin_file = root / spec.pin_file
    pin_file.parent.mkdir(parents=True)
    pin = {
        "kind": "source",
        "sources": [{"git": "https://example.org/repo.git", "commit": "a" * 40, "name": "src"}],
        "build": [{"run": ["echo", "ok"], "timeout": 3}],
        "artifact": "out",
    }
    pin_file.write_text(json.dumps(pin), encoding="utf-8")
    monkeypatch.setattr(tools, "_run", fake_run)
    monkeypatch.setattr(tools, "git_checkout", lambda *a, **k: None)
    monkeypatch.setattr(tools, "_stamp", lambda *a, **k: None)
    target = root / spec.directory / "probe"
    tools._build_source(spec, pin, root, target)
    assert captured == {"timeout": 3}


def test_build_steps_default_to_environment_timeout(tmp_path, monkeypatch):
    captured = {}

    def fake_run(argv, cwd, log=None, timeout=None, capture=False):
        captured["timeout"] = timeout
        (cwd / "out").write_text("built", encoding="utf-8")
        return b""

    monkeypatch.setattr(tools, "_run", fake_run)
    monkeypatch.setattr(tools, "git_checkout", lambda *a, **k: None)
    monkeypatch.setattr(tools, "_stamp", lambda *a, **k: None)
    spec = tools.ToolSpec(
        name="timeout_env_probe",
        kind=tools.EnvKind.SOURCE,
        executable="probe",
        env_var="GNN_CONNECTOR_TIMEOUT_ENV_PROBE",
        env_dir=".timeout-env-probe",
        pin_keys=("commit",),
    )
    root = tmp_path / "root"
    pin_file = root / spec.pin_file
    pin_file.parent.mkdir(parents=True)
    pin = {
        "kind": "source",
        "sources": [{"git": "https://example.org/repo.git", "commit": "a" * 40, "name": "src"}],
        "build": [{"run": ["echo", "ok"]}],
        "artifact": "out",
    }
    pin_file.write_text(json.dumps(pin), encoding="utf-8")
    target = root / spec.directory / "probe"
    tools._build_source(spec, pin, root, target)
    assert captured["timeout"] is None
    monkeypatch.setenv(tools.BUILD_TIMEOUT_ENV, "7")
    assert tools.resolve_build_timeout(captured["timeout"]) == 7.0
