# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""The leased child keeps draining output but retains at most one byte past the cap."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import sys
import time

from gnn_connector.runtime.lease import LeaseLimits, run_lease


def _python(source: str) -> list[str]:
    return [sys.executable, "-c", source]


def test_output_over_cap_is_truncated_and_retained_bounded():
    cap = 16
    record = run_lease(
        _python("import sys; sys.stdout.write('x' * 1_000_000)"),
        limits=LeaseLimits(output_bytes=cap),
    )
    assert record.ok
    assert record.truncated
    assert len(record.stdout) <= cap
    assert record.stdout == b"x" * cap
    assert not record.timed_out


def test_output_under_cap_is_preserved_and_not_truncated():
    record = run_lease(
        _python("import sys; sys.stdout.write('hi')"),
        limits=LeaseLimits(output_bytes=1024),
    )
    assert record.ok
    assert not record.truncated
    assert record.stdout == b"hi"


def test_large_stderr_is_also_bounded():
    cap = 8
    record = run_lease(
        _python("import sys; sys.stderr.write('e' * 1_000_000)"),
        limits=LeaseLimits(output_bytes=cap),
    )
    assert record.ok
    assert record.truncated
    assert len(record.stderr) <= cap
    assert record.stdout == b""


def _grandchild_pid(record) -> int:
    match = re.search(rb"grandchild=(\d+)", record.stdout)
    assert match is not None, record.stdout
    return int(match.group(1))


def _kill(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)
    time.sleep(0.05)  # let daemon pipe readers observe EOF and close their streams


def test_child_exit_with_descendant_holding_output_pipe_returns_bounded():
    child = (
        "import subprocess, sys\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
        "print(f'grandchild={p.pid}', flush=True)\n"
        "print('child-done', flush=True)\n"
    )
    started = time.monotonic()
    record = run_lease(_python(child), limits=LeaseLimits(wall_seconds=1))
    elapsed = time.monotonic() - started
    pid = _grandchild_pid(record)
    try:
        assert elapsed < 5
        assert record.exit_code == 0
        assert not record.timed_out
        assert b"child-done" in record.stdout
        assert record.stderr == b""
        assert record.wall_ms < 5000
    finally:
        _kill(pid)


def test_large_stdin_with_exiting_child_returns_bounded():
    child = (
        "import subprocess, sys\n"
        "p = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(10)'], stdin=sys.stdin\n"
        ")\n"
        "print(f'grandchild={p.pid}', flush=True)\n"
        "print('child-done', flush=True)\n"
    )
    payload = b"x" * (1 << 20)
    started = time.monotonic()
    record = run_lease(_python(child), stdin=payload, limits=LeaseLimits(wall_seconds=1))
    elapsed = time.monotonic() - started
    pid = _grandchild_pid(record)
    try:
        assert elapsed < 5
        assert record.exit_code == 0
        assert not record.timed_out
        assert b"child-done" in record.stdout
        assert record.wall_ms < 5000
    finally:
        _kill(pid)
