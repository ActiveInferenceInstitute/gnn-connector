# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""The leased child keeps draining output but retains at most one byte past the cap."""

import sys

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
