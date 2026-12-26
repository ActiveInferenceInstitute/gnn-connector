# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""A probe that exits 0 with invalid JSON yields structured failures, not tracebacks."""

from __future__ import annotations

import pytest

from gnn_connector.core.outcomes import Outcome
from gnn_connector.gnn_bridge import reader


def _stub(tmp_path, payload: str):
    path = tmp_path / "stub-python"
    path.write_text(f"#!/bin/sh\nprintf '%s' '{payload}'\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("payload", ["not json", "[]", "null"])
def test_probe_non_json_or_non_object_stdout_is_a_structured_failure(
    monkeypatch, tmp_path, payload
):
    stub = _stub(tmp_path, payload)
    monkeypatch.setenv(reader.ENV_VAR, str(stub))
    model = tmp_path / "model.gnn.md"
    model.write_text("# model\n", encoding="utf-8")

    assert reader.gnn_identity(str(stub)) is None

    read = reader.read_gnn(model)
    assert read.outcome is Outcome.FAILED
    assert read.record is None
    assert "invalid response" in read.reasons[0]

    checked = reader.typecheck_gnn([model])
    assert checked.outcome is Outcome.FAILED
    assert checked.record is None
    assert "invalid response" in checked.reasons[0]

    capabilities = reader.gnn_capabilities()
    assert capabilities.outcome is Outcome.FAILED
    assert capabilities.record is None
    assert "invalid response" in capabilities.reasons[0]
