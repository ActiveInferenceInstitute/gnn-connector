# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""The CLI keeps every written artifact inside the requested output directory."""

import pytest

from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.interfaces.cli import _write

UNSAFE = ["../escape.txt", "../../escape.txt", "nested/file.txt", "nested\\file.txt", "..", ".", ""]


def _result(*names: str) -> OperationResult:
    return OperationResult(
        "export",
        "toy.export",
        Outcome.OK,
        artifacts=[Artifact(name, "text/plain", name) for name in names],
    )


@pytest.mark.parametrize("name", UNSAFE)
def test_directory_export_refuses_an_artifact_name_that_leaves_the_directory(tmp_path, name):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unsafe artifact name"):
        _write(_result(name), f"{out}/")
    assert not (tmp_path / "escape.txt").exists()


def test_file_export_refuses_a_traversing_sidecar(tmp_path):
    out = tmp_path / "chosen.dot"
    with pytest.raises(ValueError, match="unsafe artifact name"):
        _write(_result("model.dot", "../escape.txt"), str(out))
    assert not (tmp_path / "escape.txt").exists()


def test_directory_export_still_writes_plain_names(tmp_path):
    out = tmp_path / "out"
    _write(_result("model.dot", "report.json"), str(out))
    assert (out / "model.dot").read_text() == "model.dot"
    assert (out / "report.json").read_text() == "report.json"
