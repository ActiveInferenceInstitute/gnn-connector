# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""``gnn.model`` refuses artifact and source names that could leave their directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn_connector.connectors import gnn_model
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.sources import Options, Source
from gnn_connector.gnn_bridge.reader import ENV_VAR
from gnn_connector.interfaces import api

ROOT = Path(__file__).resolve().parents[2]
DOT = ROOT / "tests/corpus/tools/graphviz_appendix_e.dot"
UNSAFE_NAMES = ["../evil.md", "nested/evil.md", "nested\\evil.md", ".", "..", ""]


def _cir():
    loaded = api.import_("dot.graph", DOT)
    assert loaded.outcome.succeeded and loaded.cir is not None
    return loaded.cir


class _Work:
    def __init__(self, work: Path) -> None:
        self.work = work

    def __call__(self, prefix: str = "") -> _Work:
        return self

    def __enter__(self) -> str:
        return str(self.work)

    def __exit__(self, *args: object) -> bool:
        return False


def test_gnn_model_export_refuses_traversal_names(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, "none")
    cir = _cir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(gnn_model.tempfile, "TemporaryDirectory", _Work(work))
    connector = api.get("gnn.model")

    for name in UNSAFE_NAMES:
        result = api.export("gnn.model", cir, params={"name": name})
        assert result.outcome in (Outcome.FAILED, Outcome.REFUSED)
        assert not result.artifacts
        direct = connector.export(cir, Options(params={"name": name}))
        assert direct.outcome is Outcome.FAILED
        assert not direct.artifacts
        assert "unsafe GNN model name" in direct.reasons[0]

    assert not (tmp_path / "evil.md").exists()
    assert list(work.iterdir()) == []


def test_gnn_model_import_refuses_a_traversing_source_name(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, "none")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(gnn_model.tempfile, "TemporaryDirectory", _Work(work))
    connector = api.get("gnn.model")

    result = connector.import_(Source.from_text("../evil.md", "not a model"))
    assert result.outcome is Outcome.FAILED
    assert not result.cir
    assert "unsafe GNN model name" in result.reasons[0]
    assert not (tmp_path / "evil.md").exists()
    assert list(work.iterdir()) == []


def test_gnn_model_default_artifact_name_still_works(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "none")
    result = api.export("gnn.model", _cir())
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.artifact("model.gnn.md").name == "model.gnn.md"
    assert all(item.code == "GC-GNN-020" for item in result.diagnostics)


@pytest.mark.parametrize("name", ["model.gnn.md", "custom-model.md"])
def test_gnn_model_accepts_plain_artifact_names(monkeypatch, name):
    monkeypatch.setenv(ENV_VAR, "none")
    result = api.export("gnn.model", _cir(), params={"name": name})
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.artifact(name).name == name
