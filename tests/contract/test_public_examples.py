# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Public interoperability checks using the packaged implementations and fixtures."""

import json
from importlib.metadata import distribution
from pathlib import Path

import pytest

from gnn_connector import export, import_, roundtrip
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest

ROOT = Path(__file__).resolve().parents[2]


def test_manifest_catalog() -> None:
    catalog = (ROOT / "docs/connectors/README.md").read_text()
    entries = sorted(MANIFEST_DIR.glob("*.yaml"))
    assert entries
    for path in entries:
        manifest = load_manifest(path)
        assert manifest.id == path.stem
        assert f"[`{manifest.id}`](../../src/gnn_connector/data/manifests/{path.name})" in catalog


def test_dot_layout_loss_does_not_hide_structural_agreement() -> None:
    result = roundtrip("dot.graph", ROOT / "tests/corpus/tools/graphviz_appendix_e.dot")
    assert result.outcome.succeeded
    assert result.data["level_achieved"] == "L1"
    assert result.data["pass"] and not result.data["differences"]
    losses = result.data["stages"][0]["loss"]["items"]
    assert [loss["code"] for loss in losses] == ["LOSS-DOT-ATTRIBUTES"]


def test_graphml_preserves_structure_without_loss() -> None:
    result = roundtrip("graphml.graph", ROOT / "tests/corpus/tools/networkx_style_lab.graphml")
    assert result.outcome.succeeded
    assert result.data["pass"] and not result.data["differences"]
    assert all(not stage["loss"]["items"] for stage in result.data["stages"])


def test_bpmn_to_dot() -> None:
    model = import_("bpmn.process", ROOT / "examples/bpmn/order_to_cash.bpmn")
    assert model.outcome.succeeded and model.cir is not None
    graph = export("dot.graph", model.cir)
    assert graph.outcome.succeeded and graph.artifacts


def test_installed_connect_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Invoke the installed provider with the argument list sent by a GNN host."""
    commands = distribution("gnn-connector").entry_points
    (extension,) = commands.select(group="gnn.cli", name="connect")
    (standalone,) = commands.select(group="console_scripts", name="gnn-connector")
    assert extension.value == standalone.value
    connect = extension.load()

    assert connect(["list", "--family", "diagram"]) == 0
    diagrams = json.loads(capsys.readouterr().out)["connectors"]
    assert "dot.graph" in {item["id"] for item in diagrams}
    assert all(item["family"] == "diagram" for item in diagrams)

    source = tmp_path / "two nodes.dot"
    source.write_text("digraph { sensor -> estimate; }", encoding="utf-8")
    assert connect(["roundtrip", "dot.graph", str(source)]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["pass"] and data["level_achieved"] == "L1"

    assert connect(["describe", "unknown.connector"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "failed"
