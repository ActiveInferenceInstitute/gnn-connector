# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Interface file parsing, attestation reconstruction and emitted GNN losses."""

from __future__ import annotations

import json

import pytest

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin
from gnn_connector.core.config import load_config
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.reader import ENV_VAR
from gnn_connector.interfaces import api, cli, mcp_server
from gnn_connector.prov.attestation import verify_attestation


@pytest.mark.parametrize(
    ("approval_text", "keys_text"),
    [
        ("[]", json.dumps({"human": "00"})),
        ("{", json.dumps({"human": "00"})),
        (json.dumps({"approval_version": "0.1"}), "[]"),
        (json.dumps({"approval_version": "0.1"}), json.dumps({"human": 1})),
        (json.dumps({"approval_version": "0.1"}), json.dumps({"human": "zz"})),
    ],
)
def test_cli_dispatch_reports_malformed_approval_and_keys_as_failed(
    tmp_path, capsys, approval_text, keys_text
):
    approval = tmp_path / "approval.json"
    keys = tmp_path / "keys.json"
    artifact = tmp_path / "artifact.bin"
    approval.write_text(approval_text, encoding="utf-8")
    keys.write_text(keys_text, encoding="utf-8")
    artifact.write_bytes(b"artifact")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    code = cli.main(
        [
            "--config-dir",
            str(config_dir),
            "dispatch",
            "c2sim.message",
            str(artifact),
            "--approval",
            str(approval),
            "--keys",
            str(keys),
        ]
    )
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["outcome"] == "failed"
    assert report["reasons"]
    assert "TypeError" not in report["reasons"][0]
    assert "AttributeError" not in report["reasons"][0]


@pytest.mark.parametrize(
    ("keys_text", "approval_text", "needle"),
    [
        ("[]", "{}", "keys"),
        (json.dumps({"human": "zz"}), "{}", "keys"),
        (json.dumps({"human": "00"}), "[]", "approval"),
        (json.dumps({"human": "00"}), "{", "approval"),
    ],
)
def test_mcp_dispatch_returns_a_structured_failure_for_malformed_files(
    tmp_path, monkeypatch, keys_text, approval_text, needle
):
    keys = tmp_path / "keys.json"
    approval = tmp_path / "approval.json"
    artifact = tmp_path / "artifact.bin"
    keys.write_text(keys_text, encoding="utf-8")
    approval.write_text(approval_text, encoding="utf-8")
    artifact.write_bytes(b"artifact")
    monkeypatch.setattr(mcp_server, "load_config", lambda: {"approvals": {"keys_file": str(keys)}})
    result = mcp_server.gc_dispatch("c2sim.message", str(artifact), str(approval))
    assert result["outcome"] == "failed"
    assert any(needle in reason for reason in result["reasons"])


def test_cli_attest_carries_artifacts_loss_and_evidence(tmp_path, capsys):
    artifact_hash = "sha256:" + "a" * 64
    input_hash = "sha256:" + "b" * 64
    loss = LossReport(
        "dot.graph",
        "export",
        Level.L1,
        [LossItem("LOSS-TEST", LossSeverity.WARN, "detail")],
    ).to_dict()
    document = {
        "operation": "export",
        "connector": "dot.graph",
        "outcome": "ok_with_warnings",
        "reasons": [],
        "diagnostics": [],
        "artifacts": [
            {
                "name": "model.dot",
                "hash": artifact_hash,
                "media_type": "text/vnd.graphviz",
            }
        ],
        "inputs": [{"name": "model.gnn.md", "hash": input_hash}],
        "loss": loss,
        "data": {
            "mapping_profile": {
                "name": "profile",
                "version": "1",
                "hash": "sha256:" + "c" * 64,
            }
        },
    }
    path = tmp_path / "result.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    assert cli.main(["--config-dir", str(config_dir), "attest", str(path)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["outputs"] == [
        {"name": "model.dot", "hash": artifact_hash, "media_type": "text/vnd.graphviz"}
    ]
    assert record["loss_summary"] == {"info": 0, "warn": 1, "error": 0}
    assert record["loss_level"] == {"claimed": "L1", "achieved": "L1"}
    assert record["evidence"]["mapping_profile"]["name"] == "profile"
    assert verify_attestation(record) == []


def _process_graph() -> CIRGraph:
    graph = CIRGraph(metadata={"model_name": "process", "model_kinds": ["flat"]})
    graph.add_node(Node("p:1", NodeKind.PROCESS, Origin("test"), {"name": "task"}))
    return graph


def _fake_import(monkeypatch, graph: CIRGraph):
    connector = api.get("dot.graph")
    monkeypatch.setattr(
        type(connector),
        "import_",
        lambda self, src, opts=None: OperationResult("import", self.id, Outcome.OK, cir=graph),
    )
    return connector


def test_import_emit_gnn_adopts_emitted_loss_when_the_importer_had_none(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, "none")
    _fake_import(monkeypatch, _process_graph())
    source = tmp_path / "input.dot"
    source.write_text("digraph { a; }\n", encoding="utf-8")
    result = api.import_(
        "dot.graph", source, emit_gnn=True, config=load_config(tmp_path, environ={})
    )
    assert result.loss is not None
    assert [item.code for item in result.loss.items] == ["LOSS-GNN-NODES-NOT-REPRESENTED"]
    assert result.loss.items[0].severity is LossSeverity.INFO
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.artifact("model.gnn.md").name == "model.gnn.md"
    assert result.to_dict()["loss"]["items"][0]["code"] == "LOSS-GNN-NODES-NOT-REPRESENTED"


def test_import_emit_gnn_settles_error_loss_as_failed(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, "none")
    _fake_import(monkeypatch, _process_graph())
    source = tmp_path / "input.dot"
    source.write_text("digraph { a; }\n", encoding="utf-8")
    emitted = OperationResult(
        "export",
        "gnn.model",
        Outcome.OK,
        artifacts=[Artifact("model.gnn.md", "text/markdown; variant=gnn", "# emitted\n")],
        loss=LossReport(
            "gnn.model",
            "export",
            Level.L2,
            [LossItem("LOSS-GNN-TEST", LossSeverity.ERROR, "rejected")],
        ),
    )
    monkeypatch.setattr(api, "_emit_gnn", lambda cir, config: emitted)
    result = api.import_(
        "dot.graph", source, emit_gnn=True, config=load_config(tmp_path, environ={})
    )
    assert result.loss is not None and result.loss.has_errors
    assert result.outcome is Outcome.FAILED
    assert result.reasons and "error-severity" in result.reasons[0]
    assert result.artifact("model.gnn.md").name == "model.gnn.md"
