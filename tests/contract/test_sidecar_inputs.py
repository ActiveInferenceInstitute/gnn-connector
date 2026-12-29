# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""A matching sidecar hash does not guarantee a readable graph."""

import json

import pytest

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.interfaces import cli


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        "text",
        0,
        {"sidecar_version": sidecar.SIDECAR_VERSION},
        {"sidecar_version": sidecar.SIDECAR_VERSION, "cir": []},
        {"sidecar_version": sidecar.SIDECAR_VERSION, "cir": {}},
        {"sidecar_version": sidecar.SIDECAR_VERSION, "cir": {"nodes": [None]}},
        {"sidecar_version": sidecar.SIDECAR_VERSION, "cir": {"edges": 0}},
    ],
)
def test_load_rejects_malformed_hash_bound_sidecars(body):
    raw = json.dumps(body).encode()
    graph, problem = sidecar.load(raw, sha256_bytes(raw))
    assert graph is None and problem


def test_load_still_checks_the_hash_before_decoding():
    graph, problem = sidecar.load(b"[]", sha256_bytes(b"{}"))
    assert graph is None and "does not match" in problem
    source = CIRGraph(metadata={"example": "valid"})
    artifact = sidecar.build(source)
    restored, problem = sidecar.load(artifact.data, artifact.hash)
    assert problem is None and restored.graph_id == source.graph_id


def test_load_checks_the_original_graph_even_without_an_optional_graph_id():
    cir = CIRGraph().to_dict()
    del cir["graph_id"]
    body = {"sidecar_version": sidecar.SIDECAR_VERSION, "cir": cir}
    raw = json.dumps(body).encode()
    graph, problem = sidecar.load(raw, sha256_bytes(raw))
    assert graph is not None and problem is None
    # dict([]) would silently turn malformed metadata into an empty mapping.
    cir["metadata"] = []
    raw = json.dumps(body).encode()
    graph, problem = sidecar.load(raw, sha256_bytes(raw))
    assert graph is None and "metadata" in problem


@pytest.mark.parametrize("nested", [None, "domain", "name", "id"])
def test_cli_dot_import_reports_invalid_sidecar_as_json(tmp_path, capsys, nested):
    raw = b"[]"
    if nested:
        source = CIRGraph()
        source.add_node(
            Node(
                "s",
                NodeKind.VARIABLE,
                Origin("test"),
                {"domain": "malformed", "role": Role.HIDDEN_STATE.value},
            )
        )
        if nested != "domain":
            source.nodes["s"].attrs.update(domain={"type": "categorical", "size": 2})
        if nested == "name":
            source.nodes["s"].attrs["name"] = []
        cir = source.to_dict()
        if nested == "id":
            # The diagram projection ignores artifacts. Copying mixed IDs used to fail.
            del cir["graph_id"]
            cir["nodes"].append(
                {"id": 1, "kind": "Artifact", "name": "note", "origin": {"connector": "test"}}
            )
        raw = json.dumps({"sidecar_version": sidecar.SIDECAR_VERSION, "cir": cir}).encode()
        graph, problem = sidecar.load(raw, sha256_bytes(raw))
        assert graph is None and ("/id" if nested == "id" else nested) in problem
    path = tmp_path / "sidecar.json"
    path.write_bytes(raw)
    dot = tmp_path / "graph.dot"
    header = sidecar.header_fields(sidecar=sha256_bytes(raw))
    dot.write_text(f"// {header}\ndigraph G {{ a -> b; }}\n")
    args = ["--config-dir", str(tmp_path), "import", "dot.graph", str(dot)]
    assert cli.main([*args, "--param", f"sidecar=@{path}"]) == 1
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    assert result["outcome"] == "failed"
    assert "GC-SC-001" in {item["code"] for item in result["diagnostics"]}


def test_reattach_reports_an_invalid_connector_specific_projection():
    source = CIRGraph(metadata={"settings": ["invalid"]})
    artifact = sidecar.build(source)
    imported = CIRGraph()

    def compare(left, right):
        return list(right.metadata["settings"].items())

    result = sidecar.reattach(imported, artifact.data, artifact.hash, compare)
    assert result.graph is imported and not result.restored
    assert [item.code for item in result.diagnostics] == ["GC-SC-001"]


@pytest.mark.parametrize("unchanged", [True, False])
def test_reattach_reports_copy_failures_without_mutating_the_import(unchanged):
    # An out-of-range JSON number in open metadata cannot be hashed during copy.
    cir = CIRGraph().to_dict()
    del cir["graph_id"]
    imported = CIRGraph()
    if unchanged:
        cir["metadata"]["value"] = "overflow"
    else:
        imported.metadata["value"] = float("inf")
    text = json.dumps({"sidecar_version": sidecar.SIDECAR_VERSION, "cir": cir})
    raw = text.replace('"overflow"', "1e999").encode()
    result = sidecar.reattach(imported, raw, sha256_bytes(raw), lambda *_: [] if unchanged else [1])
    assert result.graph is imported and not result.restored
    assert result.sidecar is None
    assert [item.code for item in result.diagnostics] == ["GC-SC-001"]
