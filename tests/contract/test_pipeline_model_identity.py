# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Two models sharing a basename keep distinct state keys, folders and exports."""

from __future__ import annotations

import json
from copy import deepcopy

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.interfaces import api
from gnn_connector.pipeline import run as pipeline


def _graph(name: str) -> CIRGraph:
    graph = CIRGraph(metadata={"model_name": f"Model {name}", "model_kinds": ["flat"]})
    graph.add_node(
        Node(
            "v:state",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": name,
                "role": Role.HIDDEN_STATE.value,
                "domain": {"type": "categorical", "size": 2, "labels": ["off", "on"]},
            },
        )
    )
    return graph


def test_pipeline_same_basename_models_do_not_collide(monkeypatch, tmp_path):
    first = tmp_path / "a" / "model.gnn.md"
    second = tmp_path / "b" / "model.gnn.md"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text("# first model\n", encoding="utf-8")
    second.write_text("# second model\n", encoding="utf-8")
    graphs = {str(first): _graph("alpha"), str(second): _graph("beta")}
    original = api.ModelSource.resolve

    def resolve(self, config=None):
        if isinstance(self.path, CIRGraph):
            return original(self, config)
        graph = graphs.get(str(self.path))
        if graph is None:
            raise AssertionError(f"unexpected model path {self.path}")
        return OperationResult("import", "gnn.model", Outcome.OK, cir=graph)

    monkeypatch.setattr(api.ModelSource, "resolve", resolve)
    config = deepcopy(DEFAULTS)
    out_root = tmp_path / "out"
    summary = pipeline.run(
        models=[first, second], connectors=["dot.graph"], config=config, out_root=out_root
    )
    run_dir = out_root / summary["run_id"]

    matrix = summary["steps"]["C3"]["matrix"]
    assert len(matrix) == 2
    assert len({model for model, _, _ in matrix}) == 2
    assert all(outcome == "ok" for _, _, outcome in matrix)
    assert len(list(run_dir.glob("02_validate/*/model.cir.json"))) == 2

    exports = sorted(run_dir.glob("04_export/*/dot.graph/result.json"))
    assert len(exports) == 2
    by_input: dict[str, str] = {}
    for result_path in exports:
        document = json.loads(result_path.read_text(encoding="utf-8"))
        (input_ref,) = document["inputs"]
        artifact = (result_path.parent / "model.dot").read_text(encoding="utf-8")
        by_input[input_ref["hash"]] = artifact
    assert set(by_input) == {file_hash(first), file_hash(second)}
    assert "alpha" in by_input[file_hash(first)]
    assert "beta" in by_input[file_hash(second)]
    assert by_input[file_hash(first)] != by_input[file_hash(second)]
