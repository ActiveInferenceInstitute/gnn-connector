# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Options profiles, attestation verification and CIR projection edge cases."""

from __future__ import annotations

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.projections import generic_projection, variable_graph_projection
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.prov.attestation import (
    AttestationLog,
    attestation_id,
    build_attestation,
    redact,
    verify_attestation,
)
from gnn_connector.registry.options import UNKNOWN_PROFILE, OptionsSpec


def test_options_check_accepts_only_declared_profiles_without_params():
    spec = OptionsSpec.from_manifest("toy", {"options": {"profiles": ["a", "b"]}})
    assert spec.params is None and spec.profiles == ("a", "b")
    problems = spec.check({}, "c")
    assert [item.code for item in problems] == [UNKNOWN_PROFILE]
    assert spec.check({}, "a") == []
    assert spec.check({}, None) == []

    none = OptionsSpec.from_manifest("toy", {"options": {"profiles": []}})
    assert [item.code for item in none.check({}, "a")] == [UNKNOWN_PROFILE]

    undeclared = OptionsSpec.from_manifest("toy", {})
    assert undeclared.profiles is None
    assert undeclared.check({}, "anything") == []


def _record(*, run_id: str = "run-1", previous: str | None = None) -> dict:
    result = OperationResult(
        "export",
        "dot.graph",
        Outcome.OK,
        inputs=[{"name": "model.dot", "hash": "sha256:" + "a" * 64}],
        artifacts=[Artifact("model.dot", "text/vnd.graphviz", "digraph {}\n")],
        reasons=["ok"],
    )
    return build_attestation(
        result,
        connector_version="0.1.0",
        manifest_hash="sha256:" + "b" * 64,
        config={"seed": 0},
        seed=0,
        run_id=run_id,
        previous=previous,
        time_utc="2026-01-01T00:00:00Z",
    )


def test_attestation_verification_checks_non_redacted_fields_and_commitments():
    record = _record()
    assert verify_attestation(record) == []

    corrupt = {**record, "outcome": "bogus"}
    corrupt["attestation_id"] = attestation_id(corrupt)
    assert any("outcome" in problem for problem in verify_attestation(corrupt))

    redacted = redact(record, ["inputs"])
    assert verify_attestation(redacted) == []
    forged = {**redacted, "outcome": "bogus"}
    forged["attestation_id"] = attestation_id(forged)
    assert any("outcome" in problem for problem in verify_attestation(forged))

    bad_commitment = {
        **record,
        "inputs": {"redacted": True, "commitment": "not-a-sha256"},
    }
    bad_commitment["attestation_id"] = attestation_id(bad_commitment)
    assert any("commitment" in problem for problem in verify_attestation(bad_commitment))

    corrupt_id = {**record, "outcome": "failed"}
    assert any("attestation_id" in problem for problem in verify_attestation(corrupt_id))


def test_attestation_log_verify_runs_the_record_verifier(tmp_path):
    path = tmp_path / "attestations.jsonl"
    log = AttestationLog(path)
    first = _record(run_id="run-1")
    second = _record(run_id="run-2", previous=first["attestation_id"])
    log.append(first)
    log.append(second)
    assert log.verify() == []

    records = log.records()
    records[-1]["outcome"] = "bogus"
    records[-1]["attestation_id"] = attestation_id(records[-1])
    path.write_bytes(b"".join(canonical_json(record) + b"\n" for record in records))
    problems = log.verify()
    assert any("outcome" in problem for problem in problems)

    records[-1]["previous"] = "sha256:" + "0" * 64
    path.write_bytes(b"".join(canonical_json(record) + b"\n" for record in records))
    assert any("chain break" in problem for problem in log.verify())

    path.write_text("{not json\n", encoding="utf-8")
    assert any("unreadable" in problem for problem in log.verify())


def test_generic_projection_sorts_mixed_none_and_string_values():
    graph = CIRGraph(metadata={"model_name": "Mixed"})
    graph.add_node(
        Node(
            "v:1",
            NodeKind.VARIABLE,
            Origin("test"),
            {"name": "shared", "role": None, "domain": None},
        )
    )
    graph.add_node(
        Node(
            "v:2",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "shared",
                "role": Role.HIDDEN_STATE.value,
                "domain": {"type": "categorical", "size": 2},
            },
        )
    )
    graph.add_node(
        Node(
            "v:3",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "unique",
                "role": Role.OBSERVATION.value,
                "domain": {"type": "categorical", "size": 3},
            },
        )
    )
    graph.add_node(Node("c:1", NodeKind.CONTROL, Origin("test"), {"name": "c"}))
    graph.add_node(
        Node("c:2", NodeKind.CONTROL, Origin("test"), {"name": "c", "variant": "button"})
    )
    view = generic_projection(graph, Level.L1)
    assert [row[0] for row in view["variables"]] == ["shared", "shared", "unique"]
    assert [row[1] for row in view["variables"]] == [None, "hidden_state", "observation"]
    assert [row[1] for row in view["controls"]] == [None, "button"]


def test_variable_graph_projection_handles_non_prefixed_ids():
    graph = CIRGraph(metadata={"model_name": "Non-prefixed"})
    graph.add_node(
        Node(
            "alpha",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "alpha",
                "role": Role.HIDDEN_STATE.value,
                "domain": {"type": "categorical", "size": 2},
            },
        )
    )
    graph.add_node(
        Node(
            "beta",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "beta",
                "role": Role.OBSERVATION.value,
                "domain": {"type": "categorical", "size": 2},
            },
        )
    )
    graph.add_node(
        Node(
            "ghost",
            NodeKind.VARIABLE,
            Origin("test"),
            {"name": "ghost", "role": Role.HIDDEN_STATE.value, "undeclared": True},
        )
    )
    graph.add_node(
        Node("dist", NodeKind.DISTRIBUTION, Origin("test"), {"name": "dist", "family": "D"})
    )
    graph.add_edge(Edge("alpha", "beta", EdgeKind.FLOWS_TO, Origin("test")))
    view = variable_graph_projection(graph)
    assert [row[0] for row in view["variables"]] == ["alpha", "beta"]
    assert view["distributions"] == ["dist"]
    assert view["edges"] == [("alpha", "beta", "flows_to", True)]
