# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Cassandra MDP starts survive the text and CIR boundaries without a sidecar."""

import pytest

from gnn_connector import import_, roundtrip
from gnn_connector.cir.validate import UNSPECIFIED
from gnn_connector.connectors.pomdp.cassandra import parse, write
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.fidelity import Level
from gnn_connector.interfaces import api

MDP = """discount: 0.95
values: reward
states: s0 s1
actions: hold
start: 0.25 0.75
T: hold identity
"""


@pytest.mark.parametrize(
    ("start", "expected"),
    [("0.25 0.75", [0.25, 0.75]), ("uniform", [0.5, 0.5]), ("s1", [0.0, 1.0])],
)
def test_mdp_start_roundtrips_as_a_distribution(tmp_path, start, expected):
    text = MDP.replace("0.25 0.75", start)
    doc = parse(text)
    assert doc.is_mdp and doc.start == expected
    assert parse(write(doc)).start == expected
    path = tmp_path / "source.mdp"
    path.write_text(text)
    result = roundtrip("pomdp.cassandra", path, config=DEFAULTS)
    assert result.data["pass"] and result.data["level_achieved"] == "L2"
    losses = result.data["stages"][1]["loss"]["items"]
    assert all(item["code"] != "LOSS-POMDP-START" for item in losses)
    exported = result.artifact("model.pomdp").data
    assert parse(exported.decode()).start == expected
    path.write_bytes(exported)
    restored = import_("pomdp.cassandra", path, config=DEFAULTS)
    assert restored.outcome.succeeded
    assert restored.cir.nodes["d:D"].get("values") == expected


@pytest.mark.parametrize("replacement", [UNSPECIFIED, [0.75, 0.25]])
def test_mdp_l2_detects_missing_or_changed_start(tmp_path, replacement):
    path = tmp_path / "source.mdp"
    path.write_text(MDP)
    graph = import_("pomdp.cassandra", path, config=DEFAULTS).cir
    changed = graph.copy()
    changed.nodes["d:D"].attrs["values"] = replacement
    differences = api.get("pomdp.cassandra").compare(graph, changed, Level.L2)
    assert [item["field"] for item in differences] == ["start"]


@pytest.mark.parametrize(
    "invalid", [[0.4, 0.4], [-0.2, 1.2], [float("nan"), 0.5], [True, False], [None, 1]]
)
def test_mdp_refuses_invalid_start_before_writing(tmp_path, invalid):
    path = tmp_path / "source.mdp"
    path.write_text(MDP)
    graph = import_("pomdp.cassandra", path, config=DEFAULTS).cir
    graph.nodes["d:D"].attrs["values"] = invalid
    result = api.get("pomdp.cassandra").export(graph)
    assert not result.outcome.succeeded and not result.artifacts


@pytest.mark.parametrize(
    ("value", "shape"), [([1.0], [1]), ("not a vector", [2]), ([0.5, 0.500005], [2])]
)
def test_malformed_prior_cannot_be_treated_as_an_unspecified_start(tmp_path, value, shape):
    path = tmp_path / "source.mdp"
    path.write_text(MDP)
    graph = import_("pomdp.cassandra", path, config=DEFAULTS).cir
    graph.nodes["d:D"].attrs.update(values=value, shape=shape)
    result = api.get("pomdp.cassandra").export(graph)
    assert not result.outcome.succeeded and not result.artifacts


def test_start_accepted_by_both_cir_and_cassandra_round_trips(tmp_path):
    path = tmp_path / "source.mdp"
    path.write_text(MDP.replace("0.25 0.75", "0.5 0.5000005"))
    result = roundtrip("pomdp.cassandra", path, config=DEFAULTS)
    assert result.data["pass"] and result.data["level_achieved"] == "L2"
