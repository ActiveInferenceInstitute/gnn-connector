# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Validate SysML probability literals and both sources of exported beliefs."""

import pytest

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import Origin
from gnn_connector.core.fidelity import Level
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.sources import Options, Source
from gnn_connector.interfaces import api


def _read(annotation, states="state Cold; state Warm;"):
    text = f"state def S {{\n  {annotation}\n  {states}\n}}"
    return api.get("sysml.v2.text").import_(Source.from_text("model.sysml", text))


def _model(d, *, prior_name="D"):
    spec = DiscreteModelSpec(
        states=["Cold", "Warm"],
        factor="S",
        b=[[[1.0], [0.0]], [[0.0], [1.0]]],
        d=d,
        names={"D": prior_name},
    )
    return build_discrete_model(spec, Origin("test"))


@pytest.mark.parametrize(
    "expression",
    [
        "(-0.5, 1.5)",
        "(-0.5, 0.5)",
        "(0.5, foo, 0.5)",
        '(0.5, "0.5")',
        "(0.5, '0.5')",
        "(0.5, 0.3)",
        "(0.5, 0.500002)",
        "(1.0)",
        "()",
        "(0.5,, 0.5)",
        "(0.5, 0.5,)",
        "(0.5 0.5)",
        "(0.5 + 0.5)",
        "(0.5, 0.5) extra",
        "(1e999, 0)",
        "0.5, 0.5",
    ],
)
def test_import_rejects_incomplete_or_invalid_distribution(expression):
    result = _read(f"@Belief {{ probabilities = {expression}; }}")
    assert result.outcome is Outcome.FAILED and result.cir is None
    assert [d.code for d in result.diagnostics] == ["GC-SYSML-004"]
    assert result.diagnostics[0].span.line == 2


@pytest.mark.parametrize(
    "annotation",
    [
        '@Belief { source = "test"; }',
        "@Belief { probabilities = (0, 1); probabilities = (1, 0); }",
        "@Belief { probabilities = (0, 1); } @Belief { probabilities = (1, 0); }",
    ],
)
def test_import_requires_one_distribution_per_annotated_machine(annotation):
    result = _read(annotation)
    assert result.outcome is Outcome.FAILED
    assert result.diagnostics[0].code == "GC-SYSML-004"


def test_import_signed_exponents_and_composite_state_count():
    result = _read(
        '@Belief { probabilities = (+2.5e-1, .75); source = "test"; }',
        "state Cold { state Ice; state Snow; } state Warm;",
    )
    assert result.outcome.succeeded
    assert result.cir.metadata["sysml"]["beliefs"]["S"] == {
        "probabilities": [0.25, 0.75],
        "source": "test",
    }


@pytest.mark.parametrize(
    "states",
    [
        "state A { state B; } state A_B;",
        "state A_B; state A { state B; }",
        "state A { state B_C; } state A_B { state C; }",
    ],
)
def test_belief_states_must_remain_distinct_after_flattening(states):
    result = _read("@Belief { probabilities = (0.25, 0.75); }", states)
    assert result.outcome is Outcome.FAILED and result.cir is None
    assert [item.code for item in result.diagnostics] == ["GC-SYSML-004"]
    assert "ambiguous flattened state" in result.reasons[0]
    assert result.diagnostics[0].span.line == 2


def test_belief_allows_repeated_local_names_with_distinct_paths():
    result = _read(
        "@Belief { probabilities = (0.25, 0.75); }",
        "state A { state X; } state B { state X; }",
    )
    assert result.outcome.succeeded
    assert result.cir.nodes["v:S"].get("domain")["size"] == 2


@pytest.mark.parametrize(
    "values",
    [
        [-1.0, 2.0],
        [0.5, 0.3],
        [1.0],
        [True, False],
        ["0.5", 0.5],
        [None, 1],
        [float("nan"), 1],
        [float("inf"), 0],
    ],
)
@pytest.mark.parametrize("source", ["prior", "posterior", "overridden_prior"])
def test_export_refuses_invalid_beliefs_without_writing_an_artifact(values, source):
    graph = _model([0.5, 0.5] if source == "posterior" else values)
    params = {}
    if source != "prior":
        params["beliefs"] = {"S": values if source == "posterior" else [0.5, 0.5]}
    result = api.get("sysml.v2.text").export(graph, Options(params=params))
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert [d.code for d in result.diagnostics] == ["GC-SYSML-004"]


@pytest.mark.parametrize("override", [False, True])
def test_export_preserves_probabilities_within_tolerance(override):
    connector = api.get("sysml.v2.text")
    prior, posterior = [0, 1], [0.25, 0.7500005]
    params = {"beliefs": {"S": posterior}} if override else {}
    result = connector.export(_model(prior), Options(params=params))
    assert result.outcome.succeeded
    restored = connector.import_(Source("model.sysml", result.artifacts[0].data))
    assert restored.outcome.succeeded
    annotation = restored.cir.metadata["sysml"]["beliefs"]["S"]
    assert annotation["probabilities"] == (posterior if override else prior)
    assert annotation["source"] == ("posterior (beliefs option)" if override else "prior D")


def test_unspecified_prior_still_omits_the_annotation():
    result = api.get("sysml.v2.text").export(_model(None))
    assert result.outcome.succeeded
    assert b"@Belief" not in result.artifacts[0].data
    assert "LOSS-SYSML-NO-BELIEF" in {item.code for item in result.loss.items}


@pytest.mark.parametrize("values", [[0.25, 0.75], [0.25, 0.25]])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("state_first", [False, True])
def test_export_does_not_skip_a_wired_prior_with_an_unpaired_name(values, override, state_first):
    graph = _model(values, prior_name="D_initial")
    if state_first:
        edge = next(e for e in graph.edges if e.source == "d:D_initial")
        edge.source, edge.target = edge.target, edge.source
        edge.attrs.update(
            directed=False, gnn_op="-", group_sources=["S"], group_targets=["D_initial"]
        )
    connector = api.get("sysml.v2.text")
    params = {"beliefs": {"S": [0, 1]}} if override else {}
    result = connector.export(graph, Options(params=params))
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert [item.code for item in result.diagnostics] == ["GC-SYSML-004"]
    assert "d:D_initial" in result.reasons[0]
    assert connector.compare(graph, _model(None, prior_name="D_initial"), Level.L1)


@pytest.mark.parametrize("probabilities", ["(0.5, 0.5)", "(-1, 2)"])
def test_nested_belief_is_not_a_machine_annotation(probabilities):
    result = _read(
        "",
        f"state Cold {{ @Belief {{ probabilities = {probabilities}; }} "
        "state Ice; state Snow; } state Warm;",
    )
    assert result.outcome is Outcome.FAILED
    assert result.diagnostics[0].code == "GC-SYSML-004"


@pytest.mark.parametrize("beliefs", [None, {"S": [0.25, 0.75]}])
def test_prior_name_does_not_assume_an_id(beliefs):
    graph = _model([0, 1])
    prior = graph.nodes.pop("d:D")
    prior.id = "initial"
    graph.nodes[prior.id] = prior
    for edge in graph.edges:
        if edge.source == "d:D":
            edge.source = prior.id
        if edge.target == "d:D":
            edge.target = prior.id
    connector = api.get("sysml.v2.text")
    opts = Options(params={"beliefs": beliefs})
    result = connector.export(graph, opts)
    assert result.outcome.succeeded
    restored = connector.import_(Source("model.sysml", result.artifacts[0].data))
    assert restored.cir.metadata["sysml"]["beliefs"]["S"]["probabilities"] == (
        [0, 1] if beliefs is None else beliefs["S"]
    )
    prior.attrs["values"] = [0.2, 0.2]
    failed = connector.export(graph, opts)
    assert failed.outcome is Outcome.FAILED and not failed.artifacts


def test_visibility_modifiers_preserve_belief_validation():
    valid = "public @Belief { probabilities = (0.2, 0.8); }"
    assert _read(valid).cir.metadata["sysml"]["beliefs"]["S"]["probabilities"] == [0.2, 0.8]
    for annotation in (valid + " " + valid, "private @Belief { probabilities = (-1, 2); }"):
        result = _read(annotation)
        assert result.outcome is Outcome.FAILED
        assert result.diagnostics[0].code == "GC-SYSML-004"


@pytest.mark.parametrize("reserved", ["done", "def", "parallel", "then", "first", "state"])
def test_reserved_state_labels_remain_distinct_from_syntax_and_generated_ids(reserved):
    graph = _model([0.25, 0.75])
    state = next(n for n in graph.variables() if n.get("name") == "S")
    state.attrs["domain"]["labels"] = [reserved, "S0"]
    graph.metadata["terminal_states"] = [1]
    connector = api.get("sysml.v2.text")
    result = connector.export(graph)
    assert result.outcome.succeeded
    restored = connector.import_(Source("model.sysml", result.artifacts[0].data))
    assert restored.outcome.succeeded
    assert not connector.compare(graph, restored.cir, Level.L1)
    assert restored.cir.nodes["v:S"].get("domain")["labels"] == [reserved, "S0"]
    assert restored.cir.metadata["sysml"]["beliefs"]["S"]["probabilities"] == [0.25, 0.75]


@pytest.mark.parametrize(
    "signal", ["accept", "if", "do", "via", "first", "then", "at", "after", "when"]
)
def test_quoted_signals_are_distinct_actions_without_trigger_or_clause_loss(signal):
    spec = DiscreteModelSpec(
        states=["then", "Warm"],
        factor="parallel",
        actions=["noop", signal],
        b=[[[1, 0], [0, 1]], [[0, 1], [1, 0]]],
        d=[1, 0],
    )
    graph = build_discrete_model(spec, Origin("test"))
    connector = api.get("sysml.v2.text")
    result = connector.export(graph)
    assert result.outcome.succeeded
    restored = connector.import_(Source("model.sysml", result.artifacts[0].data))
    assert restored.outcome.succeeded and not restored.loss.items
    assert not connector.compare(graph, restored.cir, Level.L1)
    assert restored.cir.nodes["v:u"].get("domain")["labels"] == ["noop", signal]
    assert restored.cir.metadata["sysml"]["beliefs"]["parallel"]["probabilities"] == [1, 0]


def test_quoted_then_cannot_replace_a_transition_delimiter():
    result = _read("", "state Cold; state Warm; transition first Cold accept 'then' Warm;")
    assert result.outcome is Outcome.FAILED
    assert [item.code for item in result.diagnostics] == ["GC-SYSML-002"]


def test_implicit_source_and_real_transition_clauses_alongside_quoted_names():
    result = _read(
        "@Belief { probabilities = (1, 0); }",
        "state Cold; transition accept 'first' if ready do reset then 'then'; "
        "state 'then'; transition first 'then' accept after 1 [s] then Cold;",
    )
    assert result.outcome.succeeded
    assert result.cir.nodes["v:u"].get("domain")["labels"][0] == "first"
    assert {item.code for item in result.loss.items} == {
        "LOSS-SC-GUARD",
        "LOSS-SC-EXECUTABLE",
        "LOSS-SYSML-TRIGGER",
    }
