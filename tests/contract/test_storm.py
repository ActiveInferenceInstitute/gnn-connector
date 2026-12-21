# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Closed-form controls for Storm and failures that must not produce evidence."""

import json
import os
from fractions import Fraction
from hashlib import sha256

import pytest

from gnn_connector import export, validate_target
from gnn_connector.cir.annotations import validate_annotations
from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import Origin
from gnn_connector.connectors.prism.output import parse_results
from gnn_connector.connectors.storm.output import StormOutputError, parse_output
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact
from gnn_connector.interfaces import api
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord


def trial(*, controlled=True, mixed=False):
    """Retry can return to ready. A direct attempt always terminates."""

    def row(direct, retry):
        return [direct, retry] if controlled else [retry]

    spec = DiscreteModelSpec(
        states=["ready", "win", "loss"],
        actions=["direct", "retry"] if controlled else ["retry"],
        controllable=controlled,
        factor="stage",
        action="attempt",
        observation="signal",
        b=[
            [row(0, 0.5), row(0, 0), row(0, 0)],
            [row(0.5, 0.375), row(1, 1), row(0, 0)],
            [row(0.5, 0.125), row(0, 0), row(1, 1)],
        ],
        d=[0.5, 0, 0.5] if mixed else [1, 0, 0],
        # Ready and loss are indistinguishable to a POMDP policy.
        observations=["other", "success"],
        a=[[1, 0, 1], [0, 1, 0]],
        c=[0, 1],
    )
    graph = build_discrete_model(spec, Origin("storm.check"))
    graph.metadata["model_parameters"]["num_timesteps"] = 2
    return graph


def require_engine(name):
    spec = tools.get(name)
    if os.getenv(spec.env_var, "").lower() in tools.DISABLED:
        pytest.skip(f"set {spec.env_var} for the live Storm controls")
    assert tools.locate(spec) is not None, f"cannot run {spec.env_var}"


def switched_trial():
    """Add an independent switch with a second preferred observation and action."""
    switch = DiscreteModelSpec(
        states=["off", "on"],
        actions=["hold", "set"],
        factor="toggle",
        action="flip",
        observation="flag",
        b=[[[1, 0], [0, 0]], [[0, 1], [1, 1]]],
        d=[1, 0],
        observations=["no", "yes"],
        a=[[1, 0], [0, 1]],
        c=[0, 1],
        names={x: x + "2" for x in "ABCD"},
    )
    return build_discrete_model(switch, Origin("storm.check"), graph=trial())


@pytest.mark.storm
@pytest.mark.live
@pytest.mark.parametrize("fmt", ["prism", "jani"])
@pytest.mark.parametrize(
    "kind,layout,mixed",
    [
        ("dtmc", "factored", False),
        ("mdp", "factored", False),
        ("mdp", "flat", True),
    ],
)
def test_live_storm_reachability_and_policy(fmt, kind, layout, mixed):
    require_engine("storm")
    controlled = kind == "mdp"
    graph = trial(controlled=controlled, mixed=mixed)
    result = export(
        "storm.check", graph, params={"format": fmt, "model_type": kind, "layout": layout}
    )
    assert result.outcome.succeeded, result.to_dict()
    assert result.tools[0]["version"]
    assert result.loss.claimed_level.value == "L0"
    data = result.data["storm"]
    # v = 3/8 + v/2. On the last step, direct beats retry when available.
    # Cumulative reward over two steps only counts a win on step one.
    win, repeat = Fraction(3, 8), Fraction(1, 2)
    last = Fraction(1, 2) if controlled else win
    expected = [win / (1 - repeat), win + repeat * last]
    if fmt == "prism":
        expected.append(last)
    values = [float(x / (2 if mixed else 1)) for x in expected]
    assert [r["value"] for r in data["results"]] == pytest.approx(values)
    assert result.cir.graph_id == graph.graph_id and graph.annotations is None
    assert result.cir.annotations == data["annotations"]
    assert not validate_annotations(graph, result.cir.annotations)
    items = data["annotations"]["annotations"]
    assert all(item["source"]["artifact_hash"] == result.artifacts[0].hash for item in items)
    points = [item["entries"][0] for item in items if item["kind"] == "value"]
    assert [p["value"] for p in points] == pytest.approx(values)
    if mixed:
        assert points[0]["belief"] == [{"node": "v:stage", "probabilities": [0.5, 0, 0.5]}]
    else:
        assert points[0]["state"] == [{"node": "v:stage", "value": 0}]
    strategies = [item for item in items if item["kind"] == "strategy"]
    if not controlled:
        assert not strategies
        return
    (policy,) = strategies
    assert policy["property"] == items[0]["property"]
    assert len(policy["entries"]) == 3
    (ready,) = [e for e in policy["entries"] if e["state"] == [{"node": "v:stage", "value": 0}]]
    assert ready["actions"] == [{"action": [{"node": "v:attempt", "value": 1}], "probability": 1.0}]
    assert data["leases"]["scheduler0"]["exit_code"] == 0


@pytest.mark.storm
@pytest.mark.live
def test_live_storm_belief_exploration():
    require_engine("storm")
    require_engine("storm_pomdp")
    result = export("storm.check", trial(), params={"model_type": "pomdp"})
    assert result.outcome.succeeded, result.to_dict()
    assert result.tools[0]["name"] == "storm-pomdp" and result.tools[0]["version"]
    (checked,) = result.data["storm"]["results"]
    # Always retry attains 3/4 even without knowing whether retry is still possible.
    # Full observation cannot improve this value.
    low, high = checked.get("bounds", [checked["value"]] * 2)
    assert 0 <= low <= 0.75 <= high <= 1
    assert checked["value"] == pytest.approx((low + high) / 2)
    (point,) = result.cir.annotations["annotations"]
    assert point["entries"][0]["value"] == checked["value"]
    assert point["source"]["version"] == result.tools[0]["version"]


@pytest.mark.storm
@pytest.mark.live
@pytest.mark.parametrize("fmt", ["prism", "jani"])
def test_live_storm_multi_factor_actions(fmt):
    require_engine("storm")
    graph = switched_trial()
    result = export("storm.check", graph, params={"format": fmt})
    assert result.outcome.succeeded, result.to_dict()
    assert not validate_annotations(graph, result.cir.annotations)
    policies = [a for a in result.cir.annotations["annotations"] if a["kind"] == "strategy"]
    # The other action is immaterial to each of the two independent goals.
    assert len(policies) == 2
    for policy, node in zip(policies, ["v:attempt", "v:flip"], strict=True):
        assert len(policy["entries"]) == 6
        (initial,) = [e for e in policy["entries"] if all(s["value"] == 0 for s in e["state"])]
        assert {s["node"] for s in initial["state"]} == {"v:stage", "v:toggle"}
        (choice,) = initial["actions"]
        assert {a["node"] for a in choice["action"]} == {"v:attempt", "v:flip"}
        assert {"node": node, "value": 1} in choice["action"]


@pytest.mark.storm
@pytest.mark.live
def test_live_storm_checks_both_belief_properties():
    require_engine("storm")
    require_engine("storm_pomdp")
    result = export("storm.check", switched_trial(), params={"model_type": "pomdp"})
    assert result.outcome.succeeded, result.to_dict()
    data = result.data["storm"]
    assert len(data["leases"]) == 2
    first, second = data["results"]
    low, high = first.get("bounds", [first["value"]] * 2)
    assert low <= 0.75 <= high
    assert second["value"] == pytest.approx(1)
    assert len(result.cir.annotations["annotations"]) == 2


@pytest.mark.storm
@pytest.mark.prism
@pytest.mark.live
@pytest.mark.parametrize("kind", ["dtmc", "mdp", "pomdp"])
def test_live_storm_agrees_with_prism_on_the_same_bytes(kind):
    require_engine("storm")
    require_engine("prism")
    if kind == "pomdp":
        require_engine("storm_pomdp")
    graph = trial(controlled=kind != "dtmc")
    storm = export("storm.check", graph, params={"model_type": kind})
    assert storm.outcome.succeeded, storm.to_dict()
    model = storm.artifact("model.prism")
    prism = validate_target("prism.export", model)
    assert prism.outcome is Outcome.OK, prism.to_dict()
    comparison = prism.data["comparison"]
    assert comparison["equal"] and comparison["exact"] and comparison["states"] == 3
    assert comparison["rows"] == (3 if kind == "dtmc" else 6)
    # PRISM's exact engine builds the transition matrix. Use its numerical
    # solver for bounded and reward properties, which that engine cannot check.
    run = tools.run(
        "prism",
        ["model.prism", "model.props", "-epsilon", "1e-10"],
        inputs={model.name: model.data, "model.props": storm.artifact("model.props").data},
    )
    assert run.lease.ok and not run.lease.truncated
    answers, errors = parse_results(run.stdout)
    assert not errors and len(answers) == (1 if kind == "pomdp" else 3)
    for reported, reference in zip(storm.data["storm"]["results"], answers, strict=True):
        assert not reference.error and reference.value is not None
        if kind == "pomdp":
            # Compare enclosures, since the midpoint is not a solved probability.
            low, high = reported.get("bounds", [reported["value"]] * 2)
            assert reference.bounds[0] <= 0.75 <= reference.bounds[1]
            assert low <= 0.75 <= high
        else:
            assert reported["value"] == pytest.approx(reference.value, abs=1e-8)


@pytest.mark.storm
@pytest.mark.live
def test_live_storm_rejects_a_broken_model():
    require_engine("storm")
    model = export("prism.export", trial()).artifacts[0]
    bad = Artifact(model.name, model.media_type, model.data + b"\nmodule unfinished\n")
    checked = validate_target("storm.check", bad)
    assert checked.outcome is Outcome.FAILED
    assert checked.data["leases"]["check"]["exit_code"] != 0
    assert "annotations" not in checked.data


@pytest.mark.parametrize("connector", ["jani.model", "prism.export"])
def test_storm_without_properties_cannot_claim_a_check(monkeypatch, connector):
    monkeypatch.setattr(tools, "run", lambda *a, **kw: pytest.fail("no check to run"))
    graph = build_discrete_model(
        DiscreteModelSpec(states=["a", "b"], b=[[[1], [0]], [[0], [1]]], d=[1, 0]),
        Origin("storm.check"),
    )
    model = export(connector, graph).artifacts[0]
    checked = api.get("storm.check").validate_target(model)
    assert checked.outcome is Outcome.UNSUPPORTED
    assert "annotations" not in checked.data


def test_storm_public_trial_replays_without_an_engine_or_reader(monkeypatch):
    """Bind synthetic closed-form answers to the exact DTMC and queries sent to Storm."""
    digests = {
        "model.prism": "ca05f7d5c2f13a88b578b4cd90fd1806f8d5bcbd5fcdb7d0c571d471f9c60156",
        "model.props": "f48beab1210c002ddb39d7edc6287bddd9700d088f4c9e7d1b11e18944324621",
    }

    def replay(tool, args, *, inputs):
        assert tool == "storm" and args == ["--prism", "model.prism", "--prop", "model.props"]
        assert {name: sha256(data).hexdigest() for name, data in inputs.items()} == digests
        output = b"Result: 3/4\nResult: 9/16\nResult: 3/8\n"
        lease = LeaseRecord([tool], None, 0, 0, None, None, False, stdout=output)
        return tools.ToolRun(tool, tuple(args), None, lease)

    monkeypatch.setattr(tools, "run", replay)
    graph = trial(controlled=False)
    model = export("prism.export", graph, params={"model_type": "dtmc"}).artifact("model.prism")
    result = api.get("storm.check").validate_target(model)
    assert result.outcome is Outcome.OK and not result.tools
    assert [item["value"] for item in result.data["results"]] == [0.75, 0.5625, 0.375]
    entries = result.data["annotations"]["annotations"]
    assert len(entries) == 3
    assert all(item["source"]["artifact_hash"] == model.hash for item in entries)
    assert not validate_annotations(graph, result.data["annotations"])


def test_missing_engine_and_disabled_belief_engine(monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_STORM", "none")
    monkeypatch.setenv("GNN_CONNECTOR_STORM_POMDP", "off")
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("disabled engine ran"))
    assert export("storm.check", trial()).outcome is Outcome.UNAVAILABLE
    model = export("prism.export", trial(), params={"model_type": "pomdp"}).artifacts[0]
    assert api.get("storm.check").validate_target(model).outcome is Outcome.UNAVAILABLE


def test_failure_of_second_belief_property_discards_partial_results(monkeypatch):
    attempted = []

    def run(tool, args, **kwargs):
        attempted.append(kwargs["inputs"]["model.props"])
        lease = LeaseRecord(
            [tool],
            None,
            0 if len(attempted) == 1 else 1,
            0,
            None,
            None,
            False,
            stdout=b"Result: 0.75",
        )
        return tools.ToolRun(tool, tuple(args), None, lease)

    monkeypatch.setattr(tools, "run", run)
    model = export("prism.export", switched_trial(), params={"model_type": "pomdp"}).artifacts[0]
    result = api.get("storm.check").validate_target(model)
    assert len(set(attempted)) == 2
    assert result.outcome is Outcome.FAILED
    assert "annotations" not in result.data and "results" not in result.data


@pytest.mark.parametrize(
    "output",
    [
        "Result: 0.75. Solution bounds: [0.2, 0.5]",
        "Result: [1/2, 3/4] (width=-1)",
        "Result: [1/2, 3/4] (approx. missing)",
        'Model checking property "1": Pmax ...\nResult: 1\nModel checking property "2": Pmax ...',
        'Model checking property "1": Pmax ...\nModel checking property "2": Pmax ...\nResult: 1',
    ],
)
def test_unfinished_or_inconsistent_output_is_rejected(output):
    with pytest.raises(StormOutputError):
        parse_output(output)


@pytest.mark.parametrize(
    "stdout,status,truncated",
    [
        ("Result: 0.75\nResult: 0.625\nResult: 0.5", 1, False),
        ("Result: 0.75\nResult: 0.625\nResult: 0.5", 0, True),
        ("Result: 0.75\nResult: 1.1\nResult: 0.5", 0, False),
        ("Result: 0.75\nResult: [0.5, 0.75] invalid\nResult: 0.5", 0, False),
        (
            'Model checking property "2": Pmax ...\nResult: 0.75\nResult: 0.625\nResult: 0.5',
            0,
            False,
        ),
    ],
)
def test_failed_or_ambiguous_checks_do_not_annotate(monkeypatch, stdout, status, truncated):
    lease = LeaseRecord(
        ["storm"], None, status, 0, None, None, False, stdout=stdout.encode(), truncated=truncated
    )
    monkeypatch.setattr(tools, "run", lambda *a, **kw: tools.ToolRun("storm", (), None, lease))
    model = export("prism.export", trial()).artifacts[0]
    result = api.get("storm.check").validate_target(model)
    assert result.outcome is Outcome.FAILED
    assert "annotations" not in result.data


@pytest.mark.parametrize(
    "reason", ["empty", "duplicate", "unlabelled", "memory", "inconsistent", "repeated-action"]
)
def test_unusable_scheduler_never_supplies_a_strategy(monkeypatch, reason):
    entry = {"s": {"stage": 0}, "c": [{"labels": ["attempt_retry"]}]}
    entries = [entry]
    if reason == "empty":
        entries.clear()
    elif reason == "duplicate":
        entries.append(entry)
    elif reason == "unlabelled":
        entry["c"] = [{"labels": []}]
    elif reason == "memory":
        entry["m"] = 1
    elif reason == "repeated-action":
        entry["c"] = [{"labels": ["attempt_retry"], "prob": 0.5}] * 2

    def run(tool, args, **kwargs):
        scheduler = "--exportscheduler" in args
        output = b"Result: 0.75\nResult: 0.625\nResult: 0.5"
        if scheduler:
            output = b"Result: 0.25" if reason == "inconsistent" else b"Result: 0.75"
        lease = LeaseRecord([tool], None, 0, 0, None, None, False, stdout=output)
        files = {"scheduler.json": json.dumps(entries).encode()} if scheduler else {}
        return tools.ToolRun(tool, tuple(args), None, lease, files)

    monkeypatch.setattr(tools, "run", run)
    model = export("prism.export", trial()).artifacts[0]
    result = api.get("storm.check").validate_target(model)
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert [a["kind"] for a in result.data["annotations"]["annotations"]] == ["value"] * 3
    assert [d.code for d in result.diagnostics] == ["GC-STORM-005"]
