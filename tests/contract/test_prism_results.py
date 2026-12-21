# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""PRISM initial-state intervals and property-local failures on synthetic output."""

import pytest

from gnn_connector import export
from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import Origin
from gnn_connector.connectors.prism.output import parse_results
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord


def parse(block):
    (result,), errors = parse_results('Model checking: Pmax=? [ F "done" ]\n' + block)
    assert not errors
    return result


@pytest.mark.parametrize(
    "block",
    [
        "Result bounds: [0.8,0.7]\nResult: 0.75",
        "Result bounds: [0.7,0.8]\nResult: 0.85",
        "Result: 0.65\nResult bounds: [0.7,0.8]",
        "Result bounds: [0.7,0.8]\nResult: 0.8000000000000002",
        "Result bounds: [0.7,0.8]\nResult bounds: [0.7,0.8]\nResult: 0.75",
        "Result bounds: [0.7,0.8] trailing\nResult: 0.75",
        "Result bounds: [0.7,NaN]\nResult: 0.75",
        "Result bounds: [0.7,1e999]\nResult: 0.75",
        "Result bounds: [0.7,0.8]\nResult: Infinity",
        "Result bounds: [0.7,0.8]",
    ],
)
def test_invalid_interval_refuses_only_this_measurement(block):
    result = parse("0:(0)=0.75\n" + block)
    assert result.error and "bounds" in result.error
    assert result.value is None and result.bounds is None and not result.states


@pytest.mark.parametrize(
    "bounds, value",
    [
        ("[0.7,0.8]", "0.7"),
        ("[0.7,0.8]", "0.8"),
        ("[0.75,0.75]", "3/4 (exact) (0.75)"),
        ("[0.6666666666666666,0.6666666666666666]", "2/3 (exact) (~0.6666666666666666)"),
        ("[-1.0,2.0]", "1.5 (exact floating point)"),
    ],
)
def test_result_allows_endpoints_and_rounded_display(bounds, value):
    result = parse(f"Result bounds: {bounds}\nResult: {value}")
    assert result.error is None
    assert result.bounds[0] <= result.value <= result.bounds[1]


def test_accuracy_suffix_does_not_invent_an_interval():
    result = parse("Result: 0.75 (+/- 1.0E-6 estimated; rel err 1.3E-6)")
    assert result.value == 0.75 and result.error is None and result.bounds is None
    assert result.estimated
    bounded = parse("Result bounds: [0.7,0.8]\nResult: 0.75 (+/- 0.05; rel err 0.0667)")
    assert not bounded.estimated and bounded.bounds == (0.7, 0.8)


@pytest.mark.parametrize("bounds", ["[0.7,0.8]", "[0.8,0.7]", "[0.76,0.8]"])
def test_adjacent_annotations_and_state_values(monkeypatch, bounds):
    # Geometric waiting time. The two-step initial probability is 3/4, while
    # the value from the absorbing state is 1, outside the initial interval.
    spec = DiscreteModelSpec(
        states=["wait", "done"],
        factor="phase",
        controllable=False,
        b=[[[0.5], [0]], [[0.5], [1]]],
        d=[1, 0],
        observations=["waiting", "finished"],
        a=[[1, 0], [0, 1]],
        c=[0, 1],
    )
    graph = build_discrete_model(spec, Origin("prism.export"))
    graph.metadata["model_parameters"]["num_timesteps"] = 2

    def run(tool, args, *, inputs, **kwargs):
        assert tool == "prism"
        files, output = {}, ""
        if "-exportmodel" in args:
            files = {
                "model.sta": b"(phase)\n0:(0)\n1:(1)\n",
                "model.tra": b"2 3\n0 0 1/2 step\n0 1 1/2 step\n1 1 1 step\n",
            }
        else:
            first, middle, last = inputs["check.props"].decode().splitlines()
            output = (
                f"Model checking: {first}\nResult: 1.0 (exact floating point)\n"
                f"Model checking: {middle}\n0:(0)=0.75\n1:(1)=1.0\n"
                f"Result bounds: {bounds}\nResult: 0.75 (+/- 0.05 estimated; rel err 0.0667)\n"
                f"Model checking: {last}\nResult: 0.5 (exact floating point)\n"
            )
        lease = LeaseRecord([tool], None, 0, 0, None, None, False, stdout=output.encode())
        return tools.ToolRun(tool, tuple(args), None, lease, files)

    monkeypatch.setattr(tools, "run", run)
    checked = export("prism.export", graph, params={"model_type": "dtmc", "check": True})
    assert checked.outcome is Outcome.OK_WITH_WARNINGS
    data = checked.data["validation"]
    first, middle, last = data["results"]
    assert first["value"] == 1 and last["value"] == 0.5
    items = {a["id"]: a for a in checked.cir.annotations["annotations"]}
    assert items["prism.p0"]["property"] == first["property"]
    assert items["prism.p2"]["property"] == last["property"]
    warnings = [d for d in checked.diagnostics if d.code == "GC-PRISM-006"]
    if bounds == "[0.7,0.8]":
        assert not warnings and middle["estimated"]
        assert "estimated" in items["prism.p1"]["note"]
        assert [e["value"] for e in items["prism.p1"]["entries"]] == [0.75, 1]
    else:
        assert len(warnings) == 1 and middle["error"] and middle["value"] is None
        assert "prism.p1" not in items
