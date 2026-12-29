# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Single-factor filtering, trust precision math and calibration validation."""

from __future__ import annotations

import json
import math

import pytest

from gnn_connector import ingest
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role
from gnn_connector.core.config import DEFAULTS
from gnn_connector.runtime.sessions import resume_session
from gnn_connector.trust.filter import (
    CategoricalFilter,
    FilterError,
    FilterState,
    SingleFactorModel,
)
from gnn_connector.trust.precision import (
    HeldOutRecord,
    PrecisionError,
    calibrate_z,
    categorical_surprise,
    gaussian_surprise,
    inflate_covariance,
    precision_adjustment,
    predictive,
    temper_likelihood,
)
from gnn_connector.trust.tiers import Tier, TrustProfile, load_profile


def _model_graph(
    *,
    a=None,
    b=None,
    d=None,
    observation_size: int = 2,
    state_labels=None,
    observation_labels=None,
) -> CIRGraph:
    n = 2
    a = [[0.9, 0.2], [0.1, 0.8]] if a is None else a
    b = [[[0.9], [0.1]], [[0.1], [0.9]]] if b is None else b
    d = [0.6, 0.4] if d is None else d
    graph = CIRGraph(metadata={"model_name": "test", "model_kinds": ["flat"]})
    graph.add_node(
        Node(
            "v:s",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "s",
                "role": Role.HIDDEN_STATE.value,
                "domain": {
                    "type": "categorical",
                    "size": n,
                    "labels": ["s0", "s1"] if state_labels is None else state_labels,
                },
            },
        )
    )
    graph.add_node(
        Node(
            "v:o",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "o",
                "role": Role.OBSERVATION.value,
                "domain": {
                    "type": "categorical",
                    "size": observation_size,
                    "labels": ["off", "on"] if observation_labels is None else observation_labels,
                },
            },
        )
    )
    graph.add_node(
        Node(
            "d:A",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {"name": "A", "family": "A", "values": a, "normalization": "column"},
        )
    )
    graph.add_node(
        Node(
            "d:B",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {"name": "B", "family": "B", "values": b},
        )
    )
    graph.add_node(
        Node(
            "d:D",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {"name": "D", "family": "D", "values": d, "normalization": "sum"},
        )
    )
    return graph


def test_schema_rejection_preserves_filter_and_resumable_cursor(tmp_path):
    graph = _model_graph(
        a=[[0.9, 0.1], [0.1, 0.9]],
        b=[[[1.0], [0.0]], [[0.0], [1.0]]],
        d=[0.5, 0.5],
    )
    source, session = tmp_path / "input.jsonl", tmp_path / "session.json"
    params = {"model_cir": graph, "session": session}
    first = {
        "time": "2026-01-01T00:00:00Z",
        "factor": "o",
        "index": 0,
        "native_trust": "T2",
        "signed": True,
    }
    second = {**first, "time": "bad-time", "index": 1}
    source.write_text(json.dumps(first) + "\n" + json.dumps(second))
    rejected = ingest("observation.jsonl", source, params=params, config=DEFAULTS)
    assert [d.code for d in rejected.diagnostics] == ["GC-OBS-002"]
    assert rejected.data["records"] == rejected.data["filter"]["t"] == 1
    assert rejected.data["filter"]["log_evidence"] == pytest.approx(math.log(0.5))
    assert json.loads(rejected.artifacts[0].data)["value"]["index"] == 0
    saved = resume_session(session)
    assert saved.step == saved.stream_cursor["input"] == 1
    assert saved.beliefs["filter"]["belief"] == pytest.approx([0.9, 0.1])
    assert saved.beliefs["filter"]["log_evidence"] == pytest.approx(math.log(0.5))

    second["time"] = "2026-01-01T00:00:01Z"
    source.write_text(json.dumps(first) + "\n" + json.dumps(second))
    resumed = ingest("observation.jsonl", source, params=params, config=DEFAULTS)
    assert resumed.outcome.succeeded and resumed.data["records"] == 1
    assert json.loads(resumed.artifacts[0].data)["value"]["index"] == 1
    assert resumed.data["filter"]["log_evidence"] == pytest.approx(math.log(0.09))
    saved = resume_session(session)
    assert saved.step == saved.stream_cursor["input"] == 2
    assert saved.beliefs["filter"]["belief"] == pytest.approx([0.5, 0.5])


def _model() -> SingleFactorModel:
    return SingleFactorModel.from_cir(_model_graph())


def _two_action_model() -> SingleFactorModel:
    b = [
        [[0.9, 0.5], [0.1, 0.5]],
        [[0.1, 0.5], [0.9, 0.5]],
    ]
    return SingleFactorModel.from_cir(_model_graph(b=b))


# --------------------------------------------------------------- from_cir
def test_from_cir_builds_the_model_and_wraps_2d_transitions():
    model = _model()
    assert model.n_states == 2 and model.n_actions == 1
    assert model.a == [[0.9, 0.2], [0.1, 0.8]]
    assert model.b == [[[0.9], [0.1]], [[0.1], [0.9]]]
    assert model.d == [0.6, 0.4]
    assert model.observation_labels == ["off", "on"]
    assert model.state_labels == ["s0", "s1"]
    wrapped = SingleFactorModel.from_cir(_model_graph(b=[[0.9, 0.1], [0.1, 0.9]]))
    assert wrapped.b == [[[0.9], [0.1]], [[0.1], [0.9]]]
    assert wrapped.model_hash == model.model_hash


@pytest.mark.parametrize("d", [[0.5, 0.3, 0.2], [1.0]])
def test_from_cir_rejects_prior_length_not_matching_states(d):
    with pytest.raises(FilterError, match="prior D"):
        SingleFactorModel.from_cir(_model_graph(d=d))


def test_from_cir_requires_a_matching_observation_modality():
    with pytest.raises(FilterError, match="observation variable with size 2"):
        SingleFactorModel.from_cir(_model_graph(observation_size=3))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"b": [[[], []], [[], []]]}, "transition B"),
        ({"b": [[[0.9], [0.1]], [[0.1]]]}, "ragged"),
        ({"b": [["x", 0.1], [0.1, 0.9]]}, "transition B"),
        ({"a": [[0.9, 0.2], [0.1]]}, "ragged"),
        ({"a": [["x", 0.2], [0.1, 0.8]]}, "likelihood A"),
        ({"d": [0.6, "x"]}, "prior D"),
    ],
)
def test_from_cir_reports_malformed_tensors_as_filter_errors(kwargs, message):
    with pytest.raises(FilterError, match=message):
        SingleFactorModel.from_cir(_model_graph(**kwargs))


# --------------------------------------------------------------- filtering
def test_filter_prediction_mixes_actions_and_tracks_evidence():
    model = _two_action_model()
    filt = CategoricalFilter(model, 1.0, FilterState(0, [0.6, 0.4]))
    assert filt.predicted() == pytest.approx([0.54, 0.46])
    assert filt.predicted(action=0) == pytest.approx([0.58, 0.42])
    assert filt.predicted(action=1) == pytest.approx([0.5, 0.5])

    step = filt.step(0, action=1)
    assert step.predictive == pytest.approx(0.55)
    assert step.surprise_nats == pytest.approx(-math.log(0.55))
    assert step.posterior == pytest.approx([9 / 11, 2 / 11])
    assert step.map_state == "s0"
    assert not step.review_flag
    assert not step.impossible
    assert filt.state.t == 1
    assert filt.state.log_evidence == pytest.approx(math.log(0.55))


def test_filter_tempering_matches_the_precision_helper():
    model = _model()
    tempered = temper_likelihood(model.a, 0.5)
    expected_p = sum(tempered[0][s] * model.d[s] for s in range(model.n_states))
    step = CategoricalFilter(model, 1.0).step(0, z=0.5)
    assert step.predictive == pytest.approx(expected_p)


def test_filter_impossible_observation_is_counted_without_fabricated_evidence():
    model = SingleFactorModel.from_cir(
        _model_graph(
            a=[[0.0, 0.0], [1.0, 1.0]],
            b=[[[1.0], [0.0]], [[0.0], [1.0]]],
            d=[0.5, 0.5],
        )
    )
    filt = CategoricalFilter(model, 1.0)
    step = filt.step(0)
    assert step.predictive == 0.0
    assert step.surprise_nats == math.inf
    assert step.review_flag
    assert step.impossible
    assert step.posterior == [0.5, 0.5]
    assert filt.state.log_evidence == 0.0
    assert filt.state.impossible == 1

    later = filt.step(1)
    assert later.predictive == pytest.approx(1.0)
    assert later.surprise_nats == 0.0
    assert not later.impossible
    assert filt.state.log_evidence == 0.0
    assert filt.state.impossible == 1
    assert FilterState.from_dict(filt.state.to_dict()) == filt.state


@pytest.mark.parametrize("observation", [0.5, True, "0"])
def test_filter_rejects_non_integer_observation_indices(observation):
    with pytest.raises(FilterError, match="not an integer"):
        CategoricalFilter(_model(), 1.0).step(observation)


@pytest.mark.parametrize("action", [0.5, True])
def test_filter_rejects_non_integer_action_indices(action):
    with pytest.raises(FilterError, match="not an integer"):
        CategoricalFilter(_two_action_model(), 1.0).step(0, action=action)


@pytest.mark.parametrize("z", [0, 1.5, -0.5, "1", True])
def test_filter_rejects_tempering_weights_outside_the_unit_interval(z):
    with pytest.raises(FilterError, match="tempering weight"):
        CategoricalFilter(_model(), 1.0).step(0, z=z)


# --------------------------------------------------------------- precision
def test_temper_likelihood_normalizes_columns_and_rejects_bad_input():
    tempered = temper_likelihood([[0.9, 0.2], [0.1, 0.8]], 0.5)
    for column in range(2):
        assert sum(tempered[row][column] for row in range(2)) == pytest.approx(1.0)
    assert tempered[0][0] == pytest.approx(math.sqrt(0.9) / (math.sqrt(0.9) + math.sqrt(0.1)))
    with pytest.raises(PrecisionError, match="in \\(0, 1\\]"):
        temper_likelihood([[0.5, 0.5]], 1.5)
    with pytest.raises(PrecisionError, match="in \\(0, 1\\]"):
        temper_likelihood([[0.5, 0.5]], 0.0)
    with pytest.raises(PrecisionError, match="non-negative"):
        temper_likelihood([[-0.1, 0.5]], 0.5)


def test_inflate_covariance_adjustment_predictive_and_surprise():
    assert inflate_covariance([[1.0, 0.0], [0.0, 2.0]], 2.0) == [[2.0, 0.0], [0.0, 4.0]]
    with pytest.raises(PrecisionError, match="multiplier"):
        inflate_covariance([[1.0]], 0.5)

    profile = load_profile("default")
    assert precision_adjustment(Tier.T0, profile, "continuous") == {
        "kind": "covariance_inflation",
        "k": 8.0,
        "tier": "T0",
    }
    assert precision_adjustment(Tier.T0, profile, "flat") == {
        "kind": "likelihood_tempering",
        "z": 0.35,
        "tier": "T0",
    }

    assert predictive([[0.9, 0.2], [0.1, 0.8]], [0.6, 0.4]) == pytest.approx([0.62, 0.38])
    with pytest.raises(PrecisionError, match="incompatible"):
        predictive([[0.9, 0.2]], [0.5])

    impossible = categorical_surprise([0.5, 0.0], 1, 1.0)
    assert impossible.nats == math.inf and impossible.review_flag
    assert impossible.to_dict()["surprise_nats"] == 1e308

    standard = gaussian_surprise([0.0], [0.0], [[1.0]], 1.0)
    assert standard.nats == pytest.approx(0.5 * math.log(2.0 * math.pi))
    shifted = gaussian_surprise([1.0], [0.0], [[1.0]], 1.0)
    assert shifted.nats == pytest.approx(standard.nats + 0.5)
    with pytest.raises(PrecisionError, match="positive definite"):
        gaussian_surprise([0.0], [0.0], [[0.0]], 1.0)


@pytest.mark.parametrize("grid", [[], [0.0], [1.5], [-0.1], ["0.5"], [True], [math.nan]])
def test_calibrate_z_validates_the_caller_grid(grid):
    with pytest.raises(PrecisionError):
        calibrate_z([], load_profile("default"), grid=grid)


def test_calibrate_z_fits_records_and_keeps_tiers_monotone():
    profile: TrustProfile = load_profile("default")
    record = HeldOutRecord(
        Tier.T0,
        [[0.9, 0.2], [0.1, 0.8]],
        (0.5, 0.5),
        0,
    )
    calibrated = calibrate_z([record], profile, grid=[0.5, 1.0])
    assert calibrated.name == "default-calibrated"
    assert calibrated.provenance["derived_from"] == profile.hash
    assert calibrated.provenance["grid"] == [0.5, 1.0]
    assert calibrated.provenance["evidence"]["T0"]["n"] == 1
    fitted = [calibrated.z[tier] for tier in Tier]
    assert fitted == sorted(fitted)
