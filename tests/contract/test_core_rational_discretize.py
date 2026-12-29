# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Exact rational tensors and declared discretization strategies."""

from __future__ import annotations

from fractions import Fraction

import pytest

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin
from gnn_connector.core.discretize import (
    Binned,
    DiscretizationError,
    FixedBins,
    OrdinalScale,
    QuantileBins,
    SoftBins,
    SpatialBins,
    bin_index,
    from_declaration,
    quantile,
)
from gnn_connector.core.loss import LossSeverity
from gnn_connector.core.rational import (
    Policy,
    RationalError,
    RationalTensor,
    decimal_string,
    literals_from_gnn,
    parse_decimal,
    rational_string,
    rational_tensor,
    rationalize_graph,
    renormalize,
)


# ------------------------------------------------------------------- rational
def test_decimal_helpers_literals_and_scalars():
    assert parse_decimal("0.33333") == Fraction(33333, 100000)
    assert parse_decimal("0.001") == Fraction(1, 1000)
    with pytest.raises(RationalError):
        parse_decimal("abc")
    assert rational_string(Fraction(3, 1)) == "3"
    assert rational_string(Fraction(1, 2)) == "1/2"
    assert decimal_string(Fraction(1, 3), 4) == "0.3333"
    assert decimal_string(Fraction(2, 3), 4) == "0.6667"
    assert decimal_string(Fraction(-1, 3), 2) == "-0.33"
    with pytest.raises(ValueError):
        decimal_string(Fraction(1, 3), -1)

    text = """## InitialParameterization
# leading comment
A={
  (0.5, 0.25), # inline comment
  (0.5, 0.75)
}
D={(1.0)}
## Time
Dynamic
"""
    assert literals_from_gnn(text) == {"A": ["0.5", "0.25", "0.5", "0.75"], "D": ["1.0"]}


def test_rational_tensor_uses_matching_literals_and_falls_back_safely():
    values = [[0.5, 0.25], [0.5, 0.75]]
    literal = rational_tensor(
        values, name="A", normalization="column", literals=["0.5", "0.25", "0.5", "0.75"]
    )
    assert literal.source == "literal"
    assert literal.strings() == [["1/2", "1/4"], ["1/2", "3/4"]]
    assert literal.floats() == values

    fallback = rational_tensor([[0.2, 0.3]], name="X", literals=["0.2", "0.4"])
    assert fallback.source == "float"
    assert fallback.strings() == [["1/5", "3/10"]]
    integer = rational_tensor([1, 2], name="D")
    assert integer.source == "integer" and integer.strings() == ["1", "2"]
    with pytest.raises(RationalError):
        rational_tensor([[1, 2], [3]], name="ragged")


def test_renormalize_policies_residuals_and_refusals():
    tensor = RationalTensor(
        "A",
        (2, 1),
        [[Fraction(1, 2)], [Fraction(1, 4)]],
        normalization="column",
    )
    with pytest.raises(RationalError, match="policy exact refuses"):
        renormalize(tensor, Policy.EXACT)

    last = renormalize(tensor, Policy.LAST_ENTRY)
    assert [float(x) for x in last.tensor.flat()] == pytest.approx([0.5, 0.5])
    assert last.residual_strings() == {"0": "1/4"}
    assert last.columns == 1
    item = last.loss()
    assert item is not None
    assert item.code == "LOSS-RATIONAL-RENORMALIZED"
    assert item.severity is LossSeverity.WARN
    assert item.scope == "A"

    proportional = renormalize(tensor, Policy.PROPORTIONAL)
    assert [float(x) for x in proportional.tensor.flat()] == pytest.approx([2 / 3, 1 / 3])

    total = RationalTensor("D", (2,), [Fraction(1, 2), Fraction(1, 4)], normalization="sum")
    renorm_total = renormalize(total, Policy.LAST_ENTRY)
    assert [float(x) for x in renorm_total.tensor.flat()] == pytest.approx([0.5, 0.5])

    with pytest.raises(RationalError, match="all zero"):
        renormalize(
            RationalTensor("Z", (2, 1), [[Fraction(0)], [Fraction(0)]], normalization="column")
        )
    with pytest.raises(RationalError, match="negative"):
        renormalize(
            RationalTensor(
                "N",
                (2, 1),
                [[Fraction(-1, 2)], [Fraction(3, 2)]],
                normalization="column",
            )
        )
    with pytest.raises(RationalError, match="empty its last entry"):
        renormalize(
            RationalTensor("F", (2, 1), [[Fraction(2)], [Fraction(1)]], normalization="column"),
            Policy.LAST_ENTRY,
        )


def test_rationalize_graph_uses_source_literals_and_reports_refusals():
    graph = CIRGraph()
    graph.add_node(
        Node(
            "d:D",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {"name": "D", "family": "D", "values": [0.5, 0.5], "normalization": "sum"},
        )
    )
    graph.metadata["sections"] = {"InitialParameterization": "D={(0.5, 0.5)}"}
    exact = rationalize_graph(graph, policy=Policy.EXACT)
    assert exact.ok
    assert exact.tensors["D"].source == "literal"
    assert exact.tensors["D"].strings() == ["1/2", "1/2"]
    assert exact.loss == []

    refused_graph = CIRGraph()
    refused_graph.add_node(
        Node(
            "d:A",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {"name": "A", "family": "A", "values": [[0.5], [0.25]], "normalization": "column"},
        )
    )
    refused = rationalize_graph(refused_graph, policy=Policy.EXACT)
    assert not refused.ok
    assert "A" in refused.refused
    assert [(item.code, item.severity) for item in refused.loss] == [
        ("LOSS-RATIONAL-REFUSED", LossSeverity.ERROR)
    ]


# ------------------------------------------------------------------ discretize
def test_bin_index_fixed_bins_and_validation():
    edges = (0.0, 1.0, 2.0)
    assert bin_index(-0.1, edges) == (0, True)
    assert bin_index(0.0, edges) == (0, False)
    assert bin_index(1.0, edges) == (1, False)
    assert bin_index(2.0, edges) == (1, False)
    assert bin_index(2.1, edges) == (1, True)

    bins = FixedBins.of([0, 1, 2])
    assert bins.size == 2
    assert bins.apply(1.5) == Binned(1)
    record = bins.record()
    assert record["strategy"] == "fixed" and record["hash"].startswith("sha256:")
    with pytest.raises(DiscretizationError):
        FixedBins.of([0, 0, 1])
    with pytest.raises(DiscretizationError):
        bins.apply(float("nan"))
    with pytest.raises(DiscretizationError):
        FixedBins.of([0])


def test_discretization_rejects_integers_outside_the_float_range():
    huge = 10**309
    with pytest.raises(DiscretizationError, match="edges"):
        FixedBins.of([0, huge])
    with pytest.raises(DiscretizationError):
        FixedBins.of([0, 1]).apply(-huge)
    with pytest.raises(DiscretizationError):
        SoftBins.of({"edges": [0, 1], "sigma": huge})


def test_quantile_bins_and_type7_quantile():
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.25) == 1.75
    fitted = QuantileBins.fit(4, [0, 1, 2, 3, 4, 5, 6, 7], {"source": "test"})
    assert fitted.size == 4
    assert fitted.edges[0] == 0 and fitted.edges[-1] == 7
    assert fitted.apply(7.0).index == 3
    with pytest.raises(DiscretizationError):
        QuantileBins.fit(0, [1, 2, 3], {})
    with pytest.raises(DiscretizationError):
        QuantileBins.fit(2, [1], {})


def test_ordinal_scale_maps_labels_and_thresholds():
    thresholds = OrdinalScale.of({"levels": ["low", "high"], "thresholds": [0.5]})
    assert thresholds.apply(0.2) == Binned(0)
    assert thresholds.apply(0.5) == Binned(1)
    assert thresholds.apply(1.0) == Binned(1)
    assert thresholds.apply("low") == Binned(0)
    with pytest.raises(DiscretizationError):
        thresholds.apply("unknown")

    labeled = OrdinalScale.of({"levels": ["low", "mid", "high"], "map": {"L": "low", "H": "high"}})
    assert labeled.apply("L") == Binned(0)
    assert labeled.apply("H") == Binned(2)
    with pytest.raises(DiscretizationError):
        labeled.apply(0.5)
    with pytest.raises(DiscretizationError):
        OrdinalScale.of({"levels": ["a", "a"]})
    with pytest.raises(DiscretizationError):
        OrdinalScale.of({"levels": ["a", "b"], "map": {"x": "missing"}})
    with pytest.raises(DiscretizationError):
        OrdinalScale.of({"levels": ["a", "b"], "thresholds": [0.5, 0.7]})
    with pytest.raises(DiscretizationError):
        OrdinalScale.of({"levels": ["a", "b"]})


def test_soft_and_spatial_bins_and_from_declaration():
    soft = SoftBins.of({"edges": [0, 1, 2], "sigma": 0.5})
    binned = soft.apply(1.0)
    assert binned.probabilities is not None
    assert sum(binned.probabilities) == pytest.approx(1.0)
    assert binned.clipped is False
    assert soft.apply(-1.0).clipped is True
    with pytest.raises(DiscretizationError):
        SoftBins.of({"edges": [0, 1], "sigma": 0})
    uncertain = SoftBins.of({"edges": [0, 1], "sigma": 0.5, "use_reading_uncertainty": True})
    with pytest.raises(DiscretizationError, match="uncertainty"):
        uncertain.apply(0.5, uncertainty=0)

    grid = from_declaration(
        {"strategy": "spatial", "index": {"kind": "grid_world", "width": 2, "height": 2}}
    )
    assert isinstance(grid, SpatialBins) and grid.size == 4
    assert grid.apply([0.5, 0.5]) == Binned(0)
    assert grid.apply({"x": 1.5, "y": 1.5}) == Binned(3)
    with pytest.raises(DiscretizationError):
        grid.apply([2.5, 0.0])

    assert isinstance(from_declaration([0, 1, 2]), FixedBins)
    assert isinstance(from_declaration({"strategy": "fixed", "edges": [0, 1]}), FixedBins)
    fitted = from_declaration({"strategy": "quantile", "bins": 2, "window": {"values": [0, 1, 2]}})
    assert isinstance(fitted, QuantileBins) and fitted.size == 2
    assert isinstance(
        from_declaration({"strategy": "ordinal", "levels": ["a", "b"], "thresholds": [0.5]}),
        OrdinalScale,
    )
    assert isinstance(from_declaration({"strategy": "soft", "edges": [0, 1], "sigma": 1}), SoftBins)
    with pytest.raises(DiscretizationError):
        from_declaration({"strategy": "quantile", "bins": 2, "window": {}})
    with pytest.raises(DiscretizationError):
        from_declaration({"strategy": "unknown"})
    with pytest.raises(DiscretizationError):
        from_declaration(123)
