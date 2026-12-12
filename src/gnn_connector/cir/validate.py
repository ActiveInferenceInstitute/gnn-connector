"""CIR validators: well-formedness, shapes, normalization, units (SPEC 5.4 step 5)."""

from __future__ import annotations

import itertools
from typing import Any

from gnn_connector.cir import units
from gnn_connector.cir.agents import validate_agents
from gnn_connector.cir.graph import CIR_VERSION, CIRGraph, Node, NodeKind, Role
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.fidelity import nested_shape

PROBABILITY_ATOL = 1e-6
UNSPECIFIED = "unspecified"
NORMALIZATIONS = ("column", "sum", "none")


def validate(graph: CIRGraph, *, probability_atol: float = PROBABILITY_ATOL) -> list[Diagnostic]:
    """Return diagnostics; an empty list means the graph is well formed."""
    out: list[Diagnostic] = []
    if graph.cir_version != CIR_VERSION:
        out.append(error("GC-CIR-130", f"cir_version {graph.cir_version!r} is not {CIR_VERSION!r}"))
    for edge in graph.edges:
        for end in (edge.source, edge.target):
            if end not in graph.nodes:
                out.append(
                    error(
                        "GC-CIR-101",
                        f"{edge.kind.value} edge references missing node {end!r}",
                        span=Span(path=f"{edge.source}->{edge.target}"),
                    )
                )
    for node in graph.nodes.values():
        if not node.origin.connector:
            out.append(error("GC-CIR-102", "node origin has no connector", span=Span(path=node.id)))
        if node.kind is NodeKind.VARIABLE:
            out.extend(_check_variable(node))
        elif node.kind is NodeKind.DISTRIBUTION:
            out.extend(_check_distribution(node, probability_atol))
        unit = node.get("units")
        if isinstance(unit, str) and not units.is_known(unit):
            out.append(
                error(
                    "GC-CIR-120",
                    f"unit {unit!r} is not in the pinned registry",
                    span=Span(path=node.id),
                    repair_hint="use a UCUM-compatible code (gnn_connector.core.units)",
                )
            )
    out.extend(validate_agents(graph))
    return out


def _check_variable(node: Node) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    role = node.get("role")
    if role not in {r.value for r in Role}:
        out.append(error("GC-CIR-103", f"invalid variable role {role!r}", span=Span(path=node.id)))
    domain = node.get("domain")
    if not isinstance(domain, dict) or domain.get("type") not in ("categorical", "continuous"):
        out.append(
            error(
                "GC-CIR-104",
                "variable domain must be categorical or continuous",
                span=Span(path=node.id),
            )
        )
        return out
    size_key = "size" if domain["type"] == "categorical" else "dim"
    size = domain.get(size_key)
    if size is not None and (not isinstance(size, int) or size < 1):
        out.append(
            error(
                "GC-CIR-104",
                f"domain {size_key} must be a positive integer",
                span=Span(path=node.id),
            )
        )
    labels = domain.get("labels")
    if labels is not None and isinstance(size, int) and len(labels) != size:
        out.append(
            error(
                "GC-CIR-105",
                f"{len(labels)} labels for categorical size {size}",
                span=Span(path=node.id),
            )
        )
    return out


def _check_distribution(node: Node, atol: float) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    values = node.get("values")
    shape = node.get("shape")
    normalization = node.get("normalization", "none")
    if normalization not in NORMALIZATIONS:
        out.append(
            error("GC-CIR-112", f"unknown normalization {normalization!r}", span=Span(path=node.id))
        )
        return out
    if values is None or values == UNSPECIFIED:
        return out
    try:
        actual = nested_shape(values)
    except ValueError:
        out.append(error("GC-CIR-110", "tensor values are ragged", span=Span(path=node.id)))
        return out
    if shape is not None and list(shape) != actual:
        out.append(
            error(
                "GC-CIR-110",
                f"declared shape {shape} but values have shape {actual}",
                span=Span(path=node.id),
            )
        )
        return out
    if normalization == "none":
        return out
    flat_ok, detail = _normalized(values, actual, normalization, atol)
    if not flat_ok:
        out.append(
            error(
                "GC-CIR-111",
                f"{normalization}-normalization violated: {detail}",
                span=Span(path=node.id),
                repair_hint="renormalize or declare normalization: none",
            )
        )
    if _has_negative(values):
        out.append(
            error("GC-CIR-113", "probability tensor has negative entries", span=Span(path=node.id))
        )
    return out


def _has_negative(values: Any) -> bool:
    if isinstance(values, list):
        return any(_has_negative(v) for v in values)
    return isinstance(values, (int, float)) and values < 0


def _at(values: Any, index: tuple[int, ...]) -> float:
    current = values
    for i in index:
        current = current[i]
    return float(current)


def _normalized(values: Any, shape: list[int], mode: str, atol: float) -> tuple[bool, str]:
    if mode == "sum":
        total = sum(_at(values, idx) for idx in itertools.product(*(range(n) for n in shape)))
        return (abs(total - 1.0) <= atol, f"total mass {total!r}")
    # column: sum over axis 0 for every combination of the remaining axes
    if len(shape) < 1:
        return (True, "")
    if len(shape) == 1:
        total = sum(_at(values, (i,)) for i in range(shape[0]))
        return (abs(total - 1.0) <= atol, f"total mass {total!r}")
    for rest in itertools.product(*(range(n) for n in shape[1:])):
        total = sum(_at(values, (i, *rest)) for i in range(shape[0]))
        if abs(total - 1.0) > atol:
            return (False, f"column {list(rest)} sums to {total!r}")
    return (True, "")


def admissible_for_execution(graph: CIRGraph) -> list[Diagnostic]:
    """Completion check (SPEC 9.1): unspecified tensors make a model inadmissible."""
    out: list[Diagnostic] = []
    for node in graph.distributions():
        if node.get("values") in (None, UNSPECIFIED):
            out.append(
                warning(
                    "GC-CIR-140",
                    f"distribution {node.get('name', node.id)} is unspecified; "
                    "the model is not admissible for execution until completed",
                    span=Span(path=node.id),
                    repair_hint="supply values in the emitted GNN InitialParameterization",
                )
            )
    for item in graph.metadata.get("completion_required", []):
        out.append(warning("GC-CIR-141", f"completion required: {item}"))
    return out
