"""Decision tables as deterministic conditional probability tables (CPTs).

A table over discrete inputs ``x_1..x_k`` with one output ``y`` is a function
from input combinations to output values; as CIR it is a ``Distribution``
``CPT_<y>`` with ``shape [|y|, |x_1|, ..., |x_k|]``, column-normalized and
one-hot in every column, and ``cpt_axes`` naming the variable of each axis
(output first). Combinations are enumerated row-major (the first input varies
slowest). A combination no rule matches yields the table's default output
entry or FEEL ``null`` (an extra output label).

Hit policies (DMN 1.3 section 8.2.11): ``UNIQUE`` (overlapping matches are an
invalid table), ``FIRST`` (rule order) and ``PRIORITY`` (the matching output
listed first in the output clause's ``outputValues``).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind
from gnn_connector.connectors.dmn.feel import NULL, Literal, UnaryTest

SUPPORTED_HIT_POLICIES = ("UNIQUE", "FIRST", "PRIORITY")
MAX_COMBINATIONS = 4096


@dataclass(frozen=True)
class MappedRule:
    id: str
    tests: tuple[UnaryTest, ...]
    output: Literal


@dataclass(frozen=True)
class Overlap:
    combination: tuple[Literal, ...]
    rules: tuple[str, ...]


def combinations[T](domains: Sequence[Sequence[T]]) -> list[tuple[T, ...]]:
    return list(itertools.product(*domains))


def evaluate(
    hit_policy: str,
    domains: Sequence[Sequence[Literal]],
    rules: Sequence[MappedRule],
    *,
    priority: Sequence[Literal] = (),
    default: Literal | None = None,
) -> tuple[list[Literal], list[Overlap]]:
    """The output for every input combination, and UNIQUE violations."""
    outputs: list[Literal] = []
    overlaps: list[Overlap] = []
    rank = {value: i for i, value in enumerate(priority)}
    for combo in combinations(domains):
        hits = [r for r in rules if all(t.matches(v) for t, v in zip(r.tests, combo, strict=True))]
        if not hits:
            outputs.append(default if default is not None else NULL)
            continue
        if hit_policy == "UNIQUE":
            if len(hits) > 1:
                overlaps.append(Overlap(combo, tuple(h.id for h in hits)))
            outputs.append(hits[0].output)
        elif hit_policy == "PRIORITY":
            outputs.append(min(hits, key=lambda h: rank.get(h.output, len(rank))).output)
        else:  # FIRST
            outputs.append(hits[0].output)
    return outputs, overlaps


def one_hot(n_out: int, sizes: Sequence[int], chosen: Sequence[int]) -> list[Any]:
    """Nested ``[n_out][sizes...]`` tensor with a 1 at ``chosen[combination]``."""
    columns = list(chosen)

    def block(depth: int, offset: int, out_index: int) -> Any:
        if depth == len(sizes):
            return 1.0 if columns[offset] == out_index else 0.0
        stride = 1
        for size in sizes[depth + 1 :]:
            stride *= size
        return [block(depth + 1, offset + k * stride, out_index) for k in range(sizes[depth])]

    if not sizes:
        return [1.0 if columns[0] == o else 0.0 for o in range(n_out)]
    return [block(0, 0, o) for o in range(n_out)]


def _at(values: Any, index: Sequence[int]) -> float:
    current = values
    for i in index:
        current = current[i]
    return float(current)


def decision_function(values: Any, n_out: int, sizes: Sequence[int]) -> list[int] | None:
    """Output index per combination (row-major); None when a column is not one-hot."""
    out = []
    for combo in itertools.product(*(range(n) for n in sizes)):
        column = [_at(values, (o, *combo)) for o in range(n_out)]
        ones = [o for o, p in enumerate(column) if p == 1.0]
        if len(ones) != 1 or any(p not in (0.0, 1.0) for p in column):
            return None
        out.append(ones[0])
    return out


@dataclass(frozen=True)
class CptView:
    """A CPT read back from CIR: its node, axis variables and decision function."""

    node: Node
    output: Node
    inputs: tuple[Node, ...]
    function: tuple[int, ...] | None  # None: not deterministic

    @staticmethod
    def labels(node: Node) -> list[str]:
        return [str(x) for x in (node.get("domain") or {}).get("labels") or []]

    def comparable(self) -> list[Any]:
        return [
            _display(self.output),
            self.labels(self.output),
            [[_display(n), self.labels(n)] for n in self.inputs],
            list(self.function) if self.function is not None else None,
        ]


def _display(node: Node) -> str:
    return str(node.get("dmn_name") or node.get("name") or node.id)


def cpt_views(graph: CIRGraph) -> list[CptView]:
    """Every distribution with ``cpt_axes`` naming labeled categorical variables."""
    out = []
    for node in graph.distributions():
        axes = node.get("cpt_axes")
        if not isinstance(axes, list) or not axes or not all(a in graph.nodes for a in axes):
            continue
        variables = [graph.nodes[a] for a in axes]
        if any(v.kind is not NodeKind.VARIABLE or not CptView.labels(v) for v in variables):
            continue
        sizes = [len(CptView.labels(v)) for v in variables]
        values = node.get("values")
        function = (
            decision_function(values, sizes[0], sizes[1:]) if isinstance(values, list) else None
        )
        out.append(
            CptView(
                node,
                variables[0],
                tuple(variables[1:]),
                tuple(function) if function is not None else None,
            )
        )
    return out
