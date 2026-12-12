"""CIR construction shared by the schema connectors (twins, assets, robots, systems).

DTDL, AAS, OPC UA, URDF, SSP and SysML v2 all describe *what can be observed
and done* rather than a generative model: typed data points become observation
(or state, parameter) variables, operations become action values, and the
containing devices become ``Agent`` nodes. :class:`SchemaBuilder` is that one
place: GNN-safe identifiers (unique, ``[A-Za-z_]\\w*``, the source name kept),
categorical and continuous domains, ``contains`` and ``depends_on`` edges with
GNN connection attributes, units resolved through the unit registry (an
unknown unit is kept as ``source_unit`` and reported, never written as
``units``: CIR ``units`` must be registry codes), and loss bookkeeping.

The result is a *schema*: it carries no tensors, so :meth:`finish` records what
a runnable model still needs in ``metadata.completion_required``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.core import discretize, units
from gnn_connector.core.diagnostics import Diagnostic
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.sources import Source

_IDENT = re.compile(r"^[A-Za-z_]\w*$")


def identifier(text: str, fallback: str = "x") -> str:
    """A GNN identifier for ``text`` (non-word runs become ``_``; a leading digit gets ``n_``)."""
    out = re.sub(r"\W+", "_", text, flags=re.ASCII).strip("_") or fallback
    return out if not out[0].isdigit() else f"n_{out}"


class SchemaBuilder:
    """Accumulates a schema CIR graph, its loss items and diagnostics."""

    def __init__(
        self,
        origin: Origin,
        *,
        unit_aliases: Mapping[str, str] | None = None,
    ) -> None:
        self.origin = origin
        self.graph = CIRGraph()
        self.loss: list[LossItem] = []
        self.diagnostics: list[Diagnostic] = []
        self.unit_aliases = dict(unit_aliases or {})
        self.order = 0
        self.connection = 0
        self._names: set[str] = set()
        self._unknown_units: dict[str, list[str]] = {}

    def adopt(self, graph: CIRGraph) -> None:
        """Continue an existing graph (orders, connection numbers and names after its own)."""
        self.graph = graph
        self.order = 1 + max((int(n.get("order", -1)) for n in graph.nodes.values()), default=-1)
        self.connection = 1 + max(
            (e.get("connection", -1) for e in graph.edges if isinstance(e.get("connection"), int)),
            default=-1,
        )
        self._names.update(str(n.get("name")) for n in graph.nodes.values() if n.get("name"))

    # -- names ---------------------------------------------------------------
    def name(self, text: str, fallback: str = "x") -> str:
        """A unique GNN identifier derived from ``text``."""
        base = identifier(text, fallback)
        name, number = base, 2
        while name in self._names:
            name, number = f"{base}_{number}", number + 1
        self._names.add(name)
        return name

    # -- nodes ---------------------------------------------------------------
    def node(self, node_id: str, kind: NodeKind, attrs: Mapping[str, Any]) -> Node:
        node = self.graph.add_node(Node(node_id, kind, self.origin, {**attrs, "order": self.order}))
        self.order += 1
        return node

    def agent(self, text: str, variant: str, attrs: Mapping[str, Any] | None = None) -> Node:
        name = self.name(text, "agent")
        attrs = {"name": name, "variant": variant, **(attrs or {})}
        return self.node(f"agent:{name}", NodeKind.AGENT, attrs)

    def variable(
        self,
        text: str,
        role: Role,
        domain: dict[str, Any],
        attrs: Mapping[str, Any] | None = None,
        *,
        unit: str | None = None,
    ) -> Node:
        """A variable named after ``text`` (domains: :func:`categorical`, :func:`continuous`)."""
        name = self.name(text)
        size = domain.get("size", domain.get("dim"))
        extra: dict[str, Any] = dict(attrs or {})
        if unit:
            extra.update(self.unit_attrs(unit, f"v:{name}"))
        return self.node(
            f"v:{name}",
            NodeKind.VARIABLE,
            {
                "name": name,
                "role": role.value,
                "dtype": "integer" if domain["type"] == "categorical" else "float",
                **({"dimensions": [size, 1]} if isinstance(size, int) else {}),
                "domain": domain,
                **extra,
            },
        )

    def unit_attrs(self, unit: str, scope: str) -> dict[str, Any]:
        """``units`` (a registry code, through the connector's aliases) when the unit is
        known, with the original spelling in ``source_unit`` when they differ; an
        unknown unit is kept only as ``source_unit`` and reported."""
        code = self.unit_aliases.get(unit, unit)
        try:
            units.resolve(code)
        except units.UnitError:
            self._unknown_units.setdefault(unit, []).append(scope)
            return {"source_unit": unit}
        return {"units": code} if code == unit else {"units": code, "source_unit": unit}

    # -- edges ---------------------------------------------------------------
    def contain(self, parent: str, child: str) -> None:
        self.graph.add_edge(Edge(parent, child, EdgeKind.CONTAINS, self.origin))

    def connect(
        self,
        source: str,
        target: str,
        *,
        directed: bool = True,
        attrs: Mapping[str, Any] | None = None,
        kind: EdgeKind = EdgeKind.DEPENDS_ON,
    ) -> None:
        extra: dict[str, Any] = {"directed": directed, **(attrs or {})}
        if kind is EdgeKind.DEPENDS_ON:
            extra.update(
                gnn_op=">" if directed else "-",
                connection=self.connection,
                group_sources=[self.graph.nodes[source].get("name")],
                group_targets=[self.graph.nodes[target].get("name")],
                position=0,
            )
            self.connection += 1
        self.graph.add_edge(Edge(source, target, kind, self.origin, extra))

    # -- loss ----------------------------------------------------------------
    def lose(
        self,
        code: str,
        severity: LossSeverity,
        detail: str,
        scope: str | Sequence[str] | None = None,
    ) -> None:
        if scope is not None and not isinstance(scope, str):
            scope = ",".join(scope)
        self.loss.append(LossItem(code, severity, detail, scope=scope))

    def finish(self, metadata: Mapping[str, Any], completion: Sequence[str] = ()) -> CIRGraph:
        """Report unknown units, set metadata and what a runnable model still needs."""
        for unit, scopes in sorted(self._unknown_units.items()):
            self.lose(
                "LOSS-UNIT-UNMAPPED",
                LossSeverity.WARN,
                f"unit {unit!r} is not in the unit registry; kept as source_unit, not converted",
                sorted(scopes),
            )
        self.graph.metadata = dict(metadata)
        needed = list(completion)
        if needed:
            self.graph.metadata["completion_required"] = needed
        return self.graph


def categorical(labels: Sequence[str]) -> dict[str, Any]:
    return {"type": "categorical", "size": len(labels), "labels": [str(x) for x in labels]}


def continuous(
    dim: int = 1, lower: float | None = None, upper: float | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "continuous", "dim": dim}
    if lower is not None or upper is not None:
        out["bounds"] = [lower, upper]
    return out


def discretized(declaration: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """A categorical domain from a :mod:`core.discretize` declaration, and its record.

    Raises :class:`core.discretize.DiscretizationError` for a bad declaration.
    Bins over edges are labeled ``[a, b)`` (the last ``[a, b]``)."""
    strategy = discretize.from_declaration(declaration)
    edges = getattr(strategy, "edges", None)
    if edges:
        last = len(edges) - 2
        labels = [
            f"[{edges[i]:g}, {edges[i + 1]:g}{']' if i == last else ')'}"
            for i in range(len(edges) - 1)
        ]
    else:
        labels = [f"level{i}" for i in range(strategy.size)]
    return categorical(labels), strategy.record()


def finite(value: float | None) -> float | None:
    """``value`` when finite (JSON has no infinity), else None."""
    if value is None or value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def import_result(
    connector: str,
    level: Level,
    src: Source,
    builder: SchemaBuilder,
    data: Mapping[str, Any],
    operation: str = "import",
) -> OperationResult:
    """The settled result of an import: CIR, loss report, diagnostics and CIR validation."""
    result = OperationResult(
        operation,
        connector,
        Outcome.OK,
        inputs=[src.ref()],
        diagnostics=list(builder.diagnostics),
        cir=builder.graph,
        loss=LossReport(connector, operation, level, list(builder.loss)),
        data=dict(data),
    )
    result.diagnostics.extend(validate(builder.graph))
    return result.settle()
