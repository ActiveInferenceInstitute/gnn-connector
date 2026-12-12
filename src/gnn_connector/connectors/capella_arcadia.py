"""``capella.arcadia``: Capella (Arcadia) functional chains, modes and states (issue #74).

Capella stores a model as one XMI file (``.capella``; ``.melodymodeller`` in
Capella 1.x), root ``capellamodeller:Project``, every element with an ``id``
and its type in ``xsi:type`` (verified against Capella's own test and sample
models; see ``docs/audits/capella.arcadia.md``). Import reads, through
:mod:`connectors.xmlsafe`:

* **functional chains** (``fa:FunctionalChain``, ``oa:OperationalProcess``) as
  process CIR: a chain is a ``Process`` node (``variant: functional_chain``)
  that ``contains`` one ``Process`` node per involved function
  (``FunctionalChainInvolvementFunction``, named after the function), with a
  ``flows_to`` edge per involved exchange (``FunctionalChainInvolvementLink``,
  ``source``/``target`` involvements, named after the functional exchange); a
  reference to another chain (``FunctionalChainReference``) is one node;
* **modes and states** of one state machine (``capellacommon:StateMachine``;
  option ``state_machine`` picks it by name or id, default the first with
  states) through the statechart service (:class:`cir.statechart.Statechart`):
  ``State`` and ``Mode`` are states, an ``InitialPseudoState`` marks the
  initial state of its region, a ``FinalState`` a terminal one, a state with
  regions is a composite (one child factor per region), and a
  ``StateTransition`` is a transition labelled by its trigger description, its
  triggers' names, or ``noop``.

Everything else (components, allocations, data, capabilities, exchanges
outside chains, other state machines, choice and history pseudo-states,
guards and effects) is reported as loss.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.statechart import Statechart
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

XSI_TYPE = "{http://www.w3.org/2001/XMLSchema-instance}type"
MODELLER = re.compile(r"^http://www\.polarsys\.org/capella/core/modeller/(?P<version>[0-9.]+)$")
MAX_BYTES = 32 * 1024 * 1024
MAX_ELEMENTS = 400_000
CHAINS = ("fa:FunctionalChain", "oa:OperationalProcess")
STATES = ("capellacommon:State", "capellacommon:Mode")
DROPPED_PSEUDO = (
    "capellacommon:ChoicePseudoState",
    "capellacommon:ForkPseudoState",
    "capellacommon:JoinPseudoState",
    "capellacommon:TerminatePseudoState",
    "capellacommon:EntryPointPseudoState",
    "capellacommon:ExitPointPseudoState",
)
HISTORY = ("capellacommon:DeepHistoryPseudoState", "capellacommon:ShallowHistoryPseudoState")
CHAIN_PARTS = {
    "fa:FunctionalChainInvolvementFunction",
    "fa:FunctionalChainInvolvementLink",
    "fa:FunctionalChainReference",
}


class CapellaError(ValueError):
    """Not a Capella model this reader can read."""


def kind(element: Element) -> str:
    """``org.polarsys.capella.core.data.fa:FunctionalChain`` -> ``fa:FunctionalChain``."""
    value = element.get(XSI_TYPE) or ""
    prefix, _, name = value.rpartition(":")
    return f"{prefix.rsplit('.', 1)[-1]}:{name}" if prefix else name


def refs(value: str | None) -> list[str]:
    """``#id1 #id2`` (Capella's same-file references) -> ids."""
    return [part[1:] for part in (value or "").split() if part.startswith("#")]


@dataclass
class Read:
    version: str
    name: str
    graph: CIRGraph
    chains: list[dict[str, Any]] = field(default_factory=list)
    machines: list[str] = field(default_factory=list)
    machine: str | None = None
    loss: list[LossItem] = field(default_factory=list)


def _layer(path: Sequence[Element]) -> str | None:
    for element in reversed(path):
        found = kind(element)
        for key, layer in (
            ("oa:OperationalAnalysis", "operational"),
            ("ctx:SystemAnalysis", "system"),
            ("la:LogicalArchitecture", "logical"),
            ("pa:PhysicalArchitecture", "physical"),
            ("epbs:EPBSArchitecture", "epbs"),
        ):
            if found == key:
                return layer
    return None


def read(data: bytes, source_hash: str, connector: str, options: dict[str, Any]) -> Read:
    root = xmlsafe.parse(data, max_elements=MAX_ELEMENTS)
    namespace = xmlsafe.namespace(root.tag) or ""
    found = MODELLER.match(namespace)
    if xmlsafe.local(root.tag) != "Project" or found is None:
        raise CapellaError(
            f"the root is {root.tag}, not a Capella capellamodeller:Project (Capella 1.x - 7.x)"
        )
    index: dict[str, Element] = {}
    parents: dict[int, list[Element]] = {}
    stack: list[tuple[Element, list[Element]]] = [(root, [])]
    while stack:
        element, path = stack.pop()
        if element.get("id"):
            index[str(element.get("id"))] = element
        parents[id(element)] = path
        stack.extend((child, [*path, element]) for child in element)
    origin = Origin(connector, source_hash)
    name = str(root.get("name") or "Capella model")
    out = Read(found["version"], name, CIRGraph())
    chains = [e for e in root.iter() if kind(e) in CHAINS]
    machines = [e for e in root.iter() if kind(e) == "capellacommon:StateMachine"]
    out.machines = [str(m.get("name") or m.get("id")) for m in machines]
    chosen = _choose(machines, options.get("state_machine"))
    if chosen is not None:
        out.machine = str(chosen.get("name") or chosen.get("id"))
        chart, loss = statechart(chosen, index)
        out.loss += loss
        head = {"factor": "s", "action": "u"}
        out.graph = chart.build(head, f"{name}: {out.machine}", origin)
        out.loss += chart.loss
        if len(machines) > 1:
            others = [m for m in out.machines if m != out.machine]
            out.loss.append(
                LossItem(
                    "LOSS-CAPELLA-OTHER-STATE-MACHINES",
                    LossSeverity.WARN,
                    f"one state machine per import ({out.machine}); not read: "
                    + ", ".join(others[:10])
                    + (" ..." if len(others) > 10 else "")
                    + " (option state_machine)",
                )
            )
    elif options.get("state_machine"):
        raise CapellaError(f"no state machine named {options['state_machine']!r}")
    for position, chain in enumerate(chains):
        out.chains.append(_chain(out.graph, chain, index, origin, position, parents))
    _unread(root, out, chains, chosen)
    out.graph.metadata.setdefault("model_name", name)
    out.graph.metadata["capella"] = {
        "version": out.version,
        "project": name,
        "chains": [{k: c[k] for k in ("id", "name", "layer", "functions")} for c in out.chains],
        "state_machine": out.machine,
        "state_machines": out.machines,
    }
    return out


def _choose(machines: Sequence[Element], wanted: Any) -> Element | None:
    if wanted:
        return next(
            (m for m in machines if wanted in (m.get("name"), m.get("id"))),
            None,
        )
    return next((m for m in machines if any(kind(s) in STATES for s in m.iter())), None)


def statechart(machine: Element, index: dict[str, Element]) -> tuple[Statechart, list[LossItem]]:
    """The state machine as the statechart service's intermediate form."""
    chart = Statechart()
    loss: list[LossItem] = []
    names: dict[str, str] = {}
    used: Counter[str] = Counter()
    for element in machine.iter():
        if kind(element) in (*STATES, "capellacommon:FinalState"):
            label = str(element.get("name") or element.get("id")).strip() or "state"
            used[label] += 1
            names[str(element.get("id"))] = (
                label if used[label] == 1 else f"{label} ({used[label]})"
            )
    dropped: Counter[str] = Counter()
    transitions: list[Element] = []

    def region(element: Element) -> None:
        for state in xmlsafe.children(element, "ownedStates"):
            found = kind(state)
            sid = str(state.get("id"))
            if found in STATES or found == "capellacommon:FinalState":
                chart.state(names[sid])
                regions = xmlsafe.children(state, "ownedRegions")
                inner = [r for r in regions if xmlsafe.children(r, "ownedStates")]
                if inner:
                    chart.open(names[sid])
                    for k, sub in enumerate(inner):
                        if k:
                            chart.split()
                        region(sub)
                    chart.close()
                if found == "capellacommon:FinalState":
                    chart.transition(names[sid], "[*]", "")
            elif found in HISTORY:
                chart.history(None, deep=found.endswith("DeepHistoryPseudoState"))
            elif found != "capellacommon:InitialPseudoState":
                dropped[found.split(":")[-1]] += 1
        transitions.extend(xmlsafe.children(element, "ownedTransitions"))

    for top in xmlsafe.children(machine, "ownedRegions"):
        region(top)
    if len(xmlsafe.children(machine, "ownedRegions")) > 1:
        loss.append(
            LossItem(
                "LOSS-CAPELLA-REGIONS",
                LossSeverity.WARN,
                "only the state machine's first top-level region is a factor; the others are "
                "read into it",
            )
        )
    for transition in transitions:
        source = index.get(next(iter(refs(transition.get("source"))), ""))
        target = index.get(next(iter(refs(transition.get("target"))), ""))
        if source is None or target is None:
            dropped["StateTransition"] += 1
            continue
        a, b = str(source.get("id")), str(target.get("id"))
        if kind(source) == "capellacommon:InitialPseudoState" and b in names:
            chart.transition("[*]", names[b], "")
            continue
        if a not in names or b not in names:
            dropped["StateTransition"] += 1
            continue
        label = (transition.get("triggerDescription") or "").strip()
        if not label:
            events = [index[t].get("name") for t in refs(transition.get("triggers")) if t in index]
            label = " ".join(str(e) for e in events if e)
        label = re.sub(r"[\[\]/]", " ", label).strip()
        chart.transition(names[a], names[b], label or "noop")
        for attribute, code, what in (
            ("guard", "LOSS-SC-GUARD", "guard"),
            ("effect", "LOSS-SC-EXECUTABLE", "effect"),
        ):
            if transition.get(attribute):
                loss.append(
                    LossItem(
                        code,
                        LossSeverity.WARN,
                        f"transition {names[a]} -> {names[b]}: {what} dropped",
                    )
                )
    if dropped:
        loss.append(
            LossItem(
                "LOSS-CAPELLA-PSEUDOSTATES",
                LossSeverity.WARN,
                "not read (no GNN form): "
                + ", ".join(f"{n} x{c}" for n, c in sorted(dropped.items()))
                + "; transitions through them are dropped",
            )
        )
    return chart, loss


def _chain(
    graph: CIRGraph,
    chain: Element,
    index: dict[str, Element],
    origin: Origin,
    position: int,
    parents: dict[int, list[Element]],
) -> dict[str, Any]:
    cid = str(chain.get("id"))
    name = str(chain.get("name") or cid)
    layer = _layer(parents.get(id(chain), []))
    node_id = f"capella:{cid}"
    graph.add_node(
        Node(
            node_id,
            NodeKind.PROCESS,
            origin,
            {
                "name": name,
                "variant": "functional_chain",
                "capella_id": cid,
                "capella_type": kind(chain),
                "order": position,
                **({"layer": layer} if layer else {}),
            },
        )
    )
    functions = 0
    involvements = xmlsafe.children(chain, "ownedFunctionalChainInvolvements")
    for k, involvement in enumerate(involvements):
        found = kind(involvement)
        iid = str(involvement.get("id"))
        involved = index.get(next(iter(refs(involvement.get("involved"))), ""))
        if found in ("fa:FunctionalChainInvolvementFunction", "fa:FunctionalChainReference"):
            functions += found.endswith("Function")
            attrs: dict[str, Any] = {
                "name": str(involved.get("name")) if involved is not None else iid,
                "variant": "function" if found.endswith("Function") else "chain_reference",
                "capella_id": iid,
                "order": k,
            }
            if involved is not None:
                attrs["involved"] = str(involved.get("id"))
                attrs["involved_type"] = kind(involved)
            graph.add_node(Node(f"capella:{iid}", NodeKind.PROCESS, origin, attrs))
            graph.add_edge(Edge(node_id, f"capella:{iid}", EdgeKind.CONTAINS, origin))
    for k, link in enumerate(involvements):
        if kind(link) != "fa:FunctionalChainInvolvementLink":
            continue
        source = next(iter(refs(link.get("source"))), "")
        target = next(iter(refs(link.get("target"))), "")
        if f"capella:{source}" not in graph.nodes or f"capella:{target}" not in graph.nodes:
            continue
        exchange = index.get(next(iter(refs(link.get("involved"))), ""))
        attrs = {"capella_id": str(link.get("id")), "order": k}
        if exchange is not None and exchange.get("name"):
            attrs["name"] = str(exchange.get("name"))
        graph.add_edge(
            Edge(f"capella:{source}", f"capella:{target}", EdgeKind.FLOWS_TO, origin, attrs)
        )
    return {"id": cid, "name": name, "layer": layer, "functions": functions}


def _unread(root: Element, out: Read, chains: list[Element], machine: Element | None) -> None:
    covered: set[int] = set()
    for element in [*chains, *([machine] if machine is not None else [])]:
        covered |= {id(e) for e in element.iter()}
    counts: Counter[str] = Counter()
    for element in root.iter():
        found = kind(element)
        if found and id(element) not in covered and found not in CHAIN_PARTS:
            counts[found] += 1
    if counts:
        top = ", ".join(f"{k} x{c}" for k, c in counts.most_common(12))
        out.loss.append(
            LossItem(
                "LOSS-CAPELLA-UNMAPPED",
                LossSeverity.INFO,
                f"{sum(counts.values())} element(s) outside the chains and the state machine "
                f"are not mapped (architecture, components, exchanges, data...): {top}",
                recoverable_via="the source document",
            )
        )


class CapellaArcadiaConnector(Connector):
    """Import (``capella.arcadia.yaml``): functional chains and one state machine."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        if len(src.data) > MAX_BYTES:
            return OperationResult.refused(
                "import", self.id, [f"{src.name} is larger than {MAX_BYTES} bytes"]
            )
        try:
            found = read(src.data, src.hash, self.id, params)
        except xmlsafe.XmlError as exc:
            if "GC-PRF-001" in str(exc):
                return OperationResult.refused("import", self.id, [str(exc)])
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-CAPELLA-001", str(exc), span=Span(src.name))],
            )
        except CapellaError as exc:
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-CAPELLA-002", str(exc), span=Span(src.name))],
            )
        if not found.chains and found.machine is None:
            return OperationResult.unsupported(
                "import", self.id, f"{self.id}: the model has no functional chain and no state"
            )
        graph = found.graph
        if graph.metadata.get("model_name") in (None, ""):
            graph.metadata["model_name"] = found.name or Path(src.name).stem
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"), found.loss)
        result.cir, result.loss = graph, loss
        result.data["capella"] = {
            "version": found.version,
            "chains": found.chains,
            "state_machine": found.machine,
            "state_machines": found.machines,
        }
        result.diagnostics.extend(validate(graph))
        return result.settle()
