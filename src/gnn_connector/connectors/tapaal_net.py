"""``tapaal.net``: timed-arc Petri nets for TAPAAL.

The net comes from the process CIR, through the Petri-net service:

* a BPMN process (``bpmn.process``, any profile) is its workflow net
  (:func:`connectors.bpmn.semantics.workflow_net`): places are sequence flows,
  each enabled step (one per incoming flow of an activity, one per branch of a
  choice) is a transition; the process is complete when no token remains;
* a PNML net (``pnml.petri``) is written as it is; complete when tokens sit on
  sink places only;
* any other discrete model (a CACAO or YAWL import's reactive model, a GNN
  model) is the state machine net of its transition view
  (:func:`connectors.pnml.net.derive_net`). Explicit ``source=model`` selects
  this view even when the CIR also carries a native process net.

Declared durations (option ``durations``: a transition by BPMN or PNML id or
name, with ``min`` and ``max`` time units) become the age interval
``[min,max]`` of every input arc of that transition, and ``<= max`` the
invariant of an input place all of whose consumers have a maximum. The option
``deadline`` adds a clock (place ``deadline_clock`` with one token, a
transition ``deadline_late`` enabled when its age exceeds the deadline,
place ``deadline_missed``) and the query ``EF (deadline_missed=1 and <the
process has not completed>)``: satisfied when some run misses the deadline.

The format is the one TAPAAL's engines read (``unfoldTACPN``'s PNML parser):
``<pnml><net
type="P/T net">`` with ``<place id name invariant initialMarking>``,
``<transition id name urgent>``, ``<inputArc inscription="[a,b]" weight>``
and ``<outputArc inscription="1" weight>``; queries in TAPAAL's text syntax
(``EF (P=1 and Q>=1)``). ``validate_target`` checks a single artifact.
Export with ``evaluate_queries=True`` to check the emitted pairs in VerifyTAPN.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, EdgeKind
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors import tapaal_queries
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.bpmn.parse import flow_nodes
from gnn_connector.connectors.bpmn.semantics import workflow_net
from gnn_connector.connectors.bpmn.write import has_process
from gnn_connector.connectors.checkers import MAX_ARTIFACT_BYTES, Mangler, header_line
from gnn_connector.connectors.pnml.net import derive_net, has_net, net_from_cir
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/xml"
QUERY_MEDIA_TYPE = "text/x-tapaal-query"
ARTIFACT = "model.xml"
CLOCK, LATE, MISSED = "deadline_clock", "deadline_late", "deadline_missed"
RESERVED = frozenset(
    {"EF", "EG", "AF", "AG", "and", "or", "not", "true", "false", "deadlock", "inf",
     CLOCK, LATE, MISSED}
)  # fmt: skip
INTERVAL = re.compile(r"^\s*([\[(])\s*(\d+)\s*,\s*(\d+|inf)\s*([\])])\s*$")
INVARIANT = re.compile(r"^\s*(<=?)\s*(\d+|inf)\s*$")
MAX_TIME = 1_000_000
EVALUATION_HINT = "use evaluate_queries=true on export to check the net and queries together"


class TapaalError(ValueError):
    """A declared duration or deadline that does not fit the net."""


@dataclass
class Place:
    ident: str
    original: str
    initial: int = 0
    invariant: int | None = None  # max age, None: < inf


@dataclass
class Transition:
    ident: str
    original: str  # the CIR node or PNML transition it comes from
    name: str


@dataclass
class Arc:
    place: int
    transition: int
    weight: int = 1
    interval: tuple[int, int | None] = (0, None)  # input arcs only


@dataclass
class TimedNet:
    source: str  # bpmn | pnml | model
    places: list[Place] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    inputs: list[Arc] = field(default_factory=list)
    outputs: list[Arc] = field(default_factory=list)
    final: list[int] | None = None  # places allowed to hold tokens at completion
    timers: list[str] = field(default_factory=list)  # BPMN timer events (CIR ids)


# ------------------------------------------------------------------ nets from CIR
def _bpmn(graph: CIRGraph, names: Mangler) -> TimedNet | None:
    # YAWL and CACAO also connect process nodes with FLOWS_TO edges.
    if not has_process(graph):
        return None
    nodes = flow_nodes(graph)
    ids = {n.id for n in nodes}
    flows = [e for e in graph.edges_of(EdgeKind.FLOWS_TO) if e.source in ids and e.target in ids]
    if not flows:
        return None
    native_ids = [n.get("bpmn_id") for n in nodes]
    native_ids.extend(e.get("bpmn_id") for e in flows)
    if any(not isinstance(i, str) or not i.strip() for i in native_ids):
        raise SelectionError("BPMN flow nodes and sequence flows need nonempty IDs")
    if len(set(native_ids)) != len(native_ids):
        raise SelectionError("BPMN flow nodes and sequence flows need distinct IDs")
    petri = workflow_net(graph)
    if not any(petri.initial):
        raise SelectionError("the BPMN workflow has no initial flow from a start event")
    net = TimedNet("bpmn")
    net.places = [
        Place(names.name("place", p), p, petri.initial[i]) for i, p in enumerate(petri.places)
    ]
    # Allocate native IDs first so a generated branch suffix cannot claim a
    # later task's name and accidentally take its declared duration.
    labels = {
        step.node: names.name("transition", str(graph.nodes[step.node].get("bpmn_id")))
        for step in petri.steps
    }
    seen: dict[str, int] = {}
    for step in petri.steps:
        node = graph.nodes[step.node]
        base = labels[step.node]
        for branch in step.branches:
            seen[base] = seen.get(base, 0) + 1
            label = base if seen[base] == 1 else names.name("branch", f"{base}_{seen[base]}")
            t = len(net.transitions)
            net.transitions.append(Transition(label, step.node, str(node.get("name") or "")))
            for p in sorted(set(step.consume)):
                net.inputs.append(Arc(p, t, step.consume.count(p)))
            for p in sorted(set(branch)):
                net.outputs.append(Arc(p, t, branch.count(p)))
    net.final = []  # BPMN: complete when no token remains
    net.timers = [n.id for n in nodes if n.get("trigger") == "timer"]
    return net


def _pnml(graph: CIRGraph, names: Mangler, factor: str | None, *, native: bool) -> TimedNet:
    pnml = net_from_cir(graph) if native else derive_net(graph, factor)
    net = TimedNet("pnml" if native else "model")
    index = {p.id: i for i, p in enumerate(pnml.places)}
    net.places = [Place(names.name("place", p.id), p.id, p.initial) for p in pnml.places]
    tindex = {}
    for t in pnml.transitions:
        tindex[t.id] = len(net.transitions)
        node = f"pnml:{t.id}" if native else t.id
        net.transitions.append(Transition(names.name("transition", t.id), node, t.name or ""))
    for a in pnml.arcs:
        if a.source in index and a.target in tindex:
            net.inputs.append(Arc(index[a.source], tindex[a.target], a.weight))
        elif a.source in tindex and a.target in index:
            net.outputs.append(Arc(index[a.target], tindex[a.source], a.weight))
    if native:
        sources = {a.source for a in pnml.arcs}
        net.final = [i for i, p in enumerate(pnml.places) if p.id not in sources]
    return net


def timed_net(graph: CIRGraph, params: Mapping[str, Any], names: Mangler) -> TimedNet:
    """The net of ``graph`` with the declared durations and deadline applied."""
    source = str(params.get("source") or "auto")
    net = _bpmn(graph, names) if source in ("auto", "bpmn") else None
    if net is None:
        if source == "bpmn":
            raise SelectionError("the CIR has no BPMN process")
        net = _pnml(graph, names, params.get("factor"), native=source == "auto" and has_net(graph))
    if net.source != "model" and "factor" in params:
        raise SelectionError("factor applies only to the state machine net (source=model)")
    apply_durations(net, params.get("durations") or [])
    deadline = params.get("deadline")
    if deadline is not None:
        add_deadline(net, int(deadline), names)
    return net


def _matches(t: Transition, key: str) -> bool:
    """A duration names a transition by CIR node id, source id, name or TAPAAL id."""
    return key in (t.original, t.original.split(":", 1)[-1], t.name, t.ident)


def apply_durations(net: TimedNet, raw: Sequence[Any]) -> None:
    for n, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping) or "transition" not in item:
            raise TapaalError(f"duration {n}: expected {{transition, min, max}}")
        key = str(item["transition"])
        low = item.get("min", 0)
        high = item.get("max")
        if not isinstance(low, int) or isinstance(low, bool) or not 0 <= low <= MAX_TIME:
            raise TapaalError(f"duration {n}: min must be an integer in 0..{MAX_TIME}")
        if high is not None and (
            not isinstance(high, int) or isinstance(high, bool) or not low <= high <= MAX_TIME
        ):
            raise TapaalError(f"duration {n}: max must be an integer in min..{MAX_TIME}")
        hits = [i for i, t in enumerate(net.transitions) if _matches(t, key)]
        if not hits:
            raise TapaalError(f"duration {n}: no transition {key!r}")
        for arc in net.inputs:
            if arc.transition in hits:
                arc.interval = (low, high)
    for p, place in enumerate(net.places):
        consumers = [a for a in net.inputs if a.place == p]
        bounds = [a.interval[1] for a in consumers]
        if consumers and all(b is not None for b in bounds):
            place.invariant = max(b for b in bounds if b is not None)


def add_deadline(net: TimedNet, deadline: int, names: Mangler) -> None:
    if not 0 <= deadline <= MAX_TIME:
        raise TapaalError(f"the deadline must be an integer in 0..{MAX_TIME}")
    clock = len(net.places)
    net.places.append(Place(CLOCK, CLOCK, 1))
    net.places.append(Place(MISSED, MISSED, 0))
    t = len(net.transitions)
    net.transitions.append(Transition(LATE, LATE, "deadline passed"))
    # Age > deadline: the left-open interval (deadline, inf).
    net.inputs.append(Arc(clock, t, 1, (deadline, None)))
    net.outputs.append(Arc(clock + 1, t, 1))


# ------------------------------------------------------------------ writing
def interval_text(interval: tuple[int, int | None], left_open: bool = False) -> str:
    low, high = interval
    return f"{'(' if left_open else '['}{low},{'inf)' if high is None else f'{high}]'}"


def write(net: TimedNet, header: Mapping[str, Any], net_id: str) -> str:
    root = ET.Element("pnml")
    root.append(ET.Comment(" " + header_line(header) + " "))
    element = ET.SubElement(root, "net", {"id": net_id, "type": "P/T net"})
    for place in net.places:
        invariant = "< inf" if place.invariant is None else f"<= {place.invariant}"
        ET.SubElement(
            element,
            "place",
            {
                "id": place.ident,
                "name": place.ident,
                "invariant": invariant,
                "initialMarking": str(place.initial),
            },
        )
    for t in net.transitions:
        ET.SubElement(element, "transition", {"id": t.ident, "name": t.ident, "urgent": "false"})
    for arc in net.inputs:
        late = net.transitions[arc.transition].ident == LATE
        attrs = {
            "inscription": interval_text(arc.interval, left_open=late),
            "source": net.places[arc.place].ident,
            "target": net.transitions[arc.transition].ident,
        }
        if arc.weight != 1:
            attrs["weight"] = str(arc.weight)
        ET.SubElement(element, "inputArc", attrs)
    for arc in net.outputs:
        attrs = {
            "inscription": "1",
            "source": net.transitions[arc.transition].ident,
            "target": net.places[arc.place].ident,
        }
        if arc.weight != 1:
            attrs["weight"] = str(arc.weight)
        ET.SubElement(element, "outputArc", attrs)
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _busy_places(net: TimedNet) -> list[Place]:
    """Places whose tokens count against completion, excluding the deadline monitor."""
    if net.final is None:
        return []
    final = set(net.final)
    return [
        p for i, p in enumerate(net.places) if i not in final and p.ident not in (CLOCK, MISSED)
    ]


def queries(net: TimedNet) -> list[dict[str, str]]:
    """Completion (when the source defines it) and the deadline query."""
    busy = _busy_places(net)
    if not busy:
        return []
    done = " and ".join(f"{p.ident}=0" for p in busy)
    out = [
        {
            "name": "completion",
            "formula": f"EF ({done})",
            "comment": "the process can complete",
        }
    ]
    if any(p.ident == MISSED for p in net.places):
        running = " or ".join(f"{p.ident}>=1" for p in busy)
        out.append(
            {
                "name": "deadline",
                "formula": f"EF ({MISSED}=1 and ({running}))",
                "comment": "satisfied when some run misses the deadline",
            }
        )
    return out


# ------------------------------------------------------------------ structure
def _timed_interval(text: str) -> bool | None:
    """Return None for an invalid or empty interval, False for all nonnegative ages."""
    found = INTERVAL.fullmatch(text)
    if not found:
        return None
    left, start, stop, right = found.groups()
    if stop == "inf":
        if right != ")":
            return None
        return left != "[" or int(start) != 0
    low, high = int(start), int(stop)
    if low > high or (low == high and (left, right) != ("[", "]")):
        return None
    return True


def check_structure(data: bytes) -> tuple[list[Diagnostic], dict[str, Any]]:
    """What unfoldTACPN's parser needs: ids, arc ends, intervals, invariants, weights."""
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except (DefusedXmlException, ET.ParseError) as exc:
        return [error("GC-TAPAAL-002", f"not well-formed or unsafe XML: {exc}")], {}
    problems: list[Diagnostic] = []
    if root.tag != "pnml":
        return [error("GC-TAPAAL-003", f"the root is <{root.tag}>, not <pnml>")], {}
    nets = root.findall("net")
    if len(nets) != 1:
        return [error("GC-TAPAAL-003", f"{len(nets)} <net> elements, expected one")], {}
    net = nets[0]
    ids = [node.get("id", "") for node in net if node.tag in ("place", "transition")]
    if not ids:
        problems.append(error("GC-TAPAAL-004", "the net contains no places or transitions"))
    elif any(not name.strip() for name in ids) or len(set(ids)) != len(ids):
        problems.append(error("GC-TAPAAL-004", "missing or repeated place/transition ids"))
    places = {p.get("id") for p in net.findall("place")}
    transitions = {t.get("id") for t in net.findall("transition")}
    for place in net.findall("place"):
        marking = place.get("initialMarking", "0")
        if not marking.isdigit():
            problems.append(error("GC-TAPAAL-005", f"place {place.get('id')}: marking {marking!r}"))
        if place.get("invariant") is not None and not INVARIANT.match(place.get("invariant", "")):
            problems.append(
                error(
                    "GC-TAPAAL-005",
                    f"place {place.get('id')}: invariant {place.get('invariant')!r}",
                )
            )
    timed = 0
    for kind, sources, targets in (
        ("inputArc", places, transitions),
        ("outputArc", transitions, places),
    ):
        for arc in net.findall(kind):
            if arc.get("source") not in sources or arc.get("target") not in targets:
                ends = "place to a transition" if kind == "inputArc" else "transition to a place"
                problems.append(
                    error(
                        "GC-TAPAAL-004",
                        f"{kind} {arc.get('source')} -> {arc.get('target')} does not join a {ends}",
                    )
                )
            weight = arc.get("weight", "1")
            if not weight.isdigit() or int(weight) < 1:
                problems.append(error("GC-TAPAAL-005", f"{kind}: weight {weight!r}"))
            if kind == "inputArc":
                constrained = _timed_interval(arc.get("inscription", "[0,inf)"))
                if constrained is None:
                    problems.append(
                        error("GC-TAPAAL-005", f"inputArc: interval {arc.get('inscription')!r}")
                    )
                elif constrained:
                    timed += 1
    summary = {
        "places": len(places),
        "transitions": len(transitions),
        "input_arcs": len(net.findall("inputArc")),
        "output_arcs": len(net.findall("outputArc")),
        "timed_arcs": timed,
        "invariants": sum(
            1 for p in net.findall("place") if "inf" not in p.get("invariant", "inf")
        ),
    }
    return problems, summary


# ------------------------------------------------------------------ connector
class TapaalNetConnector(Connector):
    """Export and optionally check timed nets with queries. Validate single files structurally."""

    def tool_status(self) -> list[dict[str, Any]]:
        engine = tapaal_queries.locate()
        return [
            {
                "name": tapaal_queries.ENGINE.label,
                "found": engine is not None,
                "path": engine[0].path if engine else None,
            }
        ]

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        missing = []
        if request.params.get("evaluate_queries") and tapaal_queries.locate() is None:
            missing.append(tapaal_queries.MISSING)
        return evaluate(self.manifest, request, missing_tools=missing)

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED)
        try:
            net = timed_net(cir, params, names)
        except TapaalError as exc:
            return OperationResult.failed(
                "export", self.id, str(exc), [error("GC-TAPAAL-001", str(exc))]
            )
        except SelectionError as exc:
            return OperationResult.unsupported(
                "export",
                self.id,
                f"{self.id} needs a process (BPMN, PNML) or a discrete model: {exc}",
            )
        found = queries(net)
        if params.get("deadline") is not None and not any(q["name"] == "deadline" for q in found):
            return OperationResult.unsupported(
                "export", self.id, "a deadline query needs a process with a completion condition"
            )
        check = params.get("evaluate_queries")
        bound = int(params.get("k_bound") or tapaal_queries.DEFAULT_BOUND)
        if check:
            if not found:
                return OperationResult.unsupported(
                    "export",
                    self.id,
                    "query evaluation needs a process with a completion condition",
                )
            # VerifyTAPN 1.3.3 can crash after printing a verdict for an initially true EF.
            if not any(p.initial for p in _busy_places(net)):
                return OperationResult.unsupported(
                    "export", self.id, "VerifyTAPN cannot check an initially complete process"
                )
            if any(a.weight != 1 for a in (*net.inputs, *net.outputs)):
                return OperationResult.unsupported(
                    "export", self.id, "VerifyTAPN supports only unit-weight arcs"
                )
            if sum(p.initial for p in net.places) > bound:
                return OperationResult.refused(
                    "export", self.id, [f"the initial marking exceeds k_bound={bound}"]
                )
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-TAPAAL-PROBABILITIES",
                LossSeverity.INFO,
                "a timed-arc Petri net is nondeterministic: the CIR's scheduler and B "
                "probabilities are not represented",
                recoverable_via="sidecar",
            )
        )
        if net.source == "model":
            omitted = sorted(
                {node for e in cir.edges_of(EdgeKind.FLOWS_TO) for node in (e.source, e.target)}
            )
            detail = (
                "The state machine keeps one factor's initial and transition support. "
                "It has no completion condition."
            )
            if omitted:
                detail += f" The workflow connecting {len(omitted)} nodes stays in the sidecar."
            loss.add(
                LossItem(
                    "LOSS-TAPAAL-STATE-MACHINE",
                    LossSeverity.INFO,
                    detail,
                    scope=",".join(omitted) or None,
                    recoverable_via="sidecar",
                )
            )
        timed = {
            net.transitions[a.transition].original for a in net.inputs if a.interval != (0, None)
        }
        untimed = [t for t in net.timers if t not in timed]
        if untimed:
            loss.add(
                LossItem(
                    "LOSS-TAPAAL-UNTIMED",
                    LossSeverity.WARN,
                    f"timer event(s) without a declared duration fire at any age: "
                    f"{', '.join(untimed)} (option durations)",
                    scope=",".join(untimed),
                )
            )
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        header = {
            "header": "1",
            "connector": self.id,
            "cir": cir.graph_id,
            "sidecar": side.hash,
            "source": net.source,
            "places": {p.ident: p.original for p in net.places},
            "transitions": {t.ident: t.original for t in net.transitions},
        }
        text = write(net, header, "TAPN1")
        artifacts = [Artifact(ARTIFACT, MEDIA_TYPE, text)]
        problems, _ = check_structure(artifacts[0].data)
        if problems:
            return OperationResult.failed(
                "export", self.id, "the generated TAPAAL net failed its structural check", problems
            )
        artifacts += [
            Artifact(f"{q['name']}.q", QUERY_MEDIA_TYPE, q["formula"] + "\n") for q in found
        ]
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[*artifacts, side],
            data={
                "source": net.source,
                "queries": found,
                "places": len(net.places),
                "transitions": len(net.transitions),
                "timed_arcs": sum(
                    a.interval != (0, None) or net.transitions[a.transition].ident == LATE
                    for a in net.inputs
                ),
                "identifiers": {"places": header["places"], "transitions": header["transitions"]},
            },
        ).settle()
        if check and result.outcome.succeeded:
            tapaal_queries.evaluate_queries(result, artifacts[0], artifacts[1:], bound)
        return result

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """A single file lacks the other half of the model/query pair. Never read siblings."""
        if len(artifact.data) > MAX_ARTIFACT_BYTES:
            return OperationResult.refused(
                "validate_target", self.id, [f"{artifact.name} is above {MAX_ARTIFACT_BYTES} bytes"]
            )
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if artifact.media_type == QUERY_MEDIA_TYPE or artifact.name.endswith(".q"):
            result.outcome = Outcome.UNAVAILABLE
            result.reasons.append(f"the query needs its net: {EVALUATION_HINT}")
            return result
        problems, summary = check_structure(artifact.data)
        result.diagnostics.extend(problems)
        result.data["structure"] = summary
        result.data["structure_valid"] = not problems
        if problems:
            result.outcome = Outcome.FAILED
            result.reasons.append("the XML does not follow TAPAAL's net format")
            return result
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append(f"the net structure is valid. To evaluate queries, {EVALUATION_HINT}")
        return result
