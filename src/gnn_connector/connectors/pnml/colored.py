"""``pnml.colored``: high-level PNML (symmetric nets) with finite colour sets (W8, import).

Extends ``pnml.petri`` to the 2009 PNML high-level grammars (``symmetricnet``
and ``highlevelnet`` net types) for the subset whose colour sets are finite
enumerations (``finiteenumeration``, ``cyclicenumeration``), ``dot`` or
``bool``. The net is *unfolded*: every (place, colour) is a place and every
(transition, binding of its variables) that satisfies the guard is a
transition, so the shared labeled Petri-net service applies.

Terms read (each checked against the grammar, never evaluated as code):
``numberof`` (a ``numberconstant`` count and an element), ``add``, ``all``,
``variable``, ``useroperator`` (an enumeration constant), ``dotconstant``,
``booleanconstant``; guards with ``equality``, ``inequality``, ``and``,
``or``, ``not``. Product sorts, partitions, integer ranges, successor and
predecessor, ``subtract`` and the other operators are ``unsupported``.

Colour sets become factored state spaces: every connected component of the
unfolded net is one marking factor with its own observation modality
(``marking_<c>``, ``activity_<c>``, named by its colour when it has one).
Components step synchronously, one observed transition each per time step;
the unfolded net would interleave them (``LOSS-PNML-COLORED-PRODUCT``).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.builders import build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.petri import (
    MAX_STATES,
    MAX_TOKENS,
    PetriError,
    PetriNet,
    Step,
    model_spec,
    reachability,
)
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.pnml.net import PNML_TERMS, is_silent_name
from gnn_connector.connectors.xmlsafe import child, children, local
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

GRAMMAR = "http://www.pnml.org/version-2009/grammar/"
NET_TYPES = {GRAMMAR + "symmetricnet": "symmetricnet", GRAMMAR + "highlevelnet": "highlevelnet"}
DOT = "dot"
MAX_BINDINGS = 4096
OBSERVATION_NOISE = 0.02


class ColoredError(ValueError):
    """Malformed input (``failed``)."""


class Unsupported(ValueError):
    """Outside the supported subset (``unsupported``)."""


@dataclass
class CPlace:
    id: str
    name: str | None
    sort: str
    initial: dict[str, int] = field(default_factory=dict)


@dataclass
class CTransition:
    id: str
    name: str | None
    guard: Element | None
    guard_text: str | None


@dataclass
class CArc:
    id: str
    source: str
    target: str
    term: Element | None
    text: str | None


@dataclass
class ColoredNet:
    id: str
    name: str | None
    type: str
    sorts: dict[str, list[str]] = field(default_factory=dict)  # sort id -> colours
    constants: dict[str, tuple[str, str]] = field(default_factory=dict)  # const id -> (sort, name)
    variables: dict[str, tuple[str, str]] = field(default_factory=dict)  # var id -> (name, sort)
    places: list[CPlace] = field(default_factory=list)
    transitions: list[CTransition] = field(default_factory=list)
    arcs: list[CArc] = field(default_factory=list)
    unmapped: dict[str, int] = field(default_factory=dict)


def _structure(label: Element | None) -> Element | None:
    """The single element inside ``<label><structure>...</structure></label>``."""
    if label is None:
        return None
    body = child(label, "structure")
    if body is None or len(body) == 0:
        return None
    return body[0]


def _label_text(element: Element, name: str) -> str | None:
    label = child(element, name)
    text = child(label, "text") if label is not None else None
    return (text.text or "").strip() if text is not None else None


def _subterms(term: Element) -> list[Element]:
    return [s[0] for s in children(term, "subterm") if len(s)]


class _Reader:
    def __init__(self, net: ColoredNet) -> None:
        self.net = net

    def sort(self, element: Element | None) -> str:
        """A sort reference (``usersort``) or built-in ``dot``/``bool``; returns its id."""
        if element is None:
            return DOT
        tag = local(element.tag)
        if tag == "usersort":
            ref = str(element.get("declaration"))
            if ref not in self.net.sorts:
                raise ColoredError(f"usersort references unknown sort {ref!r}")
            return ref
        if tag == "dot":
            return DOT
        if tag == "bool":
            self.net.sorts.setdefault("bool", ["true", "false"])
            return "bool"
        raise Unsupported(f"sort {tag} is not a finite enumeration")

    def declarations(self, element: Element) -> None:
        for decl in element.iter():
            tag = local(decl.tag)
            if tag == "namedsort":
                ident = str(decl.get("id") or "")
                body = decl[0] if len(decl) else None
                kind = local(body.tag) if body is not None else ""
                if kind in ("finiteenumeration", "cyclicenumeration") and body is not None:
                    colours = []
                    for constant in children(body, "feconstant"):
                        cid = str(constant.get("id") or "")
                        name = str(constant.get("name") or cid)
                        self.net.constants[cid] = (ident, name)
                        colours.append(name)
                    if not colours or len(set(colours)) != len(colours):
                        raise ColoredError(f"sort {ident}: empty or repeated constants")
                    self.net.sorts[ident] = colours
                elif kind == "dot":
                    self.net.sorts[ident] = [DOT]
                elif kind == "bool":
                    self.net.sorts[ident] = ["true", "false"]
                else:
                    raise Unsupported(
                        f"sort {ident} ({kind or 'empty'}) is not a finite enumeration"
                    )
            elif tag in ("namedoperator", "partition", "arbitrarysort"):
                raise Unsupported(f"{tag} declarations are not supported")
        for decl in element.iter():
            if local(decl.tag) == "variabledecl":
                ident = str(decl.get("id") or "")
                self.net.variables[ident] = (
                    str(decl.get("name") or ident),
                    self.sort(decl[0] if len(decl) else None),
                )
        self.net.sorts.setdefault(DOT, [DOT])

    def multiset(self, term: Element | None, sort: str, binding: dict[str, str]) -> dict[str, int]:
        """Evaluate a marking or inscription term under ``binding`` to colour counts."""
        if term is None:
            if sort != DOT:
                raise ColoredError("a coloured place needs a marking or inscription term")
            return {DOT: 1}
        tag = local(term.tag)
        if tag == "add":
            out: dict[str, int] = {}
            for sub in _subterms(term):
                for colour, count in self.multiset(sub, sort, binding).items():
                    out[colour] = out.get(colour, 0) + count
            return out
        if tag == "all":
            return {c: 1 for c in self.net.sorts[sort]}
        if tag == "numberof":
            parts = _subterms(term)
            if len(parts) != 2 or local(parts[0].tag) != "numberconstant":
                raise Unsupported("numberof needs a numberconstant count")
            try:
                count = int(str(parts[0].get("value")))
            except ValueError as exc:
                raise ColoredError("numberconstant value is not an integer") from exc
            if count < 0:
                raise ColoredError("negative multiplicity")
            inner = self.multiset(parts[1], sort, binding)
            return {c: n * count for c, n in inner.items()}
        return {self.element(term, binding): 1}

    def element(self, term: Element, binding: dict[str, str]) -> str:
        tag = local(term.tag)
        if tag == "variable":
            ref = str(term.get("refvariable"))
            if ref not in binding:
                raise ColoredError(f"unknown variable {ref!r}")
            return binding[ref]
        if tag == "useroperator":
            ref = str(term.get("declaration"))
            if ref not in self.net.constants:
                raise Unsupported(f"operator {ref!r} is not an enumeration constant")
            return self.net.constants[ref][1]
        if tag == "dotconstant":
            return DOT
        if tag == "booleanconstant":
            return str(term.get("value") or "false").lower()
        raise Unsupported(f"term {tag} is not supported")

    def guard(self, term: Element | None, binding: dict[str, str]) -> bool:
        if term is None:
            return True
        tag = local(term.tag)
        parts = _subterms(term)
        if tag == "booleanconstant":
            return str(term.get("value")).lower() == "true"
        if tag in ("equality", "inequality"):
            if len(parts) != 2:
                raise ColoredError(f"{tag} needs two subterms")
            same = self.element(parts[0], binding) == self.element(parts[1], binding)
            return same if tag == "equality" else not same
        if tag == "and":
            return all(self.guard(p, binding) for p in parts)
        if tag == "or":
            return any(self.guard(p, binding) for p in parts)
        if tag == "not" and len(parts) == 1:
            return not self.guard(parts[0], binding)
        raise Unsupported(f"guard operator {tag} is not supported")


def variables_of(term: Element | None) -> set[str]:
    if term is None:
        return set()
    return {str(v.get("refvariable")) for v in term.iter() if local(v.tag) == "variable"}


def parse_colored(data: bytes) -> tuple[ColoredNet, _Reader]:
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        raise ColoredError(str(exc)) from exc
    if local(root.tag) != "pnml":
        raise ColoredError("root element is not pnml")
    nets = children(root, "net")
    if not nets:
        raise ColoredError("no net element")
    element = nets[0]
    net_type = str(element.get("type"))
    if net_type not in NET_TYPES:
        raise Unsupported(f"net type {net_type!r} is not a symmetric or high-level net")
    net = ColoredNet(str(element.get("id") or "net"), _label_text(element, "name"), net_type)
    if len(nets) > 1:
        net.unmapped["further net"] = len(nets) - 1
    reader = _Reader(net)
    pages = [element]
    nodes: list[Element] = []
    while pages:
        page = pages.pop(0)
        for item in page:
            tag = local(item.tag)
            if tag == "page":
                pages.append(item)
            elif tag == "declaration":
                body = child(item, "structure")
                if body is not None:
                    reader.declarations(body)
            elif tag in ("place", "transition", "arc"):
                nodes.append(item)
            elif tag in ("referencePlace", "referenceTransition"):
                raise Unsupported("reference nodes are not supported in coloured nets")
            elif tag not in ("name", "graphics"):
                net.unmapped[tag] = net.unmapped.get(tag, 0) + 1
    net.sorts.setdefault(DOT, [DOT])
    ids: set[str] = set()
    for item in nodes:
        tag, ident = local(item.tag), str(item.get("id") or "")
        if not ident or ident in ids:
            raise ColoredError(f"{tag} id {ident!r} missing or repeated")
        ids.add(ident)
        if tag == "place":
            sort = reader.sort(_structure(child(item, "type")))
            place = CPlace(ident, _label_text(item, "name"), sort)
            marking = child(item, "hlinitialMarking")
            if marking is not None:
                place.initial = reader.multiset(_structure(marking), sort, {})
            net.places.append(place)
        elif tag == "transition":
            condition = child(item, "condition")
            net.transitions.append(
                CTransition(
                    ident,
                    _label_text(item, "name"),
                    _structure(condition),
                    _label_text(item, "condition"),
                )
            )
        else:
            inscription = child(item, "hlinscription")
            net.arcs.append(
                CArc(
                    ident,
                    str(item.get("source")),
                    str(item.get("target")),
                    _structure(inscription),
                    _label_text(item, "hlinscription"),
                )
            )
    return net, reader


@dataclass
class Unfolded:
    places: list[tuple[str, str]]  # (place id, colour)
    steps: list[tuple[str, str, tuple[int, ...], tuple[int, ...]]]  # node, label, consume, produce
    initial: list[int]
    bindings: int


def unfold(net: ColoredNet, reader: _Reader, max_bindings: int = MAX_BINDINGS) -> Unfolded:
    sorts = {p.id: p.sort for p in net.places}
    transition_ids = {t.id for t in net.transitions}
    for arc in net.arcs:
        ends = (arc.source in sorts, arc.target in sorts)
        if ends not in ((True, False), (False, True)) or not (
            {arc.source, arc.target} & transition_ids
        ):
            raise ColoredError(f"arc {arc.id} must join a place and a transition")
    index: dict[tuple[str, str], int] = {}
    places: list[tuple[str, str]] = []
    for place in net.places:
        for colour in net.sorts[place.sort]:
            index[(place.id, colour)] = len(places)
            places.append((place.id, colour))
    initial = [0] * len(places)
    for place in net.places:
        for colour, count in place.initial.items():
            if (place.id, colour) not in index:
                raise ColoredError(f"place {place.id}: colour {colour!r} not in its sort")
            initial[index[(place.id, colour)]] += count
    steps = []
    total = 0
    for transition in net.transitions:
        ins = [a for a in net.arcs if a.target == transition.id]
        outs = [a for a in net.arcs if a.source == transition.id]
        names = sorted(
            set().union(variables_of(transition.guard), *(variables_of(a.term) for a in ins + outs))
        )
        unknown = [v for v in names if v not in net.variables]
        if unknown:
            raise ColoredError(f"transition {transition.id}: undeclared variables {unknown}")
        domains = [net.sorts[net.variables[v][1]] for v in names]
        for values in itertools.product(*domains):
            total += 1
            if total > max_bindings:
                raise Unsupported(f"more than {max_bindings} transition bindings")
            binding = dict(zip(names, values, strict=True))
            if not reader.guard(transition.guard, binding):
                continue

            consume = _tokens(reader, ins, "source", sorts, index, binding)
            produce = _tokens(reader, outs, "target", sorts, index, binding)
            base = transition.name or transition.id
            shown = ",".join(
                f"{net.variables[v][0]}={b}" for v, b in zip(names, values, strict=True)
            )
            label = (
                "" if is_silent_name(transition.name) else (f"{base}[{shown}]" if shown else base)
            )
            steps.append((transition.id, label, consume, produce))
    return Unfolded(places, steps, initial, total)


def _tokens(
    reader: _Reader,
    arcs: list[CArc],
    end: str,
    sorts: dict[str, str],
    index: dict[tuple[str, str], int],
    binding: dict[str, str],
) -> tuple[int, ...]:
    """Unfolded place indices (with multiplicity) an arc set consumes or produces."""
    out: list[int] = []
    for arc in arcs:
        place = getattr(arc, end)
        for colour, count in reader.multiset(arc.term, sorts[place], binding).items():
            if (place, colour) not in index:
                raise ColoredError(f"arc {arc.id}: colour {colour!r} not in {place}")
            out += [index[(place, colour)]] * count
    return tuple(out)


def components(unfolded: Unfolded) -> list[list[int]]:
    """Step indices grouped by connected component of the unfolded net (via shared places)."""
    parent = list(range(len(unfolded.places)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, _, consume, produce in unfolded.steps:
        touched = list(consume) + list(produce)
        for other in touched[1:]:
            parent[find(other)] = find(touched[0])
    groups: dict[int, list[int]] = {}
    for k, (_, _, consume, produce) in enumerate(unfolded.steps):
        touched = list(consume) + list(produce)
        if touched:
            groups.setdefault(find(touched[0]), []).append(k)
    return [groups[g] for g in sorted(groups, key=lambda g: min(groups[g]))]


class PnmlColoredConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            net, reader = parse_colored(src.data)
            unfolded = unfold(net, reader, int(params.get("max_bindings", MAX_BINDINGS)))
        except ColoredError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-PNML-101", str(exc), span=Span(src.name))]
            )
        except Unsupported as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(
            metadata={
                "model_name": net.name or f"{src.name} (coloured PNML)",
                "model_kind": "discrete",
                "pnml_colored": {
                    "net_id": net.id,
                    "net_type": NET_TYPES[net.type],
                    "sorts": {k: v for k, v in sorted(net.sorts.items()) if k != DOT or v != [DOT]},
                },
            }
        )
        self._structure(net, graph, origin)
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        groups = components(unfolded)
        if not groups:
            return OperationResult.unsupported("import", self.id, "no transition can fire")
        factors = []
        semantics = Origin(self.id, src.hash, "semantics")
        noise = float(params.get("observation_noise", OBSERVATION_NOISE))
        used_suffixes: set[str] = set()
        for k, group in enumerate(groups):
            places = sorted(
                {p for i in group for p in (*unfolded.steps[i][2], *unfolded.steps[i][3])}
            )
            local_index = {p: n for n, p in enumerate(places)}
            steps = [
                Step(
                    f"{unfolded.steps[i][0]}#{i}",
                    tuple(local_index[p] for p in unfolded.steps[i][2]),
                    (tuple(local_index[p] for p in unfolded.steps[i][3]),),
                    unfolded.steps[i][1] or None,
                    False,
                )
                for i in group
            ]
            colours = {unfolded.places[p][1] for p in places}
            suffix = re.sub(r"\W+", "_", next(iter(colours))) if len(colours) == 1 else str(k)
            if suffix in used_suffixes or suffix == DOT:
                suffix = str(k)
            used_suffixes.add(suffix)
            petri = PetriNet(
                [f"{unfolded.places[p][0]}.{unfolded.places[p][1]}" for p in places],
                tuple(unfolded.initial[p] for p in places),
                steps,
                final_places=frozenset(
                    local_index[p]
                    for p in places
                    if not any(p in unfolded.steps[i][2] for i in range(len(unfolded.steps)))
                ),
                terms=PNML_TERMS,
            )
            try:
                reach = reachability(
                    petri,
                    controllable=False,
                    max_states=int(params.get("max_states", MAX_STATES)),
                    max_tokens=int(params.get("max_tokens", MAX_TOKENS)),
                )
            except PetriError as exc:
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            loss.extend([i for i in reach.loss if i not in loss.items])
            spec = model_spec(
                petri,
                reach,
                controllable=False,
                observation_noise=noise,
                factor=f"marking_{suffix}",
                observation=f"activity_{suffix}",
                descriptions={
                    f"marking_{suffix}": f"marking of component {suffix} of the unfolded net",
                    f"activity_{suffix}": f"last transition fired in component {suffix}",
                },
            )
            spec.names = {
                "B": f"B_{suffix}",
                "D": f"D_{suffix}",
                "A": f"A_{suffix}",
                "C": f"C_{suffix}",
            }
            build_discrete_model(spec, semantics, graph=graph)
            factors.append((suffix, len(reach.states), len(spec.observations or [])))
        graph.metadata["model_parameters"] = {
            "num_hidden_states": [n for _, n, _ in factors],
            "num_obs": [m for _, _, m in factors],
            "num_actions": 1,
        }
        graph.metadata["assumptions"] = {
            "unfolding": "every (place, colour) a place; every (transition, binding) a transition",
            "factors": "one per connected component of the unfolded net; components step "
            "synchronously",
            "scheduler": "uniform over enabled bindings within a component",
            "final_marking": "tokens only on places no transition consumes from",
            "observation_noise": noise,
        }
        if len(factors) > 1:
            loss.add(
                LossItem(
                    "LOSS-PNML-COLORED-PRODUCT",
                    LossSeverity.WARN,
                    f"{len(factors)} independent components are separate factors that each take "
                    "one step per time step; the unfolded net interleaves them",
                )
            )
        guards = [t.id for t in net.transitions if t.guard is not None]
        if guards:
            loss.add(
                LossItem(
                    "LOSS-PNML-COLORED-GUARD",
                    LossSeverity.INFO,
                    "guards enumerated into the unfolding; kept as text on the transitions",
                    scope=",".join(guards),
                )
            )
        for what, count in sorted(net.unmapped.items()):
            loss.add(LossItem("LOSS-PNML-UNMAPPED-ELEMENT", LossSeverity.INFO, f"{count} {what}"))
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], cir=graph, loss=loss
        )
        result.data["net"] = {
            "places": len(net.places),
            "transitions": len(net.transitions),
            "unfolded_places": len(unfolded.places),
            "unfolded_transitions": len(unfolded.steps),
            "factors": [{"name": f"marking_{s}", "states": n} for s, n, _ in factors],
        }
        result.diagnostics.extend(validate(graph))
        return result.settle()

    @staticmethod
    def _structure(net: ColoredNet, graph: CIRGraph, origin: Origin) -> None:
        order = 0
        for place in net.places:
            attrs: dict[str, Any] = {
                "pnml_id": place.id,
                "variant": "place",
                "colour_set": place.sort,
                "initial_marking": dict(sorted(place.initial.items())),
                "order": order,
            }
            if place.name:
                attrs["name"] = place.name
            graph.add_node(Node(f"pnml:{place.id}", NodeKind.RESOURCE, origin, attrs))
            order += 1
        for transition in net.transitions:
            attrs = {"pnml_id": transition.id, "variant": "transition", "order": order}
            if transition.name:
                attrs["name"] = transition.name
            if transition.guard_text is not None:
                attrs["guard"] = transition.guard_text
            graph.add_node(Node(f"pnml:{transition.id}", NodeKind.PROCESS, origin, attrs))
            order += 1
        for position, arc in enumerate(net.arcs):
            if f"pnml:{arc.source}" in graph.nodes and f"pnml:{arc.target}" in graph.nodes:
                attrs = {"pnml_id": arc.id, "order": position}
                if arc.text:
                    attrs["inscription"] = arc.text
                graph.add_edge(
                    Edge(
                        f"pnml:{arc.source}", f"pnml:{arc.target}", EdgeKind.FLOWS_TO, origin, attrs
                    )
                )
