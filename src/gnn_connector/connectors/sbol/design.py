"""SBOL 3 triples -> structural CIR (components, features, interactions, constraints).

Mapping (SBOL 3.1.0 data model, namespace ``http://sbols.org/v3#``):

* every ``Component`` -> a ``Resource`` node ``c:<displayId>`` with its
  ``type`` (SBO) and ``role`` (SO) terms as ``ontology`` CURIEs; its sequences
  (``hasSequence``; the specification's serialization appendix spells it
  ``sequence``, both are read) are metadata;
* every feature (``SubComponent``, ``LocalSubComponent``, ``ExternallyDefined``)
  -> a ``Resource`` node ``f:<component>/<feature>``, ``contains`` from its
  component, ``maps_to`` the component a ``SubComponent`` is an ``instanceOf``;
* every ``Interaction`` -> a ``Process`` node ``i:<component>/<interaction>``;
  each ``Participation`` -> an edge to or from the participant feature by its
  SBO role: reactants and templates flow in, products flow out, regulators
  (inhibitor, stimulator, modifier, promoter) control the interaction, and the
  regulated (inhibited, stimulated, modified) are controlled by it;
* every ``Constraint`` -> ``constrained_by`` from subject to object feature
  with the ``restriction`` IRI's local name;
* the design alternatives -> one action variable ``design`` whose labels are
  the variants of ``CombinatorialDerivation``s when there are any, else the
  composite components no other component instantiates.

Everything else (sequence features and locations, interfaces, models,
collections, experiments, provenance, other annotations) is reported as loss.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.connectors.sysbio.rdf import RDF_TYPE, Term, Triple
from gnn_connector.core.loss import LossItem, LossSeverity

SBOL = "http://sbols.org/v3#"
GC = "urn:aii:gnn-connector:sbol#"  # this repository's annotation namespace (not SBOL)
PROV = "http://www.w3.org/ns/prov#"
FEATURES = ("SubComponent", "LocalSubComponent", "ExternallyDefined")
INTO = {"SBO:0000010", "SBO:0000645"}  # reactant, template
OUT_OF = {"SBO:0000011"}  # product
REGULATORS = {"SBO:0000020", "SBO:0000459", "SBO:0000019", "SBO:0000598"}
REGULATED = {"SBO:0000642", "SBO:0000643", "SBO:0000644"}
_CURIE = re.compile(
    r"^https?://identifiers\.org/(?:[A-Za-z.]+/)?([A-Za-z][A-Za-z0-9.]*:[A-Za-z0-9_.]+)$"
)
MAPPED = {
    "Component",
    "Sequence",
    "CombinatorialDerivation",
    "VariableFeature",
    *FEATURES,
    "Interaction",
    "Participation",
    "Constraint",
}
SBOL_PROPERTIES = {
    "displayId",
    "name",
    "description",
    "hasNamespace",
    "type",
    "role",
    "hasSequence",
    "sequence",
    "hasFeature",
    "hasInteraction",
    "hasConstraint",
    "instanceOf",
    "definition",
    "roleIntegration",
    "hasParticipation",
    "participant",
    "higherOrderParticipant",
    "restriction",
    "subject",
    "object",
    "elements",
    "encoding",
    "template",
    "hasVariableFeature",
    "variable",
    "variant",
    "cardinality",
    "strategy",
    "orientation",
    "hasLocation",
    "start",
    "end",
    "at",
}


class DesignError(ValueError):
    """Triples that are not a usable SBOL 3 document."""


def curie(iri: str) -> str:
    """``https://identifiers.org/SBO:0000251`` -> ``SBO:0000251``; other IRIs unchanged."""
    match = _CURIE.match(iri)
    return match.group(1) if match else iri


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", text) or "_"


@dataclass
class Store:
    """Triples indexed by subject."""

    triples: list[Triple]
    props: dict[str, dict[str, list[Term]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        index: dict[str, dict[str, list[Term]]] = defaultdict(lambda: defaultdict(list))
        for s, p, o in self.triples:
            index[s.value][p.value].append(o)
        self.props = {k: dict(v) for k, v in index.items()}

    def all(self, subject: str, prop: str) -> list[Term]:
        return list(self.props.get(subject, {}).get(prop, []))

    def iris(self, subject: str, prop: str) -> list[str]:
        return sorted(t.value for t in self.all(subject, prop) if t.kind in ("iri", "bnode"))

    def one(self, subject: str, prop: str) -> str | None:
        values = self.all(subject, prop)
        return values[0].value if values else None

    def types(self, subject: str) -> set[str]:
        return {t.value for t in self.all(subject, RDF_TYPE)}

    def of_type(self, sbol_class: str) -> list[str]:
        return sorted(s for s in self.props if SBOL + sbol_class in self.types(s))


@dataclass
class Design:
    graph: CIRGraph
    loss: list[LossItem]
    alternatives: list[dict[str, Any]]


def _sbol(name: str) -> str:
    return SBOL + name


class _Builder:
    def __init__(self, store: Store, origin: Origin) -> None:
        self.s = store
        self.origin = origin
        self.graph = CIRGraph()
        self.loss: list[LossItem] = []
        self.node_of: dict[str, str] = {}  # SBOL IRI -> CIR node id

    def label(self, iri: str) -> str:
        return self.s.one(iri, _sbol("displayId")) or iri.rstrip("/#").rsplit("/", 1)[-1]

    def terms(self, iri: str) -> tuple[list[str], list[str]]:
        types = [curie(t) for t in self.s.iris(iri, _sbol("type"))]
        roles = [curie(t) for t in self.s.iris(iri, _sbol("role"))]
        return types, roles

    def add(self, iri: str, node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> str:
        base, n = node_id, 1
        while node_id in self.graph.nodes:
            n += 1
            node_id = f"{base}~{n}"
        types, roles = self.terms(iri)
        attrs = {
            "name": self.s.one(iri, _sbol("name")) or self.label(iri),
            "display_id": self.label(iri),
            "sbol": iri,
            **({"description": d} if (d := self.s.one(iri, _sbol("description"))) else {}),
            **({"types": types} if types else {}),
            **({"roles": roles} if roles else {}),
            **({"ontology": types + roles} if types or roles else {}),
            **attrs,
        }
        belief = self.s.one(iri, GC + "belief")
        if belief is not None:
            try:
                attrs["belief"] = float(belief)
            except ValueError:
                raise DesignError(f"{iri}: gc:belief {belief!r} is not a number") from None
        self.graph.add_node(Node(node_id, kind, self.origin, attrs))
        self.node_of[iri] = node_id
        return node_id

    def edge(self, a: str, b: str, kind: EdgeKind, attrs: dict[str, Any]) -> None:
        self.graph.add_edge(Edge(a, b, kind, self.origin, attrs))

    def build(self, chosen: list[str] | None) -> Design:
        components = self.s.of_type("Component")
        if not components:
            raise DesignError("no sbol:Component in the document")
        sequences: dict[str, Any] = {}
        for seq in self.s.of_type("Sequence"):
            elements = self.s.one(seq, _sbol("elements")) or ""
            sequences[seq] = {
                "encoding": self.s.one(seq, _sbol("encoding")),
                "length": len(elements),
                "elements": elements,
            }
        for comp in components:
            seq_iris = self.s.iris(comp, _sbol("hasSequence")) + self.s.iris(
                comp, _sbol("sequence")
            )
            self.add(
                comp,
                f"c:{_safe(self.label(comp))}",
                NodeKind.RESOURCE,
                {"sbol_class": "Component", **({"sequences": seq_iris} if seq_iris else {})},
            )
        instantiated: set[str] = set()
        for comp in components:
            parent = self.node_of[comp]
            for feature in self.s.iris(comp, _sbol("hasFeature")):
                classes = {t[len(SBOL) :] for t in self.s.types(feature) if t.startswith(SBOL)}
                kind = next((k for k in FEATURES if k in classes), None)
                if kind is None:
                    self.lose(
                        "LOSS-SBOL-FEATURE",
                        f"{sorted(classes) or 'untyped'} feature not mapped",
                        feature,
                    )
                    continue
                attrs: dict[str, Any] = {"sbol_class": kind}
                if kind == "ExternallyDefined":
                    attrs["definition"] = self.s.one(feature, _sbol("definition"))
                node = self.add(
                    feature,
                    f"f:{parent[2:]}/{_safe(self.label(feature))}",
                    NodeKind.RESOURCE,
                    attrs,
                )
                self.edge(parent, node, EdgeKind.CONTAINS, {})
                if kind == "SubComponent":
                    target = self.s.one(feature, _sbol("instanceOf"))
                    if target is None or target not in self.node_of:
                        raise DesignError(
                            f"{feature}: instanceOf {target!r} is not in the document"
                        )
                    instantiated.add(target)
                    self.edge(node, self.node_of[target], EdgeKind.MAPS_TO, {"sbol": "instanceOf"})
                if self.s.all(feature, _sbol("hasLocation")):
                    self.lose("LOSS-SBOL-LOCATION", "feature locations are not mapped", feature)
        for comp in components:
            self.interactions(comp)
            self.constraints(comp)
            for prop in ("hasInterface", "hasModel"):
                if self.s.all(comp, _sbol(prop)):
                    self.lose("LOSS-SBOL-UNMAPPED", f"{prop} is not mapped", comp)
        alternatives = self.alternatives(components, instantiated, chosen)
        self.unmapped()
        self.graph.metadata.update(
            {
                "model_name": "SBOL 3 design",
                "model_kind": "structural",
                "sbol": {
                    "components": len(components),
                    "sequences": dict(sorted(sequences.items())),
                    "alternatives": alternatives,
                },
            }
        )
        if sequences:
            self.lose(
                "LOSS-SBOL-SEQUENCE-METADATA",
                f"{len(sequences)} sequence(s) are kept as metadata, not modeled",
                None,
                LossSeverity.INFO,
            )
        return Design(self.graph, self.loss, alternatives)

    def interactions(self, comp: str) -> None:
        parent = self.node_of[comp]
        for interaction in self.s.iris(comp, _sbol("hasInteraction")):
            types, _ = self.terms(interaction)
            node = self.add(
                interaction,
                f"i:{parent[2:]}/{_safe(self.label(interaction))}",
                NodeKind.PROCESS,
                {"sbol_class": "Interaction"},
            )
            self.edge(parent, node, EdgeKind.CONTAINS, {})
            for participation in self.s.iris(interaction, _sbol("hasParticipation")):
                roles = [curie(r) for r in self.s.iris(participation, _sbol("role"))]
                target = self.s.one(participation, _sbol("participant")) or self.s.one(
                    participation, _sbol("higherOrderParticipant")
                )
                if target is None or target not in self.node_of:
                    raise DesignError(f"{participation}: participant {target!r} is not mapped")
                other = self.node_of[target]
                attrs = {"sbo": roles, "participation": participation, "interaction_type": types}
                role_set = set(roles)
                if role_set & INTO:
                    self.edge(other, node, EdgeKind.FLOWS_TO, attrs)
                elif role_set & OUT_OF:
                    self.edge(node, other, EdgeKind.FLOWS_TO, attrs)
                elif role_set & REGULATORS:
                    self.edge(other, node, EdgeKind.CONTROLS, attrs)
                elif role_set & REGULATED:
                    self.edge(node, other, EdgeKind.CONTROLS, attrs)
                else:
                    self.edge(node, other, EdgeKind.DEPENDS_ON, attrs)

    def constraints(self, comp: str) -> None:
        for constraint in self.s.iris(comp, _sbol("hasConstraint")):
            subject = self.s.one(constraint, _sbol("subject"))
            obj = self.s.one(constraint, _sbol("object"))
            restriction = self.s.one(constraint, _sbol("restriction")) or ""
            if subject not in self.node_of or obj not in self.node_of:
                raise DesignError(f"{constraint}: subject or object is not a mapped feature")
            self.edge(
                self.node_of[str(subject)],
                self.node_of[str(obj)],
                EdgeKind.CONSTRAINED_BY,
                {"restriction": restriction.rsplit("#", 1)[-1], "constraint": constraint},
            )

    def alternatives(
        self, components: list[str], instantiated: set[str], chosen: list[str] | None
    ) -> list[dict[str, Any]]:
        variants: list[str] = []
        for derivation in self.s.of_type("CombinatorialDerivation"):
            for variable in self.s.iris(derivation, _sbol("hasVariableFeature")):
                variants += self.s.iris(variable, _sbol("variant"))
        if chosen:
            by_label = {self.label(c): c for c in components}
            picked = [by_label.get(c, c) for c in chosen]
            missing = [c for c, p in zip(chosen, picked, strict=True) if p not in self.node_of]
            if missing:
                raise DesignError("alternatives are not components: " + ", ".join(missing))
            basis = "declared (option alternatives)"
        elif variants:
            picked = sorted(set(v for v in variants if v in self.node_of))
            basis = "variants of the combinatorial derivations"
        else:
            picked = [
                c
                for c in components
                if c not in instantiated and self.s.all(c, _sbol("hasFeature"))
            ]
            basis = "composite components no other component instantiates"
        out = [{"label": self.label(c), "sbol": c, "node": self.node_of[c]} for c in picked]
        if len(out) >= 1:
            labels = [a["label"] for a in out]
            self.graph.add_node(
                Node(
                    "v:design",
                    NodeKind.VARIABLE,
                    self.origin,
                    {
                        "name": "design",
                        "role": Role.ACTION.value,
                        "dimensions": [len(out)],
                        "dtype": "int",
                        "domain": {"type": "categorical", "labels": labels},
                        "description": f"which design to build next ({basis})",
                    },
                )
            )
            for alt in out:
                self.edge("v:design", alt["node"], EdgeKind.MAPS_TO, {"label": alt["label"]})
        return out

    def unmapped(self) -> None:
        other_classes: dict[str, int] = defaultdict(int)
        annotations: set[str] = set()
        for subject, props in self.s.props.items():
            classes = {t[len(SBOL) :] for t in self.s.types(subject) if t.startswith(SBOL)}
            if classes and not classes & MAPPED:
                other_classes[", ".join(sorted(classes))] += 1
            for prop in props:
                if prop == RDF_TYPE or prop.startswith(GC):
                    continue
                if not prop.startswith(SBOL) or prop[len(SBOL) :] not in SBOL_PROPERTIES:
                    annotations.add(prop)
        for name, count in sorted(other_classes.items()):
            self.lose("LOSS-SBOL-UNMAPPED", f"{count} {name} object(s) not mapped", None)
        if annotations:
            self.lose(
                "LOSS-SBOL-ANNOTATION",
                "properties not mapped: " + ", ".join(sorted(annotations)),
                None,
            )

    def lose(
        self,
        code: str,
        detail: str,
        scope: str | None,
        severity: LossSeverity = LossSeverity.INFO,
    ) -> None:
        self.loss.append(LossItem(code, severity, detail, scope=scope))


def build_design(triples: list[Triple], origin: Origin, chosen: list[str] | None = None) -> Design:
    return _Builder(Store(triples), origin).build(chosen)
