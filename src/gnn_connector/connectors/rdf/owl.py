"""``owl.ontology``: OWL ontologies as a term index for annotation alignment (SPEC 24.3).

Import reads an ontology in RDF (Turtle or N-Triples in this process, RDF/XML
through the pinned rdflib in a lease) into the ontology service's index, not
into a model CIR: every named class (``owl:Class`` or ``rdfs:Class``) with its
labels (``rdfs:label``, ``skos:prefLabel``), synonyms (``skos:altLabel`` and
the OBO ``oboInOwl:has{Exact,Related,Broad,Narrow}Synonym``), named
superclasses (``rdfs:subClassOf``) and deprecation, under the ontology's IRI,
version and source hash. That is L0: the class hierarchy and its words.

With a model (``model_cir``) or explicit ``labels``, the index suggests
candidate terms for ontology labels GNN's bridge left unresolved (a node with
an ``ontology`` term and no ``ontology_ids``). A candidate carries its source
and a declared confidence: ``high`` for a label that matches exactly or after
normalization (case, separators, camelCase), ``medium`` for an exact synonym,
``low`` for a related, broad or narrow synonym. Suggestions never change the
model: resolving a label stays GNN's job (ADR 0005).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.rdf import tool
from gnn_connector.connectors.rdf.terms import OWL, RDF_TYPE, RDFS, SKOS, Term, Triple
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

OBO = "http://www.geneontology.org/formats/oboInOwl#"
IAO_DEFINITION = "http://purl.obolibrary.org/obo/IAO_0000115"
INDEX_SCHEMA = "gnn-connector/ontology-index/v1"
LABELS = (RDFS + "label", SKOS + "prefLabel")
SYNONYMS = {
    SKOS + "altLabel": "exact",
    OBO + "hasExactSynonym": "exact",
    OBO + "hasRelatedSynonym": "related",
    OBO + "hasBroadSynonym": "broad",
    OBO + "hasNarrowSynonym": "narrow",
}
CLASS_TYPES = (OWL + "Class", RDFS + "Class")
AXIOMS = (
    OWL + "equivalentClass",
    OWL + "disjointWith",
    OWL + "unionOf",
    OWL + "intersectionOf",
    OWL + "complementOf",
)
ENTITY_TYPES = {
    OWL + "ObjectProperty": "object properties",
    OWL + "DatatypeProperty": "datatype properties",
    OWL + "AnnotationProperty": "annotation properties",
    OWL + "NamedIndividual": "individuals",
}
MAX_CANDIDATES = 5
CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2}


def normalize(text: str) -> str:
    """Case, separators and camelCase folded: ``LikelihoodMatrix`` -> ``likelihood matrix``."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return " ".join(re.sub(r"[^0-9a-zA-Z]+", " ", spaced).lower().split())


@dataclass
class OntologyClass:
    iri: str
    labels: list[dict[str, str]] = field(default_factory=list)
    synonyms: list[dict[str, str]] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    deprecated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "iri": self.iri,
            "labels": sorted(self.labels, key=lambda w: (w["text"], w.get("lang", ""))),
            "synonyms": sorted(
                self.synonyms, key=lambda w: (w["scope"], w["text"], w.get("lang", ""))
            ),
            "parents": sorted(set(self.parents)),
            **({"deprecated": True} if self.deprecated else {}),
        }


@dataclass
class Index:
    ontology: dict[str, Any]
    classes: dict[str, OntologyClass]
    source: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": INDEX_SCHEMA,
            "source": self.source,
            "ontology": self.ontology,
            "classes": [self.classes[k].to_dict() for k in sorted(self.classes)],
        }

    def suggest(self, label: str, *, include_deprecated: bool = False) -> list[dict[str, Any]]:
        wanted = normalize(label)
        found: dict[str, dict[str, Any]] = {}
        for cls in self.classes.values():
            if cls.deprecated and not include_deprecated:
                continue
            best: tuple[str, str, str] | None = None
            for word in cls.labels:
                if word["text"] == label:
                    best = ("high", "exact_label", word["text"])
                    break
                if normalize(word["text"]) == wanted and best is None:
                    best = ("high", "normalized_label", word["text"])
            if best is None:
                for word in cls.synonyms:
                    if normalize(word["text"]) != wanted:
                        continue
                    level = "medium" if word["scope"] == "exact" else "low"
                    candidate = (level, f"{word['scope']}_synonym", word["text"])
                    if best is None or CONFIDENCE_ORDER[level] < CONFIDENCE_ORDER[best[0]]:
                        best = candidate
            if best is not None:
                found[cls.iri] = {
                    "iri": cls.iri,
                    "label": _preferred(cls.labels),
                    "confidence": best[0],
                    "match": best[1],
                    "matched_text": best[2],
                    "source": {
                        "ontology": self.ontology.get("iri"),
                        "version": self.ontology.get("version_iri")
                        or self.ontology.get("version_info"),
                        "hash": self.source["hash"],
                    },
                }
        ranked = sorted(found.values(), key=lambda c: (CONFIDENCE_ORDER[c["confidence"]], c["iri"]))
        return ranked[:MAX_CANDIDATES]


def _preferred(labels: list[dict[str, str]]) -> str | None:
    ordered = sorted(labels, key=lambda w: (w.get("lang", "") not in ("", "en"), w["text"]))
    return ordered[0]["text"] if ordered else None


def _word(term: Term) -> dict[str, str]:
    return {"text": term.value, **({"lang": term.lang} if term.lang else {})}


@dataclass
class Counts:
    anonymous_classes: int = 0
    restrictions: int = 0
    axioms: int = 0
    definitions: int = 0
    annotations: int = 0
    entities: dict[str, int] = field(default_factory=dict)
    imports: list[str] = field(default_factory=list)


def build_index(triples: list[Triple], source: dict[str, str]) -> tuple[Index, Counts]:
    by_subject: dict[Term, list[tuple[Term, Term]]] = {}
    for s, p, o in triples:
        by_subject.setdefault(s, []).append((p, o))
    counts = Counts()
    ontology: dict[str, Any] = {}
    classes: dict[str, OntologyClass] = {}
    for subject, pairs in by_subject.items():
        types = {o.value for p, o in pairs if p.value == RDF_TYPE and o.is_iri}
        if OWL + "Ontology" in types and subject.is_iri and not ontology:
            ontology["iri"] = subject.value
            for p, o in pairs:
                if p.value == OWL + "versionIRI" and o.is_iri:
                    ontology["version_iri"] = o.value
                elif p.value == OWL + "versionInfo" and o.is_literal:
                    ontology["version_info"] = o.value
                elif p.value == OWL + "imports" and o.is_iri:
                    counts.imports.append(o.value)
        for entity, name in ENTITY_TYPES.items():
            if entity in types:
                counts.entities[name] = counts.entities.get(name, 0) + 1
        if not types.intersection(CLASS_TYPES):
            continue
        if not subject.is_iri:
            counts.anonymous_classes += 1
            continue
        cls = classes.setdefault(subject.value, OntologyClass(subject.value))
        for p, o in pairs:
            if p.value in LABELS and o.is_literal:
                cls.labels.append(_word(o))
            elif p.value in SYNONYMS and o.is_literal:
                cls.synonyms.append({**_word(o), "scope": SYNONYMS[p.value]})
            elif p.value == RDFS + "subClassOf":
                if o.is_iri:
                    cls.parents.append(o.value)
                else:
                    counts.restrictions += 1
            elif p.value == OWL + "deprecated" and o.is_literal:
                cls.deprecated = o.value in ("true", "1")
            elif p.value in AXIOMS:
                counts.axioms += 1
            elif p.value in (SKOS + "definition", IAO_DEFINITION):
                counts.definitions += 1
            elif p.value != RDF_TYPE:
                counts.annotations += 1
    for cls in classes.values():
        cls.labels = list({(w["text"], w.get("lang", "")): w for w in cls.labels}.values())
        cls.synonyms = list(
            {(w["text"], w.get("lang", ""), w["scope"]): w for w in cls.synonyms}.values()
        )
    counts.imports.sort()
    return Index(ontology, classes, source), counts


def unresolved_labels(graph: CIRGraph) -> list[str]:
    """Ontology terms of nodes that carry no resolved identifier for them."""
    out: list[str] = []
    for node in graph.nodes.values():
        terms = node.get("ontology") or []
        ids = node.get("ontology_ids") or []
        if isinstance(terms, list) and len(ids) < len(terms):
            out.extend(str(t) for t in terms[len(ids) :])
    return sorted(set(out))


class OwlOntologyConnector(Connector):
    """Implements the directions declared in ``owl.ontology.yaml``."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Turtle needs no tool; RDF/XML reports `unavailable` itself without rdflib.
        return evaluate(self.manifest, request, missing_tools=[])

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        head = src.data[:2048].lstrip()
        if head.startswith(b"format-version:") or b"<Ontology" in head:
            syntax = "OBO flat file" if head.startswith(b"format-version:") else "OWL/XML"
            return OperationResult.unsupported(
                "import", self.id, f"{syntax} is not read; convert to RDF/XML or Turtle"
            )
        parsed = tool.read(src.name, src.data, params.get("format"))
        if parsed.outcome is not Outcome.OK:
            result = OperationResult(
                "import", self.id, parsed.outcome, reasons=[str(parsed.reason)], tools=parsed.tools
            )
            if parsed.outcome is Outcome.FAILED:
                result.diagnostics.append(error("GC-OWL-001", str(parsed.reason)))
            return result
        index, counts = build_index(parsed.triples, {"name": src.name, "hash": src.hash})
        diagnostics = []
        if not index.ontology:
            diagnostics.append(warning("GC-OWL-002", "no owl:Ontology header: version unknown"))
        if not index.classes:
            return OperationResult.failed(
                "import", self.id, "no named classes", [error("GC-OWL-003", "no named classes")]
            )
        labels = list(params.get("labels") or [])
        model: CIRGraph | None = params.get("model_cir")
        if model is not None:
            labels.extend(unresolved_labels(model))
        include = bool(params.get("include_deprecated", False))
        suggestions = {label: index.suggest(label, include_deprecated=include) for label in labels}
        artifacts = [
            Artifact("ontology.index.json", "application/json", pretty_json(index.to_dict()))
        ]
        if labels:
            artifacts.append(
                Artifact("suggestions.json", "application/json", pretty_json(suggestions))
            )
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=artifacts,
            loss=self._loss(counts),
            tools=parsed.tools,
            data={
                "ontology": index.ontology,
                "classes": len(index.classes),
                "subclass_relations": sum(len(set(c.parents)) for c in index.classes.values()),
                "deprecated": sum(1 for c in index.classes.values() if c.deprecated),
                "triples": len(parsed.triples),
                "format": parsed.format,
                **({"suggestions": suggestions} if labels else {}),
                **({"lease": parsed.lease} if parsed.lease else {}),
            },
        )
        return result.settle()

    def _loss(self, counts: Counts) -> LossReport:
        loss = LossReport(self.id, "import", self.manifest.fidelity("import") or Level.L0)

        def info(code: str, what: str, number: int) -> None:
            if number:
                loss.add(LossItem(code, LossSeverity.INFO, f"{number} {what}"))

        info("LOSS-OWL-ANONYMOUS", "anonymous class expression(s)", counts.anonymous_classes)
        info(
            "LOSS-OWL-RESTRICTION",
            "superclass restriction(s) (not named classes)",
            counts.restrictions,
        )
        info("LOSS-OWL-AXIOM", "equivalence, disjointness or Boolean axiom(s)", counts.axioms)
        info("LOSS-OWL-DEFINITION", "textual definition(s)", counts.definitions)
        info("LOSS-OWL-ANNOTATION", "other class annotation(s)", counts.annotations)
        for name, number in sorted(counts.entities.items()):
            info("LOSS-OWL-ENTITY", name, number)
        if counts.imports:
            loss.add(
                LossItem(
                    "LOSS-OWL-IMPORTS",
                    LossSeverity.WARN,
                    "owl:imports not followed (no network): " + ", ".join(counts.imports[:10]),
                )
            )
        return loss
