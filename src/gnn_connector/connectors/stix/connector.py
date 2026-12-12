"""``stix.bundle``: STIX 2.1 bundles as observations and taxonomy (SPEC 23.7, W5).

Defensive situational awareness as inference: sightings are observations of
what was sighted, observed data are observations of the observables they
reference, and STIX ``confidence`` (0-100) is the native trust of each record,
mapped to a tier by the trust profile's ``stix_confidence`` table.

* **Ingest** (sightings, observed data): every non-revoked ``sighting``
  becomes an event whose activity is the label of what it sighted (an
  indicator that ``indicates`` exactly one attack pattern stands for that
  pattern); every ``observed-data`` an event whose activity is the sorted
  types of its observables joined by ``+``. Events of one sighter
  (``where_sighted_refs``; ``stream_by: bundle`` puts all in one stream) are a
  stream, filtered exactly as ``xes.log`` filters a trace
  (:mod:`connectors.eventstream`) against a model or ``observation_labels``.
* **Import** (taxonomy): every SDO becomes a CIR node of the matching kind,
  every relationship an edge (``relationship_type`` kept), and the attack
  patterns and kill-chain phases become the values of two categorical
  factors (``technique`` and ``stage``) with the phase membership of each
  technique in ``metadata.stix``. Free text, external references and
  extensions are node attributes, not structure.

Objects are validated against the vendored OASIS STIX 2.1 schemas; invalid
objects fail the operation with diagnostics. Indicator patterns are never
evaluated. Local files only: TAXII retrieval would be a separate S1 option.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import (
    Event,
    Stream,
    filter_streams,
    ingest_result,
    model_track,
    settings_or_failure,
)
from gnn_connector.connectors.stix.bundle import (
    Bundle,
    BundleError,
    external_id,
    label_of,
    read_bundle,
)
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

CODE = "GC-STIX"
KINDS = {
    "attack-pattern": NodeKind.EVENT,
    "campaign": NodeKind.PROCESS,
    "course-of-action": NodeKind.PROCESS,
    "grouping": NodeKind.ANNOTATION,
    "identity": NodeKind.AGENT,
    "incident": NodeKind.EVENT,
    "indicator": NodeKind.CONSTRAINT,
    "infrastructure": NodeKind.RESOURCE,
    "intrusion-set": NodeKind.AGENT,
    "location": NodeKind.RESOURCE,
    "malware": NodeKind.RESOURCE,
    "malware-analysis": NodeKind.ARTIFACT,
    "note": NodeKind.ANNOTATION,
    "observed-data": NodeKind.ARTIFACT,
    "opinion": NodeKind.ANNOTATION,
    "report": NodeKind.ANNOTATION,
    "threat-actor": NodeKind.AGENT,
    "tool": NodeKind.RESOURCE,
    "vulnerability": NodeKind.RESOURCE,
}
EDGES = {
    "indicates": EdgeKind.OBSERVES,
    "mitigates": EdgeKind.CONTROLS,
    "uses": EdgeKind.DEPENDS_ON,
    "derived-from": EdgeKind.DERIVED_FROM,
    "based-on": EdgeKind.DERIVED_FROM,
    "communicates-with": EdgeKind.COMMUNICATES_WITH,
}
ATTRS = ("name", "description", "created", "modified", "confidence", "revoked")
LISTS = ("labels", "aliases", "indicator_types", "malware_types", "tool_types", "roles")


def node_id(stix_id: str) -> str:
    return f"stix:{stix_id}"


class StixBundleConnector(Connector):
    """Implements the directions declared in ``stix.bundle.yaml``."""

    # ------------------------------------------------------------------ ingest
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, CODE, params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "stix_confidence"))
        settings.native = str(params.get("native_trust", "unknown"))
        try:
            bundle = read_bundle(src.data, src.name, code=CODE)
        except BundleError as exc:
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        chosen = model_track(self.id, params, "stix")
        if isinstance(chosen, OperationResult):
            return chosen
        label_by = str(params.get("label_by", "name"))
        by_bundle = params.get("stream_by", "sighter") == "bundle"
        grouped: dict[str, list[tuple[str, str, Event]]] = {}
        diagnostics: list[Diagnostic] = list(bundle.problems)
        counted = Counter[str]()
        for obj in bundle.of_type("sighting", "observed-data"):
            span = Span(file=src.name, path=obj["id"])
            if obj.get("revoked"):
                counted["revoked"] += 1
                continue
            made = self._event(bundle, obj, label_by, diagnostics, span)
            if made is None:
                continue
            key, stamp, event = made
            if int(obj.get("count", 1) or 0) > 1:
                counted["counts"] += 1
            grouped.setdefault("bundle" if by_bundle else key, []).append((stamp, obj["id"], event))
        streams = []
        for key, items in sorted(grouped.items()):
            events = [e for _, _, e in sorted(items, key=lambda i: (i[0], i[1]))]
            streams.append(
                Stream(key, events, chosen, f"stix:{src.hash}:{key}", {"objects": len(events)})
            )
        filtered = filter_streams(settings, streams, src.name)
        filtered.diagnostics[:0] = diagnostics
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            {
                "bundle": bundle.bundle_id,
                "objects": len(bundle.objects),
                "sightings": len(bundle.of_type("sighting")),
                "observed_data": len(bundle.of_type("observed-data")),
                "label_by": label_by,
            },
            self._ingest_loss(bundle, counted),
            summaries_name="streams.json",
        )

    def _event(
        self,
        bundle: Bundle,
        obj: dict[str, Any],
        label_by: str,
        diagnostics: list[Diagnostic],
        span: Span,
    ) -> tuple[str, str, Event] | None:
        if obj["type"] == "sighting":
            target = bundle.objects.get(str(obj.get("sighting_of_ref")))
            if target is None:
                diagnostics.append(
                    warning(
                        f"{CODE}-003",
                        f"sighting_of_ref {obj.get('sighting_of_ref')} is not in the bundle",
                        span=span,
                    )
                )
                return None
            activity = self._sighted_label(bundle, target, label_by)
            stamp = str(obj.get("first_seen") or obj["created"])
            key = ",".join(sorted(obj.get("where_sighted_refs") or [])) or "unspecified"
            raw = {
                "object": obj["id"],
                "sighting_of": target["id"],
                **({"count": obj["count"]} if "count" in obj else {}),
                **({"confidence": obj["confidence"]} if "confidence" in obj else {}),
            }
        else:
            refs = obj.get("object_refs") or []
            types = sorted({str(bundle.objects[r]["type"]) for r in refs if r in bundle.objects})
            if not types:
                diagnostics.append(
                    warning(
                        f"{CODE}-003", "observed-data references no object in the bundle", span=span
                    )
                )
                return None
            activity = "+".join(types)
            stamp = str(obj.get("first_observed") or obj["created"])
            key = str(obj.get("created_by_ref") or "unspecified")
            raw = {
                "object": obj["id"],
                "observables": len(refs),
                "number_observed": obj.get("number_observed"),
                **({"confidence": obj["confidence"]} if "confidence" in obj else {}),
            }
        confidence = obj.get("confidence")
        native = (
            confidence if isinstance(confidence, int) and not isinstance(confidence, bool) else None
        )
        return key, stamp, Event(activity, stamp, obj, raw, native)

    @staticmethod
    def _sighted_label(bundle: Bundle, target: dict[str, Any], label_by: str) -> str:
        if target["type"] == "indicator":
            patterns = {
                r["target_ref"]
                for r in bundle.relationships(target["id"], "indicates")
                if str(r.get("target_ref", "")).startswith("attack-pattern--")
                and r.get("target_ref") in bundle.objects
            }
            if len(patterns) == 1:
                return label_of(bundle.objects[patterns.pop()], label_by)
        return label_of(target, label_by)

    def _ingest_loss(self, bundle: Bundle, counted: Counter[str]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        unused = Counter(
            o["type"]
            for o in bundle.objects.values()
            if o["type"] not in ("sighting", "observed-data")
        )
        if unused:
            loss.add(
                LossItem(
                    "LOSS-STIX-NOT-OBSERVED",
                    LossSeverity.INFO,
                    "objects that are not observations (import them as taxonomy): "
                    + ", ".join(f"{n} {t}" for t, n in sorted(unused.items())),
                )
            )
        if bundle.of_type("indicator"):
            loss.add(
                LossItem("LOSS-STIX-PATTERN", LossSeverity.INFO, "indicator patterns not evaluated")
            )
        if counted["counts"]:
            loss.add(
                LossItem(
                    "LOSS-STIX-COUNT",
                    LossSeverity.INFO,
                    f"{counted['counts']} sighting(s) with count > 1 observed once (count in raw)",
                )
            )
        self._common_loss(bundle, counted, loss)
        return loss

    @staticmethod
    def _common_loss(bundle: Bundle, counted: Counter[str], loss: LossReport) -> None:
        if counted["revoked"]:
            loss.add(
                LossItem(
                    "LOSS-STIX-REVOKED",
                    LossSeverity.INFO,
                    f"{counted['revoked']} revoked object(s)",
                )
            )
        if bundle.custom:
            loss.add(
                LossItem(
                    "LOSS-STIX-CUSTOM",
                    LossSeverity.INFO,
                    "custom objects not read: "
                    + ", ".join(f"{n} {t}" for t, n in sorted(bundle.custom.items())),
                )
            )
        if bundle.superseded:
            loss.add(
                LossItem(
                    "LOSS-STIX-VERSIONS",
                    LossSeverity.INFO,
                    f"{bundle.superseded} older object version(s) dropped (latest modified kept)",
                )
            )

    # ------------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            bundle = read_bundle(src.data, src.name, code=CODE)
        except BundleError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        label_by = str(params.get("label_by", "name"))
        origin = Origin(self.id, src.hash)
        graph = CIRGraph()
        counted = Counter[str]()
        order = 0
        for obj in bundle.objects.values():
            kind = KINDS.get(obj["type"])
            if kind is None:
                continue
            if obj.get("revoked"):
                counted["revoked"] += 1
                continue
            graph.add_node(Node(node_id(obj["id"]), kind, origin, self._attrs(obj, order)))
            order += 1
        dangling = 0
        for rel in bundle.of_type("relationship"):
            source, target = (
                node_id(str(rel.get("source_ref"))),
                node_id(str(rel.get("target_ref"))),
            )
            if source not in graph.nodes or target not in graph.nodes or rel.get("revoked"):
                dangling += 1
                continue
            rel_type = str(rel.get("relationship_type"))
            attrs: dict[str, Any] = {"relationship_type": rel_type, "stix_id": rel["id"]}
            for key in ("description", "confidence", "start_time", "stop_time"):
                if key in rel:
                    attrs[key] = rel[key]
            graph.add_edge(
                Edge(source, target, EDGES.get(rel_type, EdgeKind.MAPS_TO), origin, attrs)
            )
        chain = params.get("kill_chain_name")
        membership, phases = self._membership(bundle, label_by, chain)
        phase_order = params.get("phase_order")
        if phase_order:
            unknown = sorted(set(phases) - set(phase_order))
            if unknown:
                return OperationResult.failed(
                    "import", self.id, f"phases not in phase_order: {unknown}"
                )
            phases = [str(p) for p in phase_order]
        else:
            phases = sorted(phases)
        techniques = sorted(membership)
        for name, labels, description in (
            ("technique", techniques, "attack patterns of the bundle"),
            ("stage", phases, f"kill-chain phases ({chain or 'every kill chain'})"),
        ):
            if labels:
                graph.add_node(
                    Node(
                        f"v:{name}",
                        NodeKind.VARIABLE,
                        origin,
                        {
                            "name": name,
                            "role": Role.HIDDEN_STATE.value,
                            "dtype": "integer",
                            "dimensions": [len(labels), 1],
                            "domain": {
                                "type": "categorical",
                                "size": len(labels),
                                "labels": labels,
                            },
                            "description": description,
                            "order": order,
                        },
                    )
                )
                order += 1
        graph.metadata = {
            "model_kind": "discrete",
            "model_kinds": ["factored", "structural"],
            "stix": {
                "bundle": bundle.bundle_id,
                "membership": {t: sorted(p) for t, p in sorted(membership.items())},
                "label_by": label_by,
                **({"kill_chain_name": chain} if chain else {}),
            },
            "completion_required": [
                "technique, stage: priors and dynamics (the bundle is a taxonomy)"
            ],
        }
        diagnostics = list(bundle.problems) + validate(graph)
        loss = LossReport(self.id, "import", self.manifest.fidelity("import") or Level.L1)
        if dangling:
            loss.add(
                LossItem(
                    "LOSS-STIX-DANGLING",
                    LossSeverity.WARN,
                    f"{dangling} relationship(s) to objects not in the bundle or not imported",
                )
            )
        sightings = len(bundle.of_type("sighting", "observed-data"))
        if sightings:
            loss.add(
                LossItem(
                    "LOSS-STIX-OBSERVATIONS",
                    LossSeverity.INFO,
                    f"{sightings} sighting(s)/observed data not in the taxonomy (ingest them)",
                )
            )
        skipped = set(KINDS) | {"relationship", "sighting", "observed-data"}
        observables = sum(
            1
            for o in bundle.objects.values()
            if o["type"] not in skipped and o["type"] not in bundle.custom
        )
        if observables:
            loss.add(
                LossItem(
                    "LOSS-STIX-OBSERVABLES",
                    LossSeverity.INFO,
                    f"{observables} observable, marking or language object(s) not imported",
                )
            )
        if any(o.get("extensions") for o in bundle.objects.values()):
            loss.add(
                LossItem(
                    "LOSS-STIX-EXTENSIONS",
                    LossSeverity.INFO,
                    "extension properties kept as node metadata only",
                    recoverable_via="metadata.stix",
                )
            )
        self._common_loss(bundle, counted, loss)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={
                "objects": len(bundle.objects),
                "nodes": len(graph.nodes),
                "relationships": len(graph.edges),
                "techniques": len(techniques),
                "stages": len(phases),
            },
        )
        return result.settle()

    @staticmethod
    def _attrs(obj: dict[str, Any], order: int) -> dict[str, Any]:
        attrs: dict[str, Any] = {"stix_type": obj["type"], "stix_id": obj["id"], "order": order}
        for key in ATTRS:
            if key in obj:
                attrs[key] = obj[key]
        for key in LISTS:
            if obj.get(key):
                attrs["stix_labels" if key == "labels" else key] = list(obj[key])
        ref = external_id(obj)
        if ref:
            attrs["external_id"] = ref
        if obj.get("kill_chain_phases"):
            attrs["kill_chain_phases"] = [
                f"{p.get('kill_chain_name')}:{p.get('phase_name')}"
                for p in obj["kill_chain_phases"]
            ]
        extra = {
            k: obj[k]
            for k in ("extensions", "object_marking_refs", "external_references")
            if k in obj
        }
        if extra:
            attrs["metadata"] = {"stix": extra}
        return attrs

    @staticmethod
    def _membership(
        bundle: Bundle, label_by: str, chain: Any
    ) -> tuple[dict[str, set[str]], list[str]]:
        membership: dict[str, set[str]] = {}
        phases: list[str] = []
        for pattern in bundle.of_type("attack-pattern"):
            if pattern.get("revoked"):
                continue
            label = label_of(pattern, label_by)
            entry = membership.setdefault(label, set())
            for phase in pattern.get("kill_chain_phases") or []:
                if chain and phase.get("kill_chain_name") != chain:
                    continue
                name = str(phase.get("phase_name"))
                entry.add(name)
                if name not in phases:
                    phases.append(name)
        return membership, phases
