"""``hed.tags``: HED annotations of a BIDS events sidecar as per-value tags (SPEC 23.10, #128).

Input is an ``events.json`` sidecar (BIDS 1.11.2: a column's ``HED`` is a
``{value: HED string}`` object for a categorical column, or one string with a
``#`` placeholder for a value column). Every HED string is checked against the
pinned HED standard schema 8.5.0 (:mod:`.hed_schema`); an invalid tag fails the
import with ``GC-HED-002`` diagnostics, one per problem.

* With a model (``model_cir``) and the trial mapping ``bids.events`` uses
  (``observation_map``), each mapped factor's variable gets ``hed_values``: one
  entry per category index (``value``, ``hed`` verbatim, ``tags`` in long form,
  ``ontology_suggestions``), and a value column's variable gets ``hed_template``.
* Without a model, each annotated column becomes an observation variable
  (categorical over the annotated values, or a one-dimensional continuous value
  for a value column) in a structural graph awaiting a generative model.

Tag paths suggest Active Inference Ontology terms (``ontology_suggestions``):
``Event/Sensory-event`` -> ``Observation``; ``Event/Agent-action`` and the
``Action`` subtree -> ``Action``. They are suggestions for review, never
``ontology_ids``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.bids import hed_schema
from gnn_connector.connectors.bids.hed_schema import HedSchema, HedSchemaError, Parsed
from gnn_connector.connectors.trials import MappingError, build_mapping, model_labels
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

SUGGESTIONS = (
    ("Event/Sensory-event", "Observation"),
    ("Event/Agent-action", "Action"),
    ("Action", "Action"),
)
TEMPORAL = ("Onset", "Offset", "Inset")
DEFINITIONS = ("Definition", "Def", "Def-expand")


def suggestions(tags: list[str]) -> list[str]:
    out = set()
    for tag in tags:
        for prefix, term in SUGGESTIONS:
            if tag == prefix or tag.startswith(prefix + "/"):
                out.add(term)
    return sorted(out)


class _Annotations:
    """The checked HED of one sidecar: per column, per value."""

    def __init__(self, schema: HedSchema, sidecar: Mapping[str, Any], name: str) -> None:
        self.schema = schema
        self.name = name
        self.categorical: dict[str, dict[str, Parsed]] = {}
        self.templates: dict[str, tuple[str, Parsed]] = {}
        self.raw: dict[str, Any] = {}
        self.diagnostics: list[Diagnostic] = []
        self.descriptions: dict[str, str] = {}
        self.levels: dict[str, dict[str, str]] = {}
        self.units: dict[str, str] = {}
        for column, spec in sidecar.items():
            if not isinstance(spec, Mapping) or "HED" not in spec:
                continue
            column = str(column)
            hed = spec["HED"]
            self.raw[column] = hed
            if isinstance(spec.get("Description"), str):
                self.descriptions[column] = spec["Description"]
            if isinstance(spec.get("Levels"), Mapping):
                self.levels[column] = {str(k): str(v) for k, v in spec["Levels"].items()}
            if isinstance(spec.get("Units"), str):
                self.units[column] = spec["Units"]
            if isinstance(hed, Mapping):
                parsed = {}
                for value, text in hed.items():
                    if not isinstance(text, str):
                        self._problem(column, f"value {value!r}: HED is a string")
                        continue
                    result = self._check(column, str(value), text)
                    if result.placeholders:
                        self._problem(column, f"value {value!r}: '#' belongs to value columns")
                    parsed[str(value)] = result
                self.categorical[column] = parsed
            elif isinstance(hed, str):
                result = self._check(column, "#", hed)
                if result.placeholders != 1:
                    self._problem(column, f"a value column's HED needs one '#' ({hed!r})")
                self.templates[column] = (hed, result)
            else:
                self._problem(column, "HED is a string or a {value: string} object")

    def _check(self, column: str, value: str, text: str) -> Parsed:
        result = hed_schema.parse(self.schema, text)
        for problem in result.problems:
            self._problem(column, f"value {value!r}: {problem}" if value != "#" else problem)
        return result

    def _problem(self, column: str, message: str) -> None:
        self.diagnostics.append(
            error("GC-HED-002", f"{column}: {message}", span=Span(file=self.name, path=column))
        )

    def parsed(self) -> list[Parsed]:
        return [p for c in self.categorical.values() for p in c.values()] + [
            p for _, p in self.templates.values()
        ]


def _entry(value: str, text: str, parsed: Parsed, description: str | None) -> dict[str, Any]:
    tags = sorted({t.long for t in parsed.tags})
    out: dict[str, Any] = {"value": value, "hed": text, "tags": tags}
    suggested = suggestions(tags)
    if suggested:
        out["ontology_suggestions"] = suggested
    if description:
        out["description"] = description
    return out


class HedTagsConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            schema = hed_schema.load()
        except HedSchemaError as exc:
            return OperationResult.unavailable("import", self.id, str(exc))
        try:
            sidecar = json.loads(src.text())
        except ValueError as exc:
            return self._fail(src, f"not JSON: {exc}")
        if not isinstance(sidecar, dict):
            return self._fail(src, "a BIDS sidecar is a JSON object")
        notes = self._version_notes(params.get("hed_version"))
        annotations = _Annotations(schema, sidecar, src.name)
        if not annotations.raw:
            return OperationResult.unsupported(
                "import", self.id, f"{src.name} has no HED annotations"
            )
        if annotations.diagnostics:
            return OperationResult(
                "import",
                self.id,
                Outcome.FAILED,
                diagnostics=[*notes, *annotations.diagnostics],
                inputs=[src.ref()],
                reasons=[f"{len(annotations.diagnostics)} invalid HED annotation(s)"],
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        origin = Origin(self.id, src.hash)
        graph = params.get("model_cir")
        try:
            if graph is not None:
                out, used = self._annotate(graph.copy(), annotations, params, loss)
            else:
                out, used = self._structural(annotations, src, origin)
        except MappingError as exc:
            return self._fail(src, str(exc), "GC-HED-003")
        self._loss(loss, annotations, used)
        out.metadata["hed"] = {
            "schema": hed_schema.summary(schema),
            "sidecar": src.name,
            "columns": sorted(annotations.raw),
        }
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=notes,
            cir=out,
            loss=loss,
            inputs=[src.ref()],
            data={
                "schema": hed_schema.summary(schema),
                "columns": len(annotations.raw),
                "tags": sum(len(p.tags) for p in annotations.parsed()),
                "annotated": used,
            },
        )
        result.diagnostics.extend(validate(out))
        return result.settle()

    def _fail(self, src: Source, reason: str, code: str = "GC-HED-001") -> OperationResult:
        return OperationResult.failed(
            "import", self.id, f"{src.name}: {reason}", [error(code, reason, span=Span(src.name))]
        )

    def _version_notes(self, declared: Any) -> list[Diagnostic]:
        if declared is None or str(declared) == hed_schema.VERSION:
            return []
        return [
            warning(
                "GC-HED-005",
                f"the dataset declares HEDVersion {declared!r}; tags were checked against "
                f"the pinned standard schema {hed_schema.VERSION}",
            )
        ]

    def _annotate(
        self,
        graph: CIRGraph,
        notes: _Annotations,
        params: Mapping[str, Any],
        loss: LossReport,
    ) -> tuple[CIRGraph, dict[str, str]]:
        declaration = params.get("observation_map")
        if not isinstance(declaration, Mapping):
            raise MappingError("with a model, observation_map says which factor each column is")
        named = {
            str(spec.get("column"))
            for role in ("observations", "actions")
            for spec in (declaration.get(role) or {}).values()
            if isinstance(spec, Mapping)
        }
        trials = declaration.get("trials")
        if isinstance(trials, Mapping):
            named.add(str(trials.get("column")))
        declared = {c: list(notes.levels.get(c) or v) for c, v in notes.categorical.items()}
        mapping = build_mapping(
            declaration,
            sorted(named | set(notes.raw)),
            labels=model_labels(graph),
            declared_levels=declared,
        )
        used: dict[str, str] = {}
        variables = {str(n.get("name")): n for n in graph.variables()}
        for item in mapping.columns:
            node = variables.get(item.factor)
            if node is None:
                raise MappingError(f"the model has no variable {item.factor!r}")
            if item.column not in notes.raw:
                continue  # mapped for bids.events, but not annotated
            used[item.column] = item.factor
            if item.column in notes.templates:
                text, parsed = notes.templates[item.column]
                node.attrs["hed_template"] = {
                    "hed": text,
                    "tags": sorted({t.long for t in parsed.tags}),
                }
                continue
            size = (node.get("domain") or {}).get("size")
            levels = item.levels or {}
            width = max([*levels.values(), -1]) + 1
            if isinstance(size, int) and size > 1:
                width = max(width, size)
            entries: list[dict[str, Any] | None] = [None] * width
            for value, parsed in notes.categorical.get(item.column, {}).items():
                index = levels.get(value)
                if index is None:
                    loss.add(
                        LossItem(
                            "LOSS-HED-VALUE-UNMAPPED",
                            LossSeverity.WARN,
                            f"{item.column}: annotated value {value!r} has no index in the mapping",
                            scope=item.column,
                        )
                    )
                    continue
                described = notes.levels.get(item.column, {}).get(value)
                entries[index] = _entry(value, notes.raw[item.column][value], parsed, described)
            node.attrs["hed_values"] = entries
            merged = sorted({s for e in entries if e for s in e.get("ontology_suggestions", [])})
            if merged:
                node.attrs["ontology_suggestions"] = merged
        return graph, used

    def _structural(
        self, notes: _Annotations, src: Source, origin: Origin
    ) -> tuple[CIRGraph, dict[str, str]]:
        graph = CIRGraph(
            metadata={
                "model_name": f"{src.name} (HED)",
                "model_kind": "structural",
                "completion_required": [
                    "a generative model: the sidecar describes observations only"
                ],
            }
        )
        used: dict[str, str] = {}
        for order, column in enumerate(sorted(notes.raw)):
            attrs: dict[str, Any] = {"name": column, "role": Role.OBSERVATION.value, "order": order}
            if column in notes.descriptions:
                attrs["description"] = notes.descriptions[column]
            if column in notes.templates:
                text, parsed = notes.templates[column]
                attrs["domain"] = {"type": "continuous", "dim": 1}
                attrs["dimensions"] = [1]
                attrs["dtype"] = "float"
                attrs["hed_template"] = {"hed": text, "tags": sorted({t.long for t in parsed.tags})}
                if column in notes.units:
                    attrs["units"] = notes.units[column]
            else:
                values = list(notes.categorical[column])
                entries = [
                    _entry(
                        v,
                        notes.raw[column][v],
                        notes.categorical[column][v],
                        notes.levels.get(column, {}).get(v),
                    )
                    for v in values
                ]
                attrs["domain"] = {"type": "categorical", "size": len(values), "labels": values}
                attrs["dimensions"] = [len(values), 1]
                attrs["dtype"] = "integer"
                attrs["hed_values"] = entries
                merged = sorted({s for e in entries for s in e.get("ontology_suggestions", [])})
                if merged:
                    attrs["ontology_suggestions"] = merged
            graph.add_node(Node(f"v:{column}", NodeKind.VARIABLE, origin, attrs))
            used[column] = column
        return graph, used

    def _loss(self, loss: LossReport, notes: _Annotations, used: dict[str, str]) -> None:
        parsed = notes.parsed()
        if any(p.groups for p in parsed):
            loss.add(
                LossItem(
                    "LOSS-HED-GROUPING",
                    LossSeverity.INFO,
                    "tag groups are flattened in tags; the verbatim hed string keeps them",
                )
            )
        kinds = {t.kind for p in parsed for t in p.tags}
        names = {t.term.rsplit("/", 1)[-1] for p in parsed for t in p.tags}
        if names & set(DEFINITIONS):
            loss.add(
                LossItem(
                    "LOSS-HED-DEFINITIONS",
                    LossSeverity.WARN,
                    "Definition/Def tags are checked as tags; definitions are not expanded",
                )
            )
        if names & set(TEMPORAL):
            loss.add(
                LossItem(
                    "LOSS-HED-TEMPORAL",
                    LossSeverity.WARN,
                    "Onset/Offset/Inset scoping across events is not modeled",
                )
            )
        if "library" in kinds:
            loss.add(
                LossItem(
                    "LOSS-HED-LIBRARY-TAG",
                    LossSeverity.WARN,
                    "library-schema tags (prefix:Tag) are kept verbatim, not checked",
                )
            )
        if "reference" in kinds:
            loss.add(
                LossItem(
                    "LOSS-HED-COLUMN-REFERENCE",
                    LossSeverity.WARN,
                    "curly-brace column references are kept verbatim, not expanded",
                )
            )
        if "extension" in kinds:
            loss.add(
                LossItem(
                    "LOSS-HED-EXTENSION",
                    LossSeverity.INFO,
                    "schema extensions carry no schema meaning and suggest no ontology term",
                )
            )
        unmapped = sorted(set(notes.raw) - set(used))
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-HED-COLUMN-UNMAPPED",
                    LossSeverity.INFO,
                    f"{len(unmapped)} annotated column(s) not mapped to a model factor",
                    scope=",".join(unmapped),
                )
            )
