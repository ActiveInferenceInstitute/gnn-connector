"""``sysml.v2.api``: recorded Systems Modeling API responses (element JSON) as CIR (import).

The Systems Modeling API and Services (``GET /projects/{p}/commits/{c}/elements``)
returns a project's elements as a JSON array; each element has ``@id``,
``@type`` and the metamodel properties of the API's JSON schemas
(``conf/json/schema/metamodel/*.json``, metamodel ``20250201``), references
being ``{"@id": ...}``. This reader takes such a *recorded* response (it never
contacts a server) and fills the same :class:`SysmlModel` as the textual
reader, so both map to CIR through :func:`connectors.sysml.model.to_cir`:

* ``Package``/``LibraryPackage``; ``PartDefinition``/``PartUsage``
  (``partDefinition``, owner parts); ``AttributeDefinition`` (signals, in
  response order); ``EnumerationDefinition`` (``enumeratedValue``);
  ``AttributeUsage`` of parts (``attributeDefinition``); ``PortUsage``;
  ``ExhibitStateUsage`` (``exhibitedState``/``stateDefinition``);
* ``StateDefinition``/``StateUsage`` trees (``owner``), ``isParallel``,
  ``entryAction``/``doAction``/``exitAction``; ``TransitionUsage``
  (``source``, ``target``, ``triggerAction`` -> ``AcceptActionUsage``
  ``payloadParameter`` -> its type, ``guardExpression``, ``effectAction``);
  the initial state from the ``SuccessionAsUsage`` whose ``sourceFeature`` is
  the entry action (``targetFeature``).

Attribute values and connector ends (which reference chained features) are
not resolved from element JSON and are reported.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.graph import Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sysml.model import (
    Attribute,
    Part,
    StateMachine,
    StateNode,
    SysmlModel,
    Transition,
    to_cir,
)
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

MAX_BYTES = 64 * 1024 * 1024
MAX_ELEMENTS = 200_000
STATE_TYPES = ("StateDefinition", "StateUsage")
PART_TYPES = ("PartDefinition", "PartUsage")
DROPPED_TYPES = {
    "CalculationDefinition": "LOSS-SYSML-CALC", "CalculationUsage": "LOSS-SYSML-CALC",
    "ConstraintDefinition": "LOSS-SYSML-CONSTRAINT", "ConstraintUsage": "LOSS-SYSML-CONSTRAINT",
    "RequirementDefinition": "LOSS-SYSML-CONSTRAINT", "RequirementUsage": "LOSS-SYSML-CONSTRAINT",
    "ActionDefinition": "LOSS-SYSML-ACTION",
    "ConnectionUsage": "LOSS-SYSML-CONNECTION", "InterfaceUsage": "LOSS-SYSML-CONNECTION",
}  # fmt: skip


class ApiError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _ref(value: Any) -> str | None:
    return str(value["@id"]) if isinstance(value, Mapping) and "@id" in value else None


def _refs(value: Any) -> list[str]:
    if isinstance(value, list):
        return [r for r in (_ref(v) for v in value) if r is not None]
    single = _ref(value)
    return [single] if single else []


class ApiReader:
    def __init__(self, elements: list[Mapping[str, Any]], name: str) -> None:
        self.elements = elements
        self.by_id: dict[str, Mapping[str, Any]] = {}
        for element in elements:
            ident = element.get("@id")
            if not isinstance(ident, str) or not isinstance(element.get("@type"), str):
                raise ApiError("GC-SYSAPI-002", "an element without @id or @type")
            if ident in self.by_id:
                raise ApiError("GC-SYSAPI-002", f"element {ident} appears twice")
            self.by_id[ident] = element
        self.model = SysmlModel(name)
        self.children: dict[str, list[str]] = {}
        for element in elements:
            owner = _ref(element.get("owner"))
            if owner is not None:
                self.children.setdefault(owner, []).append(str(element["@id"]))

    def name(self, ident: str | None) -> str | None:
        element = self.by_id.get(ident or "")
        if element is None:
            return None
        value = element.get("declaredName") or element.get("name")
        return str(value) if value else None

    def type_of(self, element: Mapping[str, Any], *keys: str) -> str | None:
        for key in (*keys, "definition", "type"):
            for ref in _refs(element.get(key)):
                found = self.name(ref)
                if found:
                    return found
        return None

    def kind(self, ident: str | None) -> str | None:
        element = self.by_id.get(ident or "")
        return str(element["@type"]) if element is not None else None

    def owned(self, ident: str, *types: str) -> list[Mapping[str, Any]]:
        return [
            self.by_id[c]
            for c in self.children.get(ident, [])
            if not types or self.by_id[c]["@type"] in types
        ]

    def read(self) -> SysmlModel:
        model = self.model
        for element in self.elements:
            kind = str(element["@type"])
            ident = str(element["@id"])
            label = self.name(ident) or ident
            owner = _ref(element.get("owner"))
            if kind in ("Package", "LibraryPackage"):
                model.packages.append(str(element.get("qualifiedName") or label))
            elif kind == "AttributeDefinition":
                model.signals.append(label)
            elif kind == "EnumerationDefinition":
                values = [self.name(v) for v in _refs(element.get("enumeratedValue"))]
                model.enums[label] = [v for v in values if v]
            elif kind in PART_TYPES:
                parent = owner if self.kind(owner) in PART_TYPES else None
                model.parts.append(
                    Part(
                        name=label,
                        qualified=str(element.get("qualifiedName") or label),
                        kind="def" if kind == "PartDefinition" else "usage",
                        type=self.type_of(element, "partDefinition")
                        if kind == "PartUsage"
                        else None,
                        parent=str(self.by_id[parent].get("qualifiedName") or self.name(parent))
                        if parent
                        else None,
                    )
                )
            elif kind in STATE_TYPES and self.kind(owner) not in STATE_TYPES:
                root = self.state(ident)
                model.machines.append(
                    StateMachine(
                        label,
                        str(element.get("qualifiedName") or label),
                        "def" if kind == "StateDefinition" else "usage",
                        root,
                    )
                )
            elif kind in DROPPED_TYPES:
                model.drop(DROPPED_TYPES[kind], f"{label} ({kind})")
                if kind == "ActionDefinition":
                    model.actions.append(label)
        parts = {p.qualified: p for p in model.parts}
        for element in self.elements:
            kind = str(element["@type"])
            owner = _ref(element.get("owner"))
            if self.kind(owner) not in PART_TYPES:
                continue
            part = parts.get(str(self.by_id[str(owner)].get("qualifiedName") or self.name(owner)))
            if part is None:
                continue
            label = self.name(str(element["@id"])) or str(element["@id"])
            if kind == "AttributeUsage":
                if any(
                    self.kind(r) == "FeatureValue" for r in _refs(element.get("ownedRelationship"))
                ):
                    model.drop(
                        "LOSS-SYSML-ATTRIBUTE", f"{part.qualified}::{label} (value not read)"
                    )
                direction = element.get("direction")
                part.attributes.append(
                    Attribute(
                        label,
                        self.type_of(element, "attributeDefinition"),
                        direction=direction if isinstance(direction, str) else None,
                    )
                )
            elif kind == "PortUsage":
                part.ports.append({"name": label, "type": self.type_of(element, "portDefinition")})
            elif kind == "ExhibitStateUsage":
                target = _ref(element.get("exhibitedState"))
                typ = self.name(target) if target else self.type_of(element, "stateDefinition")
                part.exhibits.append((label, typ))
        return model

    def state(self, ident: str, root: str | None = None) -> StateNode:
        root = root or ident
        element = self.by_id[ident]
        node = StateNode(self.name(ident) or ident, parallel=bool(element.get("isParallel")))
        for key in ("entryAction", "doAction", "exitAction"):
            action = _ref(element.get(key))
            if action is None:
                continue
            if key == "entryAction" and not self.name(action) and not self.owned(action):
                continue  # ``entry;``: an empty entry action, the start of entry transitions
            node.behaviours.append(key.removesuffix("Action"))
        entry = _ref(element.get("entryAction"))
        for child in self.owned(ident):
            child_id = str(child["@id"])
            if child["@type"] == "StateUsage":
                node.children.append(self.state(child_id, root))
            elif child["@type"] == "TransitionUsage":
                node.transitions.append(self.transition(child, root))
            elif (
                child["@type"] == "SuccessionAsUsage"
                and entry is not None
                and _ref(child.get("sourceFeature")) == entry
            ):
                node.entry.extend(self.path(t, root) for t in _refs(child.get("targetFeature")))
        return node

    def path(self, ident: str, root: str) -> tuple[str, ...]:
        """The state's names below the machine ``root``."""
        names: list[str] = []
        current: str | None = ident
        while current is not None and current != root and self.kind(current) == "StateUsage":
            names.append(self.name(current) or current)
            current = _ref(self.by_id[current].get("owner"))
        return tuple(reversed(names))

    def transition(self, element: Mapping[str, Any], root: str) -> Transition:
        source, target = _ref(element.get("source")), _ref(element.get("target"))
        if source is None or target is None:
            raise ApiError("GC-SYSAPI-002", f"transition {element['@id']} without source or target")
        trigger = None
        for accept in _refs(element.get("triggerAction")):
            accepted = self.by_id.get(accept, {})
            payload = _ref(accepted.get("payloadParameter"))
            if payload:
                trigger = self.type_of(self.by_id.get(payload, {})) or self.name(payload)
        return Transition(
            source=self.path(source, root) if source in self.by_id else (source,),
            target=self.path(target, root) if target in self.by_id else (target,),
            trigger=trigger,
            guard="<guard expression>" if _refs(element.get("guardExpression")) else None,
            effect="<effect action>" if _refs(element.get("effectAction")) else None,
            name=self.name(str(element["@id"])),
        )


def read_elements(data: bytes, name: str) -> SysmlModel:
    if len(data) > MAX_BYTES:
        raise ApiError("GC-SYSAPI-001", f"response over {MAX_BYTES} bytes (GC-PRF-001)")
    try:
        elements = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ApiError("GC-SYSAPI-001", f"not JSON: {exc}") from None
    if not isinstance(elements, list) or not all(isinstance(e, Mapping) for e in elements):
        raise ApiError("GC-SYSAPI-002", "an elements response is a JSON array of elements")
    if len(elements) > MAX_ELEMENTS:
        raise ApiError("GC-SYSAPI-001", f"more than {MAX_ELEMENTS} elements (GC-PRF-001)")
    model = ApiReader(elements, name).read()
    if model.packages:
        model.name = model.packages[0]
    return model


class SysmlApiConnector(Connector):
    """Import of recorded SysML v2 API element responses (``sysml.v2.api.yaml``)."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            model = read_elements(src.data, src.name)
        except ApiError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        if not model.parts and not any(m.root.children for m in model.machines):
            return OperationResult.unsupported(
                "import", self.id, "no part or state machine with states"
            )
        try:
            graph, items, data = to_cir(
                model, Origin(self.id, src.hash), self.id, params.get("state_machine")
            )
        except KeyError as exc:
            message = str(exc.args[0])
            return OperationResult.failed(
                "import", self.id, message, [error("GC-SYSML-003", message)]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"), items)
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], cir=graph, loss=loss, data=data
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()
