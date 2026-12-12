"""``msdl.scenario``: MSDL scenario initialization as factored priors (SPEC 23.8, W6).

The Military Scenario Definition Language (SISO-STD-007-2008) initializes a
simulation exercise: force sides, units and equipment with their command
relations, positions and states. Import reads the subset audited in
``docs/audits/msdl.scenario.md`` (simulation exercises only):

* force sides and units become ``Agent`` nodes (``msdl:<ObjectHandle>``) with
  name, symbol identifier, echelon and allegiance; command relations
  (``CommandingSuperiorHandle``) and force-side membership become
  ``contains`` edges, side associations (``FR``, ``HO``, ...) ``communicates_with``
  edges; equipment items are ``Resource`` nodes held by their unit;
* initial states become priors ``D``: with a declared spatial ``index``, each
  located unit (``GDC`` latitude/longitude) gets a position factor over the
  index's cells, its ``D`` one-hot at the initial cell; each unit with a
  ``CombatEffectiveness`` gets an effectiveness factor over the MSDL levels
  (``GREEN``, ``AMBER``, ``RED``, ``BLACK``, ``WHITE``) with a one-hot ``D``.
  Dynamics are left to complete.

XML is parsed with DTDs and entities forbidden (:mod:`connectors.xmlsafe`).
"""

from __future__ import annotations

import re
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.spatial import SpatialError, index_from_declaration, index_hash

CODE = "GC-MSDL"
EFFECTIVENESS = ("GREEN", "AMBER", "RED", "BLACK", "WHITE")
MAX_UNITS = 50_000


def _text(element: Element | None, *path: str) -> str | None:
    node = element
    for name in path:
        if node is None:
            return None
        node = xmlsafe.child(node, name)
    if node is None:
        return None
    text = (node.text or "").strip()
    return text or None


def _name(text: str, used: set[str]) -> str:
    base = re.sub(r"\W+", "_", text).strip("_") or "unit"
    if base[0].isdigit():
        base = f"u_{base}"
    name, index = base, 2
    while name in used:
        name, index = f"{base}_{index}", index + 1
    used.add(name)
    return name


class MsdlScenarioConnector(Connector):
    """Implements the directions declared in ``msdl.scenario.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            root = xmlsafe.parse(src.data)
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        if xmlsafe.local(root.tag) != "MilitaryScenario":
            reason = f"root element {xmlsafe.local(root.tag)!r} is not MilitaryScenario"
            return OperationResult.failed("import", self.id, reason, [error(f"{CODE}-001", reason)])
        try:
            index = index_from_declaration(params["index"]) if params.get("index") else None
        except (SpatialError, TypeError, AttributeError) as exc:
            return OperationResult.failed("import", self.id, f"declaration: {exc}")
        origin = Origin(self.id, src.hash)
        graph = CIRGraph()
        diagnostics: list[Diagnostic] = []
        counts: dict[str, int] = {}

        def count(key: str, n: int = 1) -> None:
            counts[key] = counts.get(key, 0) + n

        order = [0]

        def add(node: Node) -> None:
            node.attrs.setdefault("order", order[0])
            order[0] += 1
            graph.add_node(node)

        sides = root.find("./{*}ForceSides")
        for side in xmlsafe.children(sides, "ForceSide") if sides is not None else []:
            handle = _text(side, "ObjectHandle")
            if not handle:
                diagnostics.append(error(f"{CODE}-002", "force side without ObjectHandle"))
                continue
            attrs: dict[str, Any] = {
                "name": _text(side, "ForceSideName") or handle,
                "msdl_type": "ForceSide",
                "handle": handle,
            }
            allegiance = _text(side, "AllegianceHandle")
            if allegiance and allegiance != handle:
                attrs["allegiance"] = allegiance
            add(Node(f"msdl:{handle}", NodeKind.AGENT, origin, attrs))
        units = root.findall("./{*}Organizations/{*}Units/{*}Unit")
        items = root.findall("./{*}Organizations/{*}Equipment/{*}EquipmentItem")
        if len(units) + len(items) > MAX_UNITS:
            reason = f"more than {MAX_UNITS} units and equipment items (GC-PRF-001)"
            return OperationResult.failed("import", self.id, reason)
        located: list[tuple[str, str, float, float]] = []  # (node id, name, lat, lon)
        effectiveness: list[tuple[str, str, str]] = []  # (node id, name, level)
        used: set[str] = set()
        relations: list[tuple[str, Element]] = []
        for element, kind in [(u, "Unit") for u in units] + [(e, "EquipmentItem") for e in items]:
            handle = _text(element, "ObjectHandle")
            span = Span(file=src.name, path=f"{kind}/{handle}")
            if not handle:
                diagnostics.append(error(f"{CODE}-002", f"{kind} without ObjectHandle", span=span))
                continue
            node_id = f"msdl:{handle}"
            if node_id in graph.nodes:
                diagnostics.append(
                    error(f"{CODE}-002", f"duplicate ObjectHandle {handle}", span=span)
                )
                continue
            name = _text(element, "Name") or handle
            modifiers = xmlsafe.child(element, "UnitSymbolModifiers")
            if modifiers is None:
                modifiers = xmlsafe.child(element, "EquipmentSymbolModifiers")
            attrs = {"name": name, "msdl_type": kind, "handle": handle}
            symbol = _text(element, "SymbolIdentifier")
            if symbol:
                attrs["symbol"] = symbol
            for key in ("Echelon", "EquipmentType", "Quantity", "UniqueDesignation"):
                value = _text(modifiers, key)
                if value:
                    attrs[key.lower() if key != "EquipmentType" else "equipment_type"] = value
            level = _text(modifiers, "CombatEffectiveness")
            node_kind = NodeKind.AGENT if kind == "Unit" else NodeKind.RESOURCE
            add(Node(node_id, node_kind, origin, attrs))
            if level:
                if level in EFFECTIVENESS:
                    effectiveness.append((node_id, name, level))
                else:
                    diagnostics.append(
                        warning(
                            f"{CODE}-003",
                            f"CombatEffectiveness {level!r} is not an MSDL level",
                            span=span,
                        )
                    )
            position = self._position(element, diagnostics, span, count)
            if position is not None:
                located.append((node_id, name, *position))
            relations.append((node_id, element))
            for extra in ("Model", "Disposition/DirectionOfMovement", "Disposition/Speed"):
                if element.find("./{*}" + extra.replace("/", "/{*}")) is not None:
                    count("details")
        for node_id, element in relations:
            self._relations(graph, node_id, element, origin, diagnostics, count)
        for side in xmlsafe.children(sides, "ForceSide") if sides is not None else []:
            handle = _text(side, "ObjectHandle")
            for assoc in side.findall("./{*}Associations/{*}Association"):
                other = _text(assoc, "AffiliateHandle")
                if handle and other and f"msdl:{other}" in graph.nodes:
                    graph.add_edge(
                        Edge(
                            f"msdl:{handle}",
                            f"msdl:{other}",
                            EdgeKind.COMMUNICATES_WITH,
                            origin,
                            {"relationship": _text(assoc, "Relationship") or "unknown"},
                        )
                    )
        if not any(n.kind is NodeKind.AGENT for n in graph.nodes.values()):
            return OperationResult.failed(
                "import", self.id, "no force sides or units", [error(f"{CODE}-002", "no units")]
            )
        priors = self._priors(
            graph, origin, index, located, effectiveness, used, diagnostics, order
        )
        if located and index is None:
            count("unindexed", len(located))
        scenario = xmlsafe.child(root, "ScenarioID")
        graph.metadata = {
            "model_kind": "discrete",
            "model_kinds": ["factored", "multi_agent"],
            "msdl": {
                "scenario": _text(scenario, "name"),
                "version": _text(scenario, "version"),
                "msdl_version": _text(root, "Options", "MSDLVersion"),
                "scenario_time": _text(root, "Environment", "ScenarioTime"),
                **(
                    {"index": {"declaration": index.declaration(), "hash": index_hash(index)}}
                    if index is not None
                    else {}
                ),
            },
            "completion_required": [
                "dynamics (B) of every position and effectiveness factor",
                "observation models (A) and preferences (C)",
            ],
        }
        loss = self._loss(root, counts)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics + validate(graph),
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={
                "force_sides": sum(
                    1 for n in graph.nodes.values() if n.get("msdl_type") == "ForceSide"
                ),
                "units": sum(1 for n in graph.nodes.values() if n.get("msdl_type") == "Unit"),
                "equipment": sum(
                    1 for n in graph.nodes.values() if n.get("msdl_type") == "EquipmentItem"
                ),
                "priors": priors,
            },
        )
        return result.settle()

    @staticmethod
    def _position(
        element: Element, diagnostics: list[Diagnostic], span: Span, count: Any
    ) -> tuple[float, float] | None:
        location = element.find("./{*}Disposition/{*}Location")
        if location is None:
            return None
        choice = _text(location, "CoordinateChoice")
        if choice != "GDC":
            count("coordinates")
            return None
        gdc = location.find("./{*}CoordinateData/{*}GDC")
        try:
            lat = float(_text(gdc, "Latitude") or "nan")
            lon = float(_text(gdc, "Longitude") or "nan")
        except ValueError:
            lat = lon = float("nan")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            diagnostics.append(
                error(f"{CODE}-004", "GDC latitude/longitude missing or out of range", span=span)
            )
            return None
        if _text(gdc, "ElevationAGL"):
            count("elevation")
        return lat, lon

    @staticmethod
    def _relations(
        graph: CIRGraph,
        node_id: str,
        element: Element,
        origin: Origin,
        diagnostics: list[Diagnostic],
        count: Any,
    ) -> None:
        relation = element.find("./{*}Relations/{*}ForceRelation")
        superior: str | None = None
        attrs: dict[str, Any] = {}
        if relation is not None:
            choice = _text(relation, "ForceRelationChoice")
            if choice == "FORCE_SIDE":
                superior = _text(relation, "ForceRelationData", "ForceSideHandle")
                attrs["relation"] = "force_side"
            elif choice == "UNIT":
                command = relation.find("./{*}ForceRelationData/{*}CommandRelation")
                superior = _text(command, "CommandingSuperiorHandle")
                attrs["relation"] = "command"
                attrs["command_relationship"] = (
                    _text(command, "CommandRelationshipType") or "unknown"
                )
        else:
            organic = _text(element, "Relations", "OrganicSuperiorHandle")
            holder = element.find("./{*}Relations/{*}HoldingOrganization/{*}OwnerData")
            owner = None
            if holder is not None:
                owner = _text(holder, "UnitOwnerHandle") or _text(holder, "ForceOwnerHandle")
            superior = owner or organic
            if superior:
                attrs["relation"] = "holding" if owner else "organic"
        if superior is None:
            return
        source = f"msdl:{superior}"
        if source not in graph.nodes:
            diagnostics.append(
                warning(f"{CODE}-005", f"{node_id}: superior {superior} is not in the scenario")
            )
            count("dangling")
            return
        graph.add_edge(Edge(source, node_id, EdgeKind.CONTAINS, origin, attrs))

    @staticmethod
    def _priors(
        graph: CIRGraph,
        origin: Origin,
        index: Any,
        located: list[tuple[str, str, float, float]],
        effectiveness: list[tuple[str, str, str]],
        used: set[str],
        diagnostics: list[Diagnostic],
        order: list[int],
    ) -> int:
        made = 0

        def factor(owner: str, name: str, labels: list[str], state: int, description: str) -> None:
            nonlocal made
            n = len(labels)
            graph.add_node(
                Node(
                    f"v:{name}",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": name,
                        "role": Role.HIDDEN_STATE.value,
                        "dtype": "integer",
                        "dimensions": [n, 1],
                        "domain": {"type": "categorical", "size": n, "labels": labels},
                        "description": description,
                        "order": order[0],
                    },
                )
            )
            graph.add_node(
                Node(
                    f"d:D_{name}",
                    NodeKind.DISTRIBUTION,
                    origin,
                    {
                        "name": f"D_{name}",
                        "family": "D",
                        "normalization": "sum",
                        "shape": [n],
                        "values": [1.0 if i == state else 0.0 for i in range(n)],
                        "description": f"initial state of {name} from the scenario",
                        "order": order[0] + 1,
                    },
                )
            )
            order[0] += 2
            connection = len([e for e in graph.edges if e.kind is EdgeKind.DEPENDS_ON])
            graph.add_edge(
                Edge(
                    f"d:D_{name}",
                    f"v:{name}",
                    EdgeKind.DEPENDS_ON,
                    origin,
                    {
                        "gnn_op": ">",
                        "directed": True,
                        "connection": connection,
                        "group_sources": [f"D_{name}"],
                        "group_targets": [name],
                        "position": 0,
                    },
                )
            )
            graph.add_edge(
                Edge(owner, f"v:{name}", EdgeKind.CONTAINS, origin, {"relation": "state"})
            )
            made += 1

        if index is not None:
            labels = [index.label(c) for c in range(index.size)]
            for node_id, name, lat, lon in located:
                try:
                    cell = index.cell((lat, lon))
                except SpatialError as exc:
                    diagnostics.append(warning(f"{CODE}-006", f"{name}: {exc}"))
                    continue
                factor(node_id, _name(f"pos_{name}", used), labels, cell, f"position of {name}")
        for node_id, name, level in effectiveness:
            factor(
                node_id,
                _name(f"eff_{name}", used),
                list(EFFECTIVENESS),
                EFFECTIVENESS.index(level),
                f"combat effectiveness of {name}",
            )
        return made

    def _loss(self, root: Element, counts: dict[str, int]) -> LossReport:
        loss = LossReport(self.id, "import", self.manifest.fidelity("import") or Level.L1)
        table = {
            "coordinates": (
                "LOSS-MSDL-COORDINATES",
                "location(s) in MGRS or GCC not converted",
                LossSeverity.WARN,
            ),
            "unindexed": (
                "LOSS-MSDL-POSITION",
                "location(s) without a declared spatial index",
                LossSeverity.INFO,
            ),
            "elevation": ("LOSS-MSDL-ELEVATION", "elevation(s) dropped", LossSeverity.INFO),
            "details": (
                "LOSS-MSDL-DETAILS",
                "model, movement or formation detail(s) not carried",
                LossSeverity.INFO,
            ),
            "dangling": (
                "LOSS-MSDL-DANGLING",
                "relation(s) to handles not in the scenario",
                LossSeverity.WARN,
            ),
        }
        for key, (code, what, severity) in table.items():
            if counts.get(key):
                loss.add(LossItem(code, severity, f"{counts[key]} {what}"))
        sections = [
            xmlsafe.local(child.tag)
            for child in root
            if xmlsafe.local(child.tag)
            not in ("ScenarioID", "Options", "Environment", "ForceSides", "Organizations")
        ]
        if sections:
            loss.add(
                LossItem(
                    "LOSS-MSDL-SECTIONS",
                    LossSeverity.INFO,
                    "sections not read: " + ", ".join(sorted(set(sections))),
                )
            )
        holdings = len(root.findall(".//{*}Holding"))
        if holdings:
            loss.add(
                LossItem(
                    "LOSS-MSDL-HOLDINGS", LossSeverity.INFO, f"{holdings} holding(s) (supplies)"
                )
            )
        return loss
