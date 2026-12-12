"""``sbgn.ml``: SBGN-ML 0.3 maps <-> CIR process structure (#125).

Import reads SBGN-ML (``http://sbgn.org/libsbgn/0.3``) safely and maps every
glyph and arc of an **activity flow** or **process description** map:

* activity nodes (AF ``biological activity``, ``phenotype``) and entity pool
  nodes (PD) -> ``Variable`` nodes (a continuous level);
* PD process nodes -> ``Process`` nodes; logical operators -> ``Control``;
  compartments -> ``Resource`` nodes that ``contain`` their glyphs; submaps,
  tags, terminals -> ``Artifact``; annotations -> ``Annotation``;
* auxiliary glyphs (units of information, state variables, ...) -> attributes
  of their parent; arcs -> edges carrying their class and, for activity flow,
  the SBO term the AF specification assigns;
* layout (bounding boxes, arc points, ports) -> ``metadata.sbgn.layout``.

Export writes SBGN-ML 0.3: an SBGN import's map (the native round trip is
exact at L1: glyphs, arcs, labels, compartments, auxiliary units, layout), or,
for other CIR, an activity-flow view of its variables and the edges between
them (``unknown influence``: CIR edges carry no sign). Classes and map versions
are checked against the vendored schema (``data/vendor/sbgn/SBGN.xsd``).
"""

from __future__ import annotations

import copy
import functools
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sysbio.xml import XmlError, child, children, local, namespace, parse
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

NS = "http://sbgn.org/libsbgn/0.3"
SCHEMA = Path(__file__).resolve().parents[2] / "data" / "vendor" / "sbgn" / "SBGN.xsd"
XSD = "http://www.w3.org/2001/XMLSchema"
AF_VERSION = "http://identifiers.org/combine.specifications/sbgn.af.level-1.version-1.2"
MEDIA_TYPE = "application/sbgn+xml"
# SBGN Activity Flow Level 1 Version 1.2: the SBO term of each glyph and arc class.
AF_SBO = {
    "biological activity": "SBO:0000412",
    "phenotype": "SBO:0000358",
    "annotation": "SBO:0000550",
    "compartment": "SBO:0000289",
    "submap": "SBO:0000395",
    "positive influence": "SBO:0000170",
    "negative influence": "SBO:0000169",
    "unknown influence": "SBO:0000168",
    "necessary stimulation": "SBO:0000171",
    "logic arc": "SBO:0000398",
    "and": "SBO:0000173",
    "or": "SBO:0000174",
    "not": "SBO:0000238",
    "delay": "SBO:0000225",
}
ENTITIES = {
    "biological activity",
    "unspecified entity",
    "simple chemical",
    "macromolecule",
    "nucleic acid feature",
    "simple chemical multimer",
    "macromolecule multimer",
    "nucleic acid feature multimer",
    "complex",
    "complex multimer",
    "source and sink",
    "perturbing agent",
    "perturbation",
}
PROCESSES = {"process", "omitted process", "uncertain process", "association", "dissociation"}
OPERATORS = {"and", "or", "not", "delay", "equivalence", "implicit xor"}
CONTAINERS = {"compartment"}
REFERENCES = {"submap", "tag", "terminal"}
AUXILIARY = {
    "state variable",
    "unit of information",
    "cardinality",
    "existence",
    "location",
    "observable",
    "variable value",
    "entity",
    "outcome",
    "interaction",
    "influence target",
}
CONTROL_ARCS = {
    "catalysis",
    "modulation",
    "stimulation",
    "inhibition",
    "necessary stimulation",
    "positive influence",
    "negative influence",
    "unknown influence",
    "absolute inhibition",
    "absolute stimulation",
}


class SbgnError(ValueError):
    pass


@functools.cache
def schema_enumerations() -> dict[str, frozenset[str]]:
    """Glyph classes, arc classes and map versions the vendored schema allows."""
    root = parse(SCHEMA.read_bytes())
    out: dict[str, set[str]] = {"glyph": set(), "arc": set(), "version": set()}
    for element in root.iter(f"{{{XSD}}}element"):
        name = element.get("name")
        if name not in ("glyph", "arc", "map"):
            continue
        wanted = "version" if name == "map" else "class"
        for attribute in element.iter(f"{{{XSD}}}attribute"):
            if attribute.get("name") == wanted:
                values = {e.get("value", "") for e in attribute.iter(f"{{{XSD}}}enumeration")}
                out["version" if name == "map" else name].update(values)
    return {k: frozenset(v) for k, v in out.items()}


def _float(element: Element | None, name: str) -> float | None:
    if element is None or element.get(name) is None:
        return None
    try:
        return float(str(element.get(name)))
    except ValueError:
        raise SbgnError(f"<{local(element.tag)}> {name} is not a number") from None


def _box(element: Element) -> list[float] | None:
    box = child(element, "bbox")
    if box is None:
        return None
    return [_float(box, k) or 0.0 for k in ("x", "y", "w", "h")]


def _label(element: Element) -> str | None:
    label = child(element, "label")
    return label.get("text") if label is not None else None


def read_map(data: bytes) -> dict[str, Any]:
    """The first map of an SBGN-ML 0.3 document as plain data (glyphs, arcs, layout)."""
    try:
        root = parse(data)
    except XmlError as exc:
        raise SbgnError(str(exc)) from None
    if local(root.tag) != "sbgn" or namespace(root.tag) != NS:
        raise SbgnError(f"root element is not an SBGN-ML 0.3 <sbgn> ({namespace(root.tag)!r})")
    maps = children(root, "map")
    if not maps:
        raise SbgnError("no <map>")
    element = maps[0]
    enums = schema_enumerations()
    version = element.get("version")
    language = element.get("language")
    if version is not None and version not in enums["version"]:
        raise SbgnError(f"map version {version!r} is not in the SBGN-ML 0.3 schema")
    kind = (version or language or "").lower()
    if "sbgn.er." in kind or "entity relationship" in kind:
        raise SbgnError("entity relationship maps are not read")
    out: dict[str, Any] = {
        "id": element.get("id"),
        "version": version,
        "language": language,
        "maps": len(maps),
        "glyphs": [],
        "arcs": [],
        "ports": {},
        "layout": {"glyphs": {}, "arcs": {}},
        "skipped": [],
    }
    ids: set[str] = set()

    def claim(ident: str | None, what: str) -> str:
        if not ident:
            raise SbgnError(f"<{what}> without an id")
        if ident in ids:
            raise SbgnError(f"duplicate id {ident!r}")
        ids.add(ident)
        return ident

    def glyph(item: Element, parent: str | None) -> dict[str, Any] | None:
        cls = str(item.get("class") or "")
        if cls not in enums["glyph"]:
            raise SbgnError(f"glyph class {cls!r} is not in the SBGN-ML 0.3 schema")
        ident = claim(item.get("id"), "glyph")
        record: dict[str, Any] = {"id": ident, "class": cls}
        for key in ("compartmentRef", "orientation", "mapRef", "tagRef"):
            if item.get(key) is not None:
                record[key] = item.get(key)
        label = _label(item)
        if label is not None:
            record["label"] = label
        state = child(item, "state")
        if state is not None:
            record["state"] = {k: state.get(k) for k in ("value", "variable") if state.get(k)}
        if child(item, "clone") is not None:
            record["clone"] = True
        box = _box(item)
        if box is None:
            raise SbgnError(f"glyph {ident} has no bbox")
        out["layout"]["glyphs"][ident] = box
        for port in children(item, "port"):
            pid = claim(port.get("id"), "port")
            out["ports"][pid] = ident
            out["layout"]["glyphs"].setdefault(f"{ident}#ports", []).append(
                [pid, _float(port, "x") or 0.0, _float(port, "y") or 0.0]
            )
        subs = []
        for sub in children(item, "glyph"):
            inner = glyph(sub, ident)
            if inner is not None:
                subs.append(inner)
        if subs:
            record["auxiliary"] = subs
        for skipped in ("callout", "entity", "notes", "extension"):
            if child(item, skipped) is not None:
                out["skipped"].append(f"{skipped} of {ident}")
        if parent is not None and cls not in AUXILIARY:
            out["skipped"].append(f"nested {cls} glyph {ident}")
        return record

    for item in children(element, "glyph"):
        record = glyph(item, None)
        if record is not None:
            out["glyphs"].append(record)
    for item in children(element, "arc"):
        cls = str(item.get("class") or "")
        if cls not in enums["arc"]:
            raise SbgnError(f"arc class {cls!r} is not in the SBGN-ML 0.3 schema")
        ident = claim(item.get("id"), "arc")
        source, target = item.get("source"), item.get("target")
        if not source or not target:
            raise SbgnError(f"arc {ident} needs source and target")
        out["arcs"].append({"id": ident, "class": cls, "source": source, "target": target})
        points = []
        for tag in ("start", "next", "end"):
            for point in children(item, tag):
                points.append([tag, _float(point, "x") or 0.0, _float(point, "y") or 0.0])
        out["layout"]["arcs"][ident] = points
        if children(item, "glyph"):
            out["skipped"].append(f"glyphs on arc {ident}")
    if children(element, "arcgroup"):
        out["skipped"].append("arcgroups")
    known = ids
    for arc in out["arcs"]:
        for end in ("source", "target"):
            if arc[end] not in known:
                raise SbgnError(f"arc {arc['id']}: unknown {end} {arc[end]!r}")
    if len(maps) > 1:
        out["skipped"].append(f"{len(maps) - 1} further map(s)")
    return out


def build_cir(doc: dict[str, Any], origin: Origin) -> CIRGraph:
    graph = CIRGraph()
    activity_flow = "af" in str(doc.get("version") or "") or doc.get("language") == "activity flow"
    owner = dict(doc["ports"])
    for glyph in doc["glyphs"]:
        cls = glyph["class"]
        attrs: dict[str, Any] = {
            "name": glyph.get("label") or glyph["id"],
            "sbgn_class": cls,
            **{k: v for k, v in glyph.items() if k not in ("id", "class")},
        }
        sbo = AF_SBO.get(cls) if activity_flow else None
        if sbo:
            attrs["ontology"] = [sbo]
        if cls in ENTITIES or (cls == "phenotype" and activity_flow):
            kind = NodeKind.VARIABLE
            attrs |= {
                "role": Role.HIDDEN_STATE.value,
                "dimensions": [1],
                "dtype": "float",
                "domain": {"type": "continuous", "dim": 1},
            }
        elif cls in PROCESSES or cls == "phenotype":
            kind = NodeKind.PROCESS
        elif cls in OPERATORS:
            kind = NodeKind.CONTROL
        elif cls in CONTAINERS:
            kind = NodeKind.RESOURCE
        elif cls == "annotation":
            kind = NodeKind.ANNOTATION
        else:
            kind = NodeKind.ARTIFACT
        graph.add_node(Node(f"g:{glyph['id']}", kind, origin, attrs))
    for glyph in doc["glyphs"]:
        if glyph.get("compartmentRef"):
            graph.add_edge(
                Edge(
                    f"g:{glyph['compartmentRef']}",
                    f"g:{glyph['id']}",
                    EdgeKind.CONTAINS,
                    origin,
                    {},
                )
            )
    for arc in doc["arcs"]:
        cls = arc["class"]
        source = owner.get(arc["source"], arc["source"])
        target = owner.get(arc["target"], arc["target"])
        if cls in CONTROL_ARCS:
            edge_kind = EdgeKind.CONTROLS
        elif cls in ("consumption", "production"):
            edge_kind = EdgeKind.FLOWS_TO
        elif cls == "equivalence arc":
            edge_kind = EdgeKind.MAPS_TO
        else:
            edge_kind = EdgeKind.DEPENDS_ON
        attrs = {"arc": arc["id"], "sbgn_class": cls}
        if activity_flow and cls in AF_SBO:
            attrs["sbo"] = AF_SBO[cls]
        for end, value in (("source_port", arc["source"]), ("target_port", arc["target"])):
            if value in owner:
                attrs[end] = value
        graph.add_edge(Edge(f"g:{source}", f"g:{target}", edge_kind, origin, attrs))
    graph.metadata.update(
        {
            "model_name": f"SBGN map {doc.get('id') or ''}".strip(),
            "model_kind": "structural",
            "sbgn": {k: v for k, v in doc.items() if k not in ("glyphs", "arcs", "skipped")},
        }
    )
    return graph


# ------------------------------------------------------------------ writing
def _text(value: float) -> str:
    return str(int(value)) if value == int(value) else repr(value)


def write_map(doc: dict[str, Any]) -> bytes:
    """SBGN-ML 0.3 for map data (element order as the schema's sequences require)."""
    root = ET.Element("sbgn", {"xmlns": NS})
    attrs = {"id": str(doc.get("id") or "map")}
    if doc.get("version"):
        attrs["version"] = str(doc["version"])
    if doc.get("language"):
        attrs["language"] = str(doc["language"])
    element = ET.SubElement(root, "map", attrs)
    layout = doc["layout"]

    def glyph(parent: Element, record: dict[str, Any]) -> None:
        attrs = {"id": record["id"], "class": record["class"]}
        for key in ("compartmentRef", "orientation", "mapRef", "tagRef"):
            if record.get(key):
                attrs[key] = str(record[key])
        item = ET.SubElement(parent, "glyph", attrs)
        if record.get("label") is not None:
            ET.SubElement(item, "label", {"text": str(record["label"])})
        if record.get("state"):
            ET.SubElement(item, "state", {k: str(v) for k, v in record["state"].items()})
        if record.get("clone"):
            ET.SubElement(item, "clone")
        x, y, w, h = layout["glyphs"].get(record["id"]) or [0.0, 0.0, 60.0, 30.0]
        ET.SubElement(item, "bbox", {"x": _text(x), "y": _text(y), "w": _text(w), "h": _text(h)})
        for sub in record.get("auxiliary") or []:
            glyph(item, sub)
        for pid, px, py in layout["glyphs"].get(f"{record['id']}#ports") or []:
            ET.SubElement(item, "port", {"id": pid, "x": _text(px), "y": _text(py)})

    for record in doc["glyphs"]:
        glyph(element, record)
    centers = {
        gid: (box[0] + box[2] / 2, box[1] + box[3] / 2)
        for gid, box in layout["glyphs"].items()
        if not gid.endswith("#ports")
    }
    for gid, ports in layout["glyphs"].items():
        if gid.endswith("#ports"):
            centers.update({pid: (px, py) for pid, px, py in ports})
    for arc in doc["arcs"]:
        item = ET.SubElement(
            element,
            "arc",
            {
                "id": arc["id"],
                "class": arc["class"],
                "source": arc["source"],
                "target": arc["target"],
            },
        )
        points = layout["arcs"].get(arc["id"]) or [
            ["start", *centers.get(arc["source"], (0.0, 0.0))],
            ["end", *centers.get(arc["target"], (0.0, 0.0))],
        ]
        for tag, px, py in points:
            ET.SubElement(item, tag, {"x": _text(px), "y": _text(py)})
    ET.indent(root)
    text: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return text + b"\n"


def view_of(cir: CIRGraph) -> tuple[dict[str, Any], list[LossItem]]:
    """An activity-flow map of a CIR's variables and the edges between them."""
    variables = cir.variables()
    if not variables:
        raise SbgnError("the CIR has no variables to draw")
    ids = {node.id: f"v{index}" for index, node in enumerate(variables)}
    glyphs: list[dict[str, Any]] = []
    boxes: dict[str, list[float]] = {}
    for index, node in enumerate(variables):
        glyphs.append(
            {
                "id": ids[node.id],
                "class": "biological activity",
                "label": str(node.get("name") or node.id),
            }
        )
        boxes[ids[node.id]] = [float(160 * (index % 4)), float(100 * (index // 4)), 120.0, 60.0]
    arcs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for edge in sorted(cir.edges, key=Edge.sort_key):
        pair = (edge.source, edge.target)
        if (
            edge.source in ids
            and edge.target in ids
            and pair not in seen
            and edge.source != edge.target
        ):
            seen.add(pair)
            arcs.append(
                {
                    "id": f"a{len(arcs)}",
                    "class": "unknown influence",
                    "source": ids[edge.source],
                    "target": ids[edge.target],
                }
            )
    loss = [
        LossItem(
            "LOSS-SBGN-INFLUENCE-UNKNOWN",
            LossSeverity.INFO,
            "CIR edges carry no sign: every influence is drawn as unknown",
        )
    ]
    others = sorted(set(cir.nodes) - set(ids))
    if others:
        loss.append(
            LossItem(
                "LOSS-NOT-IN-VIEW",
                LossSeverity.INFO,
                f"{len(others)} node(s) are not variables",
                scope=",".join(others),
            )
        )
    doc = {
        "id": "map",
        "version": AF_VERSION,
        "language": None,
        "glyphs": glyphs,
        "arcs": arcs,
        "layout": {"glyphs": boxes, "arcs": {}},
    }
    return doc, loss


class SbgnMlConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            doc = read_map(src.data)
        except SbgnError as exc:
            reason = str(exc)
            if "entity relationship" in reason:
                return OperationResult.unsupported("import", self.id, reason)
            return OperationResult.failed(
                "import", self.id, reason, [error("GC-SBGN-001", reason, span=Span(src.name))]
            )
        graph = build_cir(doc, Origin(self.id, src.hash))
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        loss.add(
            LossItem(
                "LOSS-LAYOUT",
                LossSeverity.INFO,
                "positions and sizes are metadata (metadata.sbgn.layout), not model structure",
                recoverable_via="metadata",
            )
        )
        if doc["skipped"]:
            loss.add(
                LossItem(
                    "LOSS-SBGN-UNMAPPED",
                    LossSeverity.WARN,
                    "not mapped: " + "; ".join(doc["skipped"]),
                )
            )
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "glyphs": len(doc["glyphs"]),
                "arcs": len(doc["arcs"]),
                "version": doc.get("version"),
            },
        ).settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        record = cir.metadata.get("sbgn")
        try:
            if isinstance(record, dict) and "layout" in record:
                doc = copy.deepcopy(record)
                doc["glyphs"], doc["arcs"] = _from_nodes(cir)
            else:
                doc, view_loss = view_of(cir)
                loss.extend(view_loss)
        except SbgnError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        text = write_map(doc)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("map.sbgn", MEDIA_TYPE, text)],
            data={"glyphs": len(doc["glyphs"]), "arcs": len(doc["arcs"])},
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        nodes = sorted(
            (
                n.id,
                n.get("sbgn_class"),
                n.get("name"),
                n.get("compartmentRef"),
                repr(n.get("auxiliary")),
                repr(n.get("state")),
            )
            for n in graph.nodes.values()
        )
        edges = sorted(
            (e.source, e.target, e.kind.value, str(e.get("sbgn_class")), str(e.get("arc")))
            for e in graph.edges
        )
        layout = (graph.metadata.get("sbgn") or {}).get("layout")
        return {"glyphs": nodes, "arcs": edges, "layout": layout}

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structure and classes against the vendored SBGN-ML 0.3 schema (in process)."""
        try:
            doc = read_map(artifact.data)
        except SbgnError as exc:
            return OperationResult(
                "validate_target",
                self.id,
                Outcome.FAILED,
                diagnostics=[error("GC-SBGN-001", str(exc), span=Span(artifact.name))],
                reasons=[str(exc)],
            )
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            data={
                "checked": "SBGN-ML 0.3 structure, glyph and arc classes and map versions of the "
                "vendored schema; full XML Schema validation is not run",
                "glyphs": len(doc["glyphs"]),
                "arcs": len(doc["arcs"]),
            },
        )


def _from_nodes(cir: CIRGraph) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    glyphs = []
    for node in sorted(cir.nodes.values(), key=lambda n: n.id):
        if not node.id.startswith("g:"):
            continue
        record: dict[str, Any] = {"id": node.id[2:], "class": node.get("sbgn_class")}
        for key in (
            "label",
            "compartmentRef",
            "orientation",
            "mapRef",
            "tagRef",
            "state",
            "clone",
            "auxiliary",
        ):
            if node.get(key) is not None:
                record[key] = node.get(key)
        glyphs.append(record)
    arcs = []
    for edge in sorted(cir.edges, key=Edge.sort_key):
        if edge.get("arc") is None:
            continue
        arcs.append(
            {
                "id": edge.get("arc"),
                "class": edge.get("sbgn_class"),
                "source": edge.get("source_port") or edge.source[2:],
                "target": edge.get("target_port") or edge.target[2:],
            }
        )
    return glyphs, arcs
