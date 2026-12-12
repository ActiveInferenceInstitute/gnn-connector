"""``combine.omex``: COMBINE archives (OMEX 1) <-> member connectors (#123).

Import opens the zip **in memory** with every member checked before it is
read: no absolute paths, ``..``, backslashes, drive letters or links; at most
:data:`MAX_MEMBERS` members, :data:`MAX_MEMBER_BYTES` each and
:data:`MAX_TOTAL_BYTES` together, counted while decompressing (a member that
inflates past its declared size, or past a compression ratio of
:data:`MAX_RATIO`, is a zip bomb and the archive is refused). ``manifest.xml``
(defusedxml) lists each member's location and format; members are routed by
format URI to ``sbml.model``, ``sedml.experiment``, ``cellml.model``,
``sbol.design``, ``sbgn.ml`` and ``jsonld.cir`` (SED-ML members see the
archive's other files as their models), and OMEX metadata (RDF/XML) becomes
provenance. The import's CIR is the master member's (else the only routed
one, else a package graph); every member's CIR is an artifact.

Export writes a deterministic archive (stored, fixed timestamps, sorted):
the model as GNN-CIR JSON-LD (the master), any ``members`` given, an RDF
metadata file with the CIR's graph id, and ``manifest.xml``.
"""

from __future__ import annotations

import io
import re
import stat
import xml.etree.ElementTree as ET
import zipfile
from pathlib import PurePosixPath
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sysbio.rdf import RdfError, parse_rdfxml
from gnn_connector.connectors.sysbio.xml import XmlError, children, local, namespace, parse
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import pretty_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MANIFEST_NS = "http://identifiers.org/combine.specifications/omex-manifest"
OMEX = "http://identifiers.org/combine.specifications/omex"
SPECS = "http://identifiers.org/combine.specifications/"
MEDIA = "http://purl.org/NET/mediatypes/"
MAX_MEMBERS = 10_000
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_RATIO = 200
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
DCTERMS = "http://purl.org/dc/terms/"
PROV = "http://www.w3.org/ns/prov#"
ROUTES = (  # (format prefix, connector)
    (SPECS + "sbml", "sbml.model"),
    (MEDIA + "application/sbml+xml", "sbml.model"),
    (SPECS + "sed-ml", "sedml.experiment"),
    (SPECS + "sedml", "sedml.experiment"),
    (SPECS + "cellml", "cellml.model"),
    (SPECS + "sbol", "sbol.design"),
    (SPECS + "sbgn", "sbgn.ml"),
    (MEDIA + "application/ld+json", "jsonld.cir"),
)
METADATA_FORMATS = (SPECS + "omex-metadata",)
EXPORT_FORMATS = {
    ".xml": MEDIA + "application/xml",
    ".sbml": SPECS + "sbml",
    ".sedml": SPECS + "sed-ml",
    ".cellml": SPECS + "cellml",
    ".sbgn": SPECS + "sbgn",
    ".nt": MEDIA + "application/n-triples",
    ".jsonld": MEDIA + "application/ld+json",
    ".md": MEDIA + "text/markdown",
    ".tsv": MEDIA + "text/tab-separated-values",
    ".yaml": MEDIA + "application/yaml",
}


class OmexError(ValueError):
    """An archive that is refused (unsafe) or cannot be read."""


def route(fmt: str) -> str | None:
    for prefix, connector in ROUTES:
        if fmt == prefix or fmt.startswith(prefix + ".") or fmt.startswith(prefix + "+"):
            return connector
    return None


def safe_name(name: str) -> str:
    """A member name that stays inside the archive, normalized (``./a/b`` -> ``a/b``)."""
    if not name or "\\" in name or "\x00" in name or re.match(r"^[A-Za-z]:", name):
        raise OmexError(f"unsafe member name {name!r} (GC-SAF-011)")
    pure = PurePosixPath(name)
    if pure.is_absolute() or ".." in pure.parts:
        raise OmexError(f"member {name!r} leaves the archive (path traversal, GC-SAF-011)")
    return str(pure)


def read_members(data: bytes) -> dict[str, bytes]:
    """Every member, checked and size-capped while inflating (zip-bomb safe)."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise OmexError(f"not a zip archive: {exc}") from None
    infos = archive.infolist()
    if len(infos) > MAX_MEMBERS:
        raise OmexError(f"more than {MAX_MEMBERS} members (GC-PRF-001)")
    members: dict[str, bytes] = {}
    total = 0
    for info in infos:
        if info.is_dir():
            safe_name(info.filename.rstrip("/") or ".")
            continue
        name = safe_name(info.filename)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise OmexError(f"member {name!r} is a link (GC-SAF-011)")
        if info.flag_bits & 0x1:
            raise OmexError(f"member {name!r} is encrypted")
        if name in members:
            raise OmexError(f"duplicate member {name!r}")
        if info.file_size > MAX_MEMBER_BYTES:
            raise OmexError(f"member {name!r} declares {info.file_size} bytes (GC-PRF-001)")
        limit = min(MAX_MEMBER_BYTES, info.file_size + 1)  # a member may not outgrow its header
        chunks = []
        size = 0
        try:
            with archive.open(info) as handle:
                while chunk := handle.read(1 << 16):
                    size += len(chunk)
                    total += len(chunk)
                    if size > limit or total > MAX_TOTAL_BYTES:
                        raise OmexError(
                            f"member {name!r} inflates past its limit (zip bomb, GC-PRF-001)"
                        )
                    if info.compress_size and size > MAX_RATIO * info.compress_size + (1 << 16):
                        raise OmexError(
                            f"member {name!r} compresses more than {MAX_RATIO}:1 "
                            "(zip bomb, GC-PRF-001)"
                        )
                    chunks.append(chunk)
        except (zipfile.BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError) as exc:
            raise OmexError(f"member {name!r} cannot be read: {exc}") from None
        members[name] = b"".join(chunks)
    return members


def read_manifest(data: bytes) -> list[dict[str, Any]]:
    try:
        root = parse(data, max_elements=MAX_MEMBERS * 2)
    except XmlError as exc:
        raise OmexError(f"manifest.xml: {exc}") from None
    if local(root.tag) != "omexManifest" or namespace(root.tag) != MANIFEST_NS:
        raise OmexError("manifest.xml is not an OMEX manifest")
    entries = []
    for content in children(root, "content"):
        location, fmt = content.get("location"), content.get("format")
        if not location or not fmt:
            raise OmexError("manifest content needs location and format")
        master = (content.get("master") or "false").strip() in ("true", "1")
        entries.append({"location": location, "format": fmt, "master": master})
    if not entries:
        raise OmexError("the manifest lists no content (it must at least describe the archive)")
    return entries


def _normalize(location: str) -> str:
    return "." if location in (".", "./") else safe_name(location.removeprefix("./"))


class CombineOmexConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            members = read_members(src.data)
            if "manifest.xml" not in members:
                raise OmexError("no manifest.xml at the root of the archive")
            entries = read_manifest(members["manifest.xml"])
            for entry in entries:
                entry["location"] = _normalize(entry["location"])
        except OmexError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-OMEX-001", str(exc), span=Span(src.name))]
            )
        from gnn_connector.interfaces import api  # the registry; imported late (it imports us)

        loss = LossReport(self.id, "import", self.claimed_level("import"))
        diagnostics: list[Diagnostic] = []
        results: list[dict[str, Any]] = []
        member_cirs: dict[str, CIRGraph] = {}
        artifacts: list[Artifact] = []
        provenance: dict[str, Any] = {}
        listed = {e["location"] for e in entries}
        unlisted = sorted(set(members) - listed - {"manifest.xml"})
        if unlisted:
            loss.add(
                LossItem(
                    "LOSS-OMEX-UNLISTED",
                    LossSeverity.WARN,
                    "members the manifest does not describe are not read",
                    scope=",".join(unlisted),
                )
            )
        everything = [
            Artifact(n, "application/octet-stream", d) for n, d in sorted(members.items())
        ]
        member_options: dict[str, Any] = dict(params.get("member_options") or {})
        for entry in entries:
            location, fmt = entry["location"], entry["format"]
            record: dict[str, Any] = {**entry, "connector": None, "outcome": None}
            results.append(record)
            if location == "." or location == "manifest.xml":
                continue
            data = members.get(location)
            if data is None:
                record["outcome"] = Outcome.FAILED.value
                diagnostics.append(
                    warning("GC-OMEX-002", f"{location} is in the manifest but not in the archive")
                )
                continue
            record["sha256"] = sha256_bytes(data)
            if fmt in METADATA_FORMATS or fmt.startswith(METADATA_FORMATS[0]):
                record["connector"] = "omex-metadata"
                try:
                    triples = parse_rdfxml(data, base="http://omex-library.org/archive.omex/")
                except RdfError as exc:
                    record["outcome"] = Outcome.FAILED.value
                    diagnostics.append(warning("GC-OMEX-003", f"{location}: {exc}"))
                    continue
                record["outcome"] = Outcome.OK.value
                provenance[location] = _summary(triples)
                continue
            connector_id = route(fmt)
            if connector_id is None:
                loss.add(
                    LossItem(
                        "LOSS-OMEX-MEMBER-NOT-ROUTED",
                        LossSeverity.INFO,
                        f"no connector reads {fmt}",
                        scope=location,
                    )
                )
                continue
            record["connector"] = connector_id
            options = dict(member_options.get(connector_id) or {})
            if connector_id == "sedml.experiment":
                options.setdefault("models", [a for a in everything if a.name != location])
            result = api.get(connector_id).import_(Source(location, data), Options(params=options))
            record["outcome"] = result.outcome.value
            if not result.outcome.succeeded or result.cir is None:
                loss.add(
                    LossItem(
                        "LOSS-OMEX-MEMBER-"
                        + ("UNSUPPORTED" if result.outcome is Outcome.UNSUPPORTED else "FAILED"),
                        LossSeverity.WARN,
                        f"{connector_id}: {'; '.join(result.reasons) or result.outcome.value}",
                        scope=location,
                    )
                )
                continue
            member_cirs[location] = result.cir
            record["graph_id"] = result.cir.graph_id
            record["level"] = result.loss.resolved_level().value if result.loss else None
            for item in result.loss.items if result.loss else []:
                loss.add(
                    LossItem(
                        item.code,
                        item.severity,
                        item.detail,
                        f"{location}: {item.scope or ''}".rstrip(": "),
                        item.recoverable_via,
                    )
                )
            diagnostics.extend(
                Diagnostic(
                    d.code,
                    d.severity,
                    f"{location}: {d.message}",
                    d.span,
                    d.repair_hint,
                    d.origin,
                    d.upstream,
                )
                for d in result.diagnostics
            )
            artifacts.append(
                Artifact(
                    f"members/{location}.cir.json",
                    "application/json",
                    pretty_json(result.cir.to_dict()),
                )
            )
        masters = [
            r["location"] for r in results if r.get("master") and r["location"] in member_cirs
        ]
        chosen = (
            masters[0] if masters else (next(iter(member_cirs)) if len(member_cirs) == 1 else None)
        )
        if len(masters) > 1:
            diagnostics.append(
                warning("GC-OMEX-004", f"several master members; {chosen} is the model")
            )
        graph = member_cirs[chosen] if chosen else _package(results, Origin(self.id, src.hash))
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            artifacts=artifacts,
            data={"members": results, "model": chosen, "metadata": provenance},
        ).settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        from gnn_connector.interfaces import api

        model = api.get("jsonld.cir").export(cir, Options())
        if not model.outcome.succeeded:
            return OperationResult.failed(
                "export", self.id, "jsonld.cir: " + "; ".join(model.reasons)
            )
        files: dict[str, bytes] = {"model.cir.jsonld": model.artifacts[0].data}
        entries = [
            {"location": ".", "format": OMEX, "master": False},
            {
                "location": "model.cir.jsonld",
                "format": MEDIA + "application/ld+json",
                "master": True,
            },
        ]
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        for artifact in params.get("members") or []:
            try:
                name = safe_name(artifact.name)
            except OmexError as exc:
                return OperationResult.failed("export", self.id, str(exc))
            if name in files or name in ("manifest.xml", "metadata.rdf"):
                return OperationResult.failed("export", self.id, f"member {name!r} is given twice")
            files[name] = artifact.data
            suffix = PurePosixPath(name).suffix.lower()
            fmt = dict(params.get("formats") or {}).get(name) or EXPORT_FORMATS.get(suffix)
            if fmt is None:
                fmt = MEDIA + "application/octet-stream"
                loss.add(
                    LossItem(
                        "LOSS-OMEX-FORMAT-UNKNOWN",
                        LossSeverity.INFO,
                        f"{name}: format unknown",
                        scope=name,
                    )
                )
            entries.append({"location": name, "format": fmt, "master": False})
        files["metadata.rdf"] = _metadata(cir)
        entries.append(
            {"location": "metadata.rdf", "format": SPECS + "omex-metadata", "master": False}
        )
        files["manifest.xml"] = _manifest(entries)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=ZIP_TIME)
                info.external_attr = 0o644 << 16
                archive.writestr(info, files[name])
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("archive.omex", "application/zip", buffer.getvalue())],
            data={"members": [e["location"] for e in entries]},
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return {"graph_id": graph.graph_id}  # the master travels as exact GNN-CIR JSON-LD


def _manifest(entries: list[dict[str, Any]]) -> bytes:
    root = ET.Element("omexManifest", {"xmlns": MANIFEST_NS})
    for entry in entries:
        attrs = {"location": entry["location"], "format": entry["format"]}
        if entry["master"]:
            attrs["master"] = "true"
        ET.SubElement(root, "content", attrs)
    ET.indent(root)
    text: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return text + b"\n"


def _metadata(cir: CIRGraph) -> bytes:
    subject = f"urn:aii:gnn-connector:omex:{cir.graph_id.split(':', 1)[-1]}"
    root = ET.Element(
        "rdf:RDF",
        {
            "xmlns:rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
            "xmlns:dcterms": DCTERMS,
            "xmlns:prov": PROV,
        },
    )
    description = ET.SubElement(root, "rdf:Description", {"rdf:about": subject})
    ET.SubElement(description, "dcterms:title").text = str(
        cir.metadata.get("model_name") or "GNN model"
    )
    ET.SubElement(
        description, "dcterms:description"
    ).text = "A GNN-CIR model exported by gnn-connector; model.cir.jsonld is the model."
    ET.SubElement(
        description, "prov:wasDerivedFrom", {"rdf:resource": f"urn:aii:gnn-cir:{cir.graph_id}"}
    )
    ET.indent(root)
    text: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return text + b"\n"


def _summary(triples: list[Any]) -> dict[str, Any]:
    keep = (
        DCTERMS + "title",
        DCTERMS + "description",
        DCTERMS + "creator",
        DCTERMS + "created",
        PROV + "wasDerivedFrom",
    )
    picked: dict[str, list[str]] = {}
    for _, predicate, obj in triples:
        if predicate.value in keep:
            picked.setdefault(predicate.value.rsplit("/", 1)[-1].rsplit("#", 1)[-1], []).append(
                obj.value
            )
    return {"triples": len(triples), **{k: sorted(v) for k, v in sorted(picked.items())}}


def _package(results: list[dict[str, Any]], origin: Origin) -> CIRGraph:
    graph = CIRGraph()
    graph.add_node(Node("omex:archive", NodeKind.ARTIFACT, origin, {"name": "COMBINE archive"}))
    for record in results:
        if record["location"] == ".":
            continue
        node_id = f"omex:{record['location']}"
        attrs = {k: v for k, v in record.items() if v is not None and k != "location"}
        graph.add_node(
            Node(node_id, NodeKind.ARTIFACT, origin, {"name": record["location"], **attrs})
        )
        graph.add_edge(Edge("omex:archive", node_id, EdgeKind.CONTAINS, origin, {}))
    graph.metadata.update({"model_name": "COMBINE archive", "model_kind": "structural"})
    return graph
