"""``geojson.features``: GeoJSON (RFC 7946) through the spatial service (SPEC 24.5, W8).

Ingest: every point of a FeatureCollection, Feature or geometry (``Point``,
``MultiPoint``, points inside ``GeometryCollection``; ``[lon, lat]`` WGS 84)
becomes an observation of its cell under a declared :mod:`core.spatial` index
(``index``, e.g. a ``latlon_grid``). Polygons (``Polygon``, ``MultiPolygon``)
are regions: the cells whose centres they contain, in ``regions.json``, and
with ``region_factor`` every point is also observed as the region containing
it (or ``outside``). Feature properties declared in ``property_map`` are
further observations (binned or mapped with :mod:`core.discretize`); the rest
stay in the record's raw hash. Times come from ``time_property`` (or
``default_time``) through the time service.

Export: a belief over the cells of a categorical hidden-state factor (the
model's ``D``, or ``params.belief``) as a FeatureCollection of cell polygons
(counter-clockwise exterior rings, RFC 7946 3.1.6) with their probabilities.

Coordinates are validated (finite, within ±180 longitude and ±90 latitude,
closed rings of at least four positions); a ``crs`` member other than WGS 84
is refused, as RFC 7946 removed it.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind, Role
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import build_record, settings_or_failure
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json, pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.spatial import (
    LatLonGrid,
    SpatialError,
    SpatialIndex,
    index_from_declaration,
    index_hash,
)
from gnn_connector.core.time import Instant, TimeError, normalize

MEDIA_TYPE = "application/geo+json"
MAX_FEATURES = 1_000_000  # GC-PRF-001
MAX_POSITIONS = 5_000_000
WGS84 = (
    "urn:ogc:def:crs:OGC:1.3:CRS84",
    "urn:ogc:def:crs:OGC::CRS84",
    "urn:ogc:def:crs:EPSG::4326",
    "EPSG:4326",
)
OUTSIDE = "outside"
Ring = list[tuple[float, float]]  # (lon, lat)


class GeoJsonError(ValueError):
    pass


def _position(raw: Any, path: str, counts: dict[str, int]) -> tuple[float, float]:
    if not isinstance(raw, list) or len(raw) < 2:
        raise GeoJsonError(f"{path}: a position is [lon, lat] (got {raw!r:.60})")
    values = []
    for item in raw[:2]:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise GeoJsonError(f"{path}: coordinates must be finite numbers")
        values.append(float(item))
    lon, lat = values
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise GeoJsonError(f"{path}: ({lon}, {lat}) outside ±180 longitude, ±90 latitude")
    if len(raw) > 2:
        counts["altitude"] += 1
    counts["positions"] += 1
    if counts["positions"] > MAX_POSITIONS:
        raise GeoJsonError(f"more than {MAX_POSITIONS} positions (GC-PRF-001)")
    return lon, lat


def _ring(raw: Any, path: str, counts: dict[str, int]) -> Ring:
    if not isinstance(raw, list) or len(raw) < 4:
        raise GeoJsonError(f"{path}: a linear ring has at least four positions")
    ring = [_position(p, path, counts) for p in raw]
    if ring[0] != ring[-1]:
        raise GeoJsonError(f"{path}: a linear ring is closed (first = last position)")
    return ring


def _inside(lon: float, lat: float, ring: Ring) -> bool:
    """Even-odd ray casting in the (lon, lat) plane."""
    inside = False
    for (x1, y1), (x2, y2) in itertools.pairwise(ring):
        if (y1 > lat) != (y2 > lat):
            x = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x:
                inside = not inside
    return inside


@dataclass
class Region:
    name: str
    polygons: list[list[Ring]]  # each polygon: exterior ring then holes

    def contains(self, lon: float, lat: float) -> bool:
        return any(
            _inside(lon, lat, rings[0]) and not any(_inside(lon, lat, h) for h in rings[1:])
            for rings in self.polygons
        )


@dataclass
class FeatureRead:
    index: int
    id: str
    points: list[tuple[float, float]]
    properties: dict[str, Any]
    region: Region | None = None


@dataclass
class Document:
    features: list[FeatureRead] = field(default_factory=list)
    counts: dict[str, int] = field(
        default_factory=lambda: {"positions": 0, "altitude": 0, "lines": 0, "empty": 0}
    )
    problems: list[Diagnostic] = field(default_factory=list)
    foreign: list[str] = field(default_factory=list)


def read_geojson(data: bytes, region_property: str) -> Document:
    try:
        document = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise GeoJsonError(f"not JSON: {str(exc)[:120]}") from None
    except RecursionError:
        raise GeoJsonError("JSON nested too deeply") from None
    if not isinstance(document, dict):
        raise GeoJsonError("a GeoJSON document is an object")
    crs = document.get("crs")
    if crs is not None:
        name = ((crs or {}).get("properties") or {}).get("name") if isinstance(crs, dict) else None
        if name not in WGS84:
            raise GeoJsonError(f"crs {name!r} is not WGS 84; RFC 7946 coordinates are WGS 84")
    kind = document.get("type")
    if kind == "FeatureCollection":
        features = document.get("features")
        if not isinstance(features, list):
            raise GeoJsonError("a FeatureCollection has a features array")
    elif kind == "Feature":
        features = [document]
    elif kind in GEOMETRIES:
        features = [{"type": "Feature", "geometry": document, "properties": None}]
    else:
        raise GeoJsonError(f"type {kind!r} is not a GeoJSON object type")
    if len(features) > MAX_FEATURES:
        raise GeoJsonError(f"more than {MAX_FEATURES} features (GC-PRF-001)")
    out = Document(foreign=sorted(set(document) - {"type", "features", "bbox", "crs"}))
    for index, feature in enumerate(features):
        path = f"features[{index}]"
        try:
            out.features.append(_feature(feature, index, path, region_property, out.counts))
        except GeoJsonError as exc:
            out.problems.append(error("GC-GEOJSON-002", str(exc), span=Span(path=path)))
    return out


GEOMETRIES = {
    "Point",
    "MultiPoint",
    "LineString",
    "MultiLineString",
    "Polygon",
    "MultiPolygon",
    "GeometryCollection",
}


def _feature(
    raw: Any, index: int, path: str, region_property: str, counts: dict[str, int]
) -> FeatureRead:
    if not isinstance(raw, dict) or raw.get("type") != "Feature":
        raise GeoJsonError(f"{path}: not a Feature")
    props = raw.get("properties")
    if props is not None and not isinstance(props, dict):
        raise GeoJsonError(f"{path}: properties is an object or null")
    properties = dict(props or {})
    ident = raw.get("id")
    read = FeatureRead(
        index, str(ident) if ident is not None else f"feature-{index}", [], properties
    )
    polygons: list[list[Ring]] = []
    _geometry(raw.get("geometry"), f"{path}.geometry", read.points, polygons, counts, 0)
    if polygons:
        name = properties.get(region_property)
        read.region = Region(str(name) if name is not None else read.id, polygons)
    return read


def _geometry(
    geom: Any,
    path: str,
    points: list[tuple[float, float]],
    polygons: list[list[Ring]],
    counts: dict[str, int],
    depth: int,
) -> None:
    if geom is None:
        counts["empty"] += 1
        return
    if not isinstance(geom, dict) or geom.get("type") not in GEOMETRIES:
        raise GeoJsonError(f"{path}: not a GeoJSON geometry")
    kind, coords = geom["type"], geom.get("coordinates")
    if kind == "GeometryCollection":
        if depth > 8:
            raise GeoJsonError(f"{path}: geometry collections nested deeper than 8")
        for i, part in enumerate(geom.get("geometries") or []):
            _geometry(part, f"{path}.geometries[{i}]", points, polygons, counts, depth + 1)
        return
    if not isinstance(coords, list):
        raise GeoJsonError(f"{path}: {kind} has a coordinates array")
    if kind == "Point":
        points.append(_position(coords, path, counts))
    elif kind == "MultiPoint":
        points.extend(_position(c, path, counts) for c in coords)
    elif kind in ("LineString", "MultiLineString"):
        lines = [coords] if kind == "LineString" else coords
        for line in lines:
            if not isinstance(line, list) or len(line) < 2:
                raise GeoJsonError(f"{path}: a LineString has at least two positions")
            for p in line:
                _position(p, path, counts)
        counts["lines"] += 1
    else:
        for rings in [coords] if kind == "Polygon" else coords:
            if not isinstance(rings, list) or not rings:
                raise GeoJsonError(f"{path}: a Polygon has at least one ring")
            polygons.append([_ring(r, path, counts) for r in rings])


@dataclass
class _PropertyMap:
    key: str
    factor: str
    strategy: Strategy


class GeojsonFeaturesConnector(Connector):
    """Implements the directions declared in ``geojson.features.yaml``."""

    # ---------------------------------------------------------------- ingest
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-GEOJSON", params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "generic"))
        settings.native = str(params.get("native_trust", "T0"))
        try:
            index = index_from_declaration(params["index"])
            mapped = [
                _PropertyMap(str(k), str(v.get("factor", k)), from_declaration(v["discretize"]))
                for k, v in sorted((params.get("property_map") or {}).items())
            ]
            default_time = (
                normalize(str(params["default_time"]), settings.clock)
                if params.get("default_time")
                else None
            )
        except KeyError as exc:
            return OperationResult.failed("ingest", self.id, f"declaration: missing {exc}")
        except (SpatialError, DiscretizationError, TimeError, TypeError, AttributeError) as exc:
            return OperationResult.failed("ingest", self.id, f"declaration: {exc}")
        try:
            document = read_geojson(src.data, str(params.get("region_property", "name")))
        except GeoJsonError as exc:
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error("GC-GEOJSON-001", str(exc))]
            )
        regions = [f.region for f in document.features if f.region is not None]
        region_factor = params.get("region_factor")
        labels = [r.name for r in regions] + [OUTSIDE]
        if len(set(labels)) != len(labels):
            return OperationResult.failed(
                "ingest", self.id, f"region names are not unique: {labels[:-1]}"
            )
        diagnostics = list(document.problems)
        factor = str(params.get("factor", "location"))
        time_key = str(params.get("time_property", "time"))
        records: list[tuple[Instant, dict[str, Any]]] = []
        outside = 0
        for feature in document.features:
            span = Span(file=src.name, path=f"features[{feature.index}]")
            if not feature.points:
                continue
            stamp = feature.properties.get(time_key)
            try:
                instant = normalize(stamp, settings.clock) if stamp is not None else default_time
            except (TimeError, TypeError) as exc:
                diagnostics.append(error("GC-GEOJSON-004", str(exc), span=span))
                continue
            if instant is None:
                diagnostics.append(
                    error(
                        "GC-GEOJSON-004", f"no {time_key!r} property and no default_time", span=span
                    )
                )
                continue
            for number, (lon, lat) in enumerate(feature.points):
                try:
                    cell = index.cell((lat, lon))
                except SpatialError as exc:
                    outside += 1
                    diagnostics.append(warning("GC-GEOJSON-003", str(exc), span=span))
                    continue
                values: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
                    (factor, {"type": "categorical", "index": cell}, {"cell": index.label(cell)})
                ]
                if region_factor and regions:
                    found = next((i for i, r in enumerate(regions) if r.contains(lon, lat)), None)
                    which = len(regions) if found is None else found
                    values.append(
                        (
                            str(region_factor),
                            {"type": "categorical", "index": which},
                            {"region": labels[which]},
                        )
                    )
                if number == 0:
                    values.extend(self._properties(mapped, feature, diagnostics, span))
                for name, value, extra in values:
                    raw = {
                        "feature": feature.id,
                        "position": [lon, lat],
                        **extra,
                    }
                    record = build_record(
                        settings,
                        factor=name,
                        value=value,
                        instant=instant,
                        content={
                            **raw,
                            "point": number,
                            "factor": name,
                            "properties": feature.properties,
                        },
                        raw=raw,
                        source=str(feature.properties.get("source", "geojson")),
                        identity=f"geojson:{src.hash}:{feature.index}:{number}",
                    )
                    problems = schema_errors("observation", record)
                    if problems:
                        diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
                        continue
                    records.append((instant, record))
        records.sort(key=lambda r: (r[0].seconds, r[1]["raw"]["feature"], r[1]["factor"]))
        out = [r for _, r in records]
        if settings.scheme is not None and out:
            try:
                steps = settings.scheme.steps([i for i, _ in records])
                for item, step in zip(out, steps, strict=True):
                    item["time_step"] = step
            except TimeError as exc:
                diagnostics.append(error("GC-GEOJSON-004", f"time steps: {exc}"))
        written = (
            sum(1 for r in out if settings.stream.append(r)) if settings.stream is not None else 0
        )
        region_table = self._regions(index, regions, region_factor, labels)
        artifacts = [
            Artifact(
                "observations.jsonl",
                "application/x-ndjson",
                b"".join(canonical_json(r) + b"\n" for r in out),
            )
        ]
        if regions:
            artifacts.append(
                Artifact("regions.json", "application/json", pretty_json(region_table))
            )
        result = OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=artifacts,
            loss=self._ingest_loss(document, mapped, outside),
            data={
                "features": len(document.features),
                "records": len(out),
                "written": written,
                "index": {"declaration": index.declaration(), "hash": index_hash(index)},
                "factor": factor,
                **({"regions": {"factor": region_factor, "labels": labels}} if regions else {}),
                **(
                    {"discretization": {m.factor: m.strategy.record() for m in mapped}}
                    if mapped
                    else {}
                ),
                **settings.attest(),
            },
        )
        return result.settle()

    @staticmethod
    def _properties(
        mapped: list[_PropertyMap],
        feature: FeatureRead,
        diagnostics: list[Diagnostic],
        span: Span,
    ) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        out = []
        for entry in mapped:
            if entry.key not in feature.properties:
                continue
            reading = feature.properties[entry.key]
            try:
                binned = entry.strategy.apply(reading)
            except DiscretizationError as exc:
                diagnostics.append(warning("GC-GEOJSON-005", f"{entry.key}: {exc}", span=span))
                continue
            if binned.clipped:
                diagnostics.append(
                    warning(
                        "GC-OBS-003", f"{entry.key}: {reading} outside bins; clipped", span=span
                    )
                )
            value: dict[str, Any] = {"type": "categorical", "index": binned.index}
            if binned.probabilities is not None:
                value["probabilities"] = list(binned.probabilities)
            out.append((entry.factor, value, {"property": entry.key, "reading": reading}))
        return out

    @staticmethod
    def _regions(
        index: SpatialIndex, regions: list[Region], factor: Any, labels: list[str]
    ) -> dict[str, Any]:
        cells: dict[str, list[int]] = {r.name: [] for r in regions}
        if isinstance(index, LatLonGrid):
            for cell in range(index.size):
                south, west, north, east = index.bounds(cell)
                lon, lat = (west + east) / 2, (south + north) / 2
                for region in regions:
                    if region.contains(lon, lat):
                        cells[region.name].append(cell)
        return {
            "factor": factor,
            "labels": labels,
            "index": index.declaration(),
            "cells": cells,
            "rule": "a cell is in each region containing its centre (even-odd, holes excluded)",
        }

    def _ingest_loss(
        self, document: Document, mapped: list[_PropertyMap], outside: int
    ) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        counts = document.counts
        if counts["lines"]:
            loss.add(
                LossItem(
                    "LOSS-GEOJSON-GEOMETRY",
                    LossSeverity.INFO,
                    f"{counts['lines']} LineString/MultiLineString geometr(ies) not observed",
                )
            )
        if counts["altitude"]:
            loss.add(
                LossItem(
                    "LOSS-GEOJSON-ALTITUDE",
                    LossSeverity.INFO,
                    f"{counts['altitude']} position(s) with altitude; altitude dropped",
                )
            )
        unmapped = sorted(
            {k for f in document.features for k in f.properties} - {m.key for m in mapped}
        )
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-GEOJSON-PROPERTIES",
                    LossSeverity.INFO,
                    "properties not in property_map are only hashed into raw: "
                    + ", ".join(unmapped[:20]),
                )
            )
        if outside:
            loss.add(
                LossItem(
                    "LOSS-GEOJSON-OUTSIDE",
                    LossSeverity.WARN,
                    f"{outside} point(s) outside the declared index",
                )
            )
        if document.foreign:
            loss.add(
                LossItem(
                    "LOSS-GEOJSON-FOREIGN",
                    LossSeverity.INFO,
                    "foreign members not read: " + ", ".join(document.foreign[:20]),
                )
            )
        return loss

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            index = index_from_declaration(params["index"])
        except KeyError:
            return OperationResult.failed("export", self.id, "declaration: missing 'index'")
        except (SpatialError, TypeError, AttributeError) as exc:
            return OperationResult.failed("export", self.id, f"declaration: {exc}")
        if not isinstance(index, LatLonGrid):
            return OperationResult.unsupported(
                "export", self.id, f"{index.kind} cells have no geographic polygon"
            )
        factor = self._factor(cir, index.size, params.get("factor"))
        if factor is None:
            return OperationResult.unsupported(
                "export",
                self.id,
                f"no categorical hidden-state factor of {index.size} states (one per cell)",
            )
        name = str(factor.get("name"))
        diagnostics: list[Diagnostic] = []
        belief, basis = self._belief(cir, name, params.get("belief"))
        if belief is None:
            return OperationResult.failed(
                "export", self.id, f"no belief: give params.belief or a D over {name}"
            )
        problem = _check_belief(belief, index.size)
        if problem:
            return OperationResult.failed("export", self.id, problem)
        labels = (factor.get("domain") or {}).get("labels")
        cell_labels = [index.label(c) for c in range(index.size)]
        if labels and list(labels) != cell_labels:
            diagnostics.append(
                warning(
                    "GC-GEOJSON-012",
                    f"{name}'s labels are not the cell labels; states are matched by index",
                )
            )
        threshold = float(params.get("min_probability", 0.0))
        features = []
        omitted = 0
        for cell, probability in enumerate(belief):
            if probability < threshold:
                omitted += 1
                continue
            feature = index.feature(cell)
            feature["id"] = index.label(cell)
            feature["properties"] = {
                "cell": cell,
                "label": index.label(cell),
                **({"state": labels[cell]} if labels else {}),
                "probability": probability,
            }
            features.append(feature)
        document = {
            "type": "FeatureCollection",
            "features": features,
            "gnn_connector": {
                "factor": name,
                "belief": basis,
                "graph_id": cir.graph_id,
                "index": index.declaration(),
                "index_hash": index_hash(index),
            },
        }
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-GEOJSON-MODEL",
                LossSeverity.INFO,
                "only the belief over the spatial factor is drawn; the generative model stays "
                "in CIR",
            )
        )
        if omitted:
            loss.add(
                LossItem(
                    "LOSS-GEOJSON-THRESHOLD",
                    LossSeverity.INFO,
                    f"{omitted} cell(s) below min_probability {threshold} omitted",
                )
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            artifacts=[Artifact("beliefs.geojson", MEDIA_TYPE, pretty_json(document))],
            loss=loss,
            data={"factor": name, "belief": basis, "cells": len(features)},
        ).settle()

    @staticmethod
    def _factor(cir: CIRGraph, size: int, wanted: Any) -> Any:
        for node in cir.variables():
            domain = node.get("domain") or {}
            if node.get("role") != Role.HIDDEN_STATE.value or domain.get("type") != "categorical":
                continue
            if wanted is not None and node.get("name") != wanted:
                continue
            if domain.get("size") == size:
                return node
        return None

    @staticmethod
    def _belief(cir: CIRGraph, factor: str, given: Any) -> tuple[list[float] | None, str]:
        if given is not None:
            return [float(p) for p in given], "params.belief"
        for node in cir.nodes_of(NodeKind.DISTRIBUTION):
            if node.get("family") != "D":
                continue
            targets = {e.target for e in cir.out_edges(node.id)}
            if f"v:{factor}" in targets or node.get("name") in ("D", f"D_{factor}"):
                values = node.get("values")
                if isinstance(values, list) and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
                ):
                    return [float(v) for v in values], str(node.get("name"))
        return None, ""


def _check_belief(belief: list[float], size: int) -> str | None:
    if len(belief) != size:
        return f"belief has {len(belief)} entries for {size} cells"
    if any(not math.isfinite(p) or p < 0 for p in belief):
        return "belief entries are finite and non-negative"
    if abs(sum(belief) - 1.0) > 1e-6:
        return f"belief sums to {sum(belief)}, not 1"
    return None


def validate_geojson(document: Mapping[str, Any]) -> list[str]:
    """Structural RFC 7946 problems of a FeatureCollection this connector wrote."""
    problems: list[str] = []
    try:
        read = read_geojson(json.dumps(document).encode("utf-8"), "name")
    except GeoJsonError as exc:
        return [str(exc)]
    problems.extend(d.message for d in read.problems)
    for feature in document.get("features") or []:
        rings = (feature.get("geometry") or {}).get("coordinates") or []
        for ring in rings[:1]:
            area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in itertools.pairwise(ring))
            if area <= 0:
                problems.append(f"{feature.get('id')}: exterior ring is not counter-clockwise")
    return problems
