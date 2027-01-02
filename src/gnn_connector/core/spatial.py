"""Spatial service (SPEC 24.5, issue #22): grid worlds and lat/lon square grids.

Both indexes are dependency-free and deterministic: a point maps to one cell,
cells are numbered row-major from the south-west (lat/lon) or the origin
(grid world), and every index is declared as data with a content hash.

* :class:`GridWorld`: planar ``width x height`` cells of ``cell_size`` from an
  ``origin``; :func:`grid_world_spec` turns it into a single-factor discrete
  model (moves, walls) for :func:`gnn_connector.cir.builders.build_discrete_model`.
* :class:`LatLonGrid`: square cells of ``cell_deg`` degrees over a bounding box
  (equirectangular: cells are not equal-area; declare a small box or accept it).
* :func:`geojson_points`: points from GeoJSON ``Point`` and ``MultiPoint``
  features (``[lon, lat]``), other geometries counted as skipped.

Extension point: H3 and S2 cells need third-party libraries the parent process
does not load. :func:`register_index` adds an index kind (for example one that
runs the library in a lease); until one is registered, declaring ``h3`` or
``s2`` is refused rather than approximated.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from gnn_connector.core.hashing import content_hash

Point = tuple[float, float]


class SpatialError(ValueError):
    """A point outside an index, or an index that cannot be built."""


class SpatialIndex(Protocol):
    @property
    def kind(self) -> str: ...

    @property
    def size(self) -> int: ...

    def cell(self, point: Point) -> int: ...

    def label(self, cell: int) -> str: ...

    def declaration(self) -> dict[str, Any]: ...


def _finite(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpatialError(f"{what}: {value!r} is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise SpatialError(f"{what}: {value!r} is not finite")
    return number


def point(raw: Any) -> Point:
    """``[x, y]`` / ``{x, y}`` (grid world) or ``{lat, lon}`` (lat/lon grid, kept as lat, lon)."""
    if isinstance(raw, Mapping):
        if "lat" in raw and "lon" in raw:
            return _finite(raw["lat"], "lat"), _finite(raw["lon"], "lon")
        if "x" in raw and "y" in raw:
            return _finite(raw["x"], "x"), _finite(raw["y"], "y")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return _finite(raw[0], "point[0]"), _finite(raw[1], "point[1]")
    raise SpatialError(f"{raw!r} is not a point ([x, y], {{x, y}} or {{lat, lon}})")


def _snap(value: float) -> float:
    """Snap a quotient within a few ULPs of an integer (scale-aware float boundary)."""
    if not math.isfinite(value):
        return value
    nearest = round(value)
    return float(nearest) if abs(value - nearest) <= 16 * math.ulp(value) else value


def _row_col(offset_a: float, offset_b: float, size: float, rows: int, cols: int) -> int:
    row, col = math.floor(_snap(offset_a / size)), math.floor(_snap(offset_b / size))
    if not (0 <= row < rows and 0 <= col < cols):
        raise SpatialError("point outside the index")
    return row * cols + col


@dataclass(frozen=True)
class GridWorld:
    width: int
    height: int
    cell_size: float = 1.0
    origin: Point = (0.0, 0.0)
    kind: str = "grid_world"

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1 or not self.cell_size > 0:
            raise SpatialError("grid world: positive width, height and cell_size")

    @property
    def size(self) -> int:
        return self.width * self.height

    def cell(self, point: Point) -> int:
        """Row-major index of the cell holding ``(x, y)``; row 0 is at ``origin``'s y."""
        x, y = point
        return _row_col(
            y - self.origin[1], x - self.origin[0], self.cell_size, self.height, self.width
        )

    def label(self, cell: int) -> str:
        return f"r{cell // self.width}c{cell % self.width}"

    def neighbour(self, cell: int, move: str) -> int | None:
        row, col = divmod(cell, self.width)
        d_row, d_col = MOVES[move]
        row, col = row + d_row, col + d_col
        if 0 <= row < self.height and 0 <= col < self.width:
            return row * self.width + col
        return None

    def declaration(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "width": self.width,
            "height": self.height,
            "cell_size": self.cell_size,
            "origin": list(self.origin),
        }


MOVES: dict[str, tuple[int, int]] = {
    "stay": (0, 0),
    "north": (1, 0),
    "south": (-1, 0),
    "east": (0, 1),
    "west": (0, -1),
}


@dataclass(frozen=True)
class LatLonGrid:
    cell_deg: float
    south: float
    west: float
    north: float
    east: float
    kind: str = "latlon_grid"

    def __post_init__(self) -> None:
        if not self.cell_deg > 0:
            raise SpatialError("lat/lon grid: cell_deg > 0")
        if not (-90 <= self.south < self.north <= 90 and -180 <= self.west < self.east <= 180):
            raise SpatialError("lat/lon grid: south < north within ±90, west < east within ±180")

    @property
    def rows(self) -> int:
        return max(1, math.ceil(_snap((self.north - self.south) / self.cell_deg)))

    @property
    def cols(self) -> int:
        return max(1, math.ceil(_snap((self.east - self.west) / self.cell_deg)))

    @property
    def size(self) -> int:
        return self.rows * self.cols

    def cell(self, point: Point) -> int:
        """Cell of ``(lat, lon)``; the north and east edges belong to the last cells."""
        lat, lon = point
        if not (self.south <= lat <= self.north and self.west <= lon <= self.east):
            raise SpatialError(f"({lat}, {lon}) outside the grid's bounding box")
        row = min(math.floor(_snap((lat - self.south) / self.cell_deg)), self.rows - 1)
        col = min(math.floor(_snap((lon - self.west) / self.cell_deg)), self.cols - 1)
        return row * self.cols + col

    def bounds(self, cell: int) -> tuple[float, float, float, float]:
        """``(south, west, north, east)`` of a cell."""
        if not 0 <= cell < self.size:
            raise SpatialError(f"no cell {cell}")
        row, col = divmod(cell, self.cols)
        south = self.south + row * self.cell_deg
        west = self.west + col * self.cell_deg
        return (
            south,
            west,
            min(south + self.cell_deg, self.north),
            min(west + self.cell_deg, self.east),
        )

    def label(self, cell: int) -> str:
        return f"r{cell // self.cols}c{cell % self.cols}"

    def feature(self, cell: int) -> dict[str, Any]:
        """The cell as a GeoJSON polygon feature."""
        south, west, north, east = self.bounds(cell)
        ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
        return {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"cell": cell, "label": self.label(cell)},
        }

    def declaration(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "cell_deg": self.cell_deg,
            "bbox": [self.south, self.west, self.north, self.east],
        }


IndexFactory = Callable[[Mapping[str, Any]], SpatialIndex]


def _grid_world(data: Mapping[str, Any]) -> SpatialIndex:
    origin = data.get("origin", [0.0, 0.0])
    width, height = data["width"], data["height"]
    cell_size = data.get("cell_size", 1.0)
    # ``_finite`` / ``point`` reject bool; ``int(True)`` is 1, so a JSON boolean
    # would otherwise become a real grid dimension.
    for value, what in ((width, "width"), (height, "height"), (cell_size, "cell_size")):
        if isinstance(value, bool):
            raise SpatialError(f"{what}: {value!r} is not a number")
    return GridWorld(int(width), int(height), float(cell_size), point(origin))


def _latlon(data: Mapping[str, Any]) -> SpatialIndex:
    bbox = data.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise SpatialError("lat/lon grid: bbox is [south, west, north, east]")
    south, west, north, east = (_finite(v, "bbox") for v in bbox)
    return LatLonGrid(_finite(data.get("cell_deg"), "cell_deg"), south, west, north, east)


def _needs_library(name: str) -> IndexFactory:
    def refuse(data: Mapping[str, Any]) -> SpatialIndex:
        raise SpatialError(
            f"{name} cells need the {name} library, which the parent process does not load; "
            f"register an implementation with core.spatial.register_index({name!r}, ...)"
        )

    return refuse


_FACTORIES: dict[str, IndexFactory] = {
    "grid_world": _grid_world,
    "latlon_grid": _latlon,
    "h3": _needs_library("h3"),
    "s2": _needs_library("s2"),
}


def register_index(kind: str, factory: IndexFactory) -> None:
    """Add (or replace a refusing placeholder for) an index kind."""
    _FACTORIES[kind] = factory


def index_from_declaration(data: Mapping[str, Any]) -> SpatialIndex:
    factory = _FACTORIES.get(str(data.get("kind")))
    if factory is None:
        raise SpatialError(
            f"unknown spatial index {data.get('kind')!r}; known: {sorted(_FACTORIES)}"
        )
    try:
        return factory(data)
    except (KeyError, TypeError) as exc:
        raise SpatialError(f"{data.get('kind')}: {exc}") from None


def index_hash(index: SpatialIndex) -> str:
    return content_hash(index.declaration())


def geojson_points(document: Mapping[str, Any]) -> tuple[list[tuple[Point, dict[str, Any]]], int]:
    """``((lat, lon), properties)`` for every point of a FeatureCollection, Feature or geometry,
    and the number of non-point geometries skipped."""
    out: list[tuple[Point, dict[str, Any]]] = []
    skipped = 0

    def geometry(geom: Any, properties: dict[str, Any]) -> None:
        nonlocal skipped
        kind = geom.get("type") if isinstance(geom, Mapping) else None
        coords = geom.get("coordinates") if isinstance(geom, Mapping) else None
        if kind == "Point":
            out.append((_lat_lon(coords), properties))
        elif kind == "MultiPoint" and isinstance(coords, list):
            out.extend((_lat_lon(c), properties) for c in coords)
        elif kind == "GeometryCollection" and isinstance(geom, Mapping):
            for part in geom.get("geometries") or []:
                geometry(part, properties)
        else:
            skipped += 1

    kind = document.get("type")
    if kind == "FeatureCollection":
        features = document.get("features") or []
    elif kind == "Feature":
        features = [document]
    else:
        features = [{"type": "Feature", "geometry": document, "properties": {}}]
    for feature in features:
        if not isinstance(feature, Mapping):
            skipped += 1
            continue
        geometry(feature.get("geometry"), dict(feature.get("properties") or {}))
    return out, skipped


def _lat_lon(coords: Any) -> Point:
    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
        raise SpatialError(f"GeoJSON position {coords!r} is not [lon, lat]")
    lon, lat = _finite(coords[0], "lon"), _finite(coords[1], "lat")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise SpatialError(f"GeoJSON position {coords!r} outside ±90 lat, ±180 lon")
    return lat, lon


def grid_world_spec(
    grid: GridWorld,
    moves: tuple[str, ...] = ("stay", "north", "south", "east", "west"),
    walls: frozenset[int] = frozenset(),
    start: int | None = None,
) -> Any:
    """A single-factor model of moving on ``grid``: blocked moves stay in place.

    Returns a :class:`gnn_connector.cir.builders.DiscreteModelSpec` (states are
    cells ``r<row>c<col>``, actions the moves, ``D`` the start cell if given).
    """
    from gnn_connector.cir.builders import DiscreteModelSpec, transitions_to_b

    unknown = [m for m in moves if m not in MOVES]
    if unknown:
        raise SpatialError(f"unknown moves {unknown}; known: {sorted(MOVES)}")
    targets: dict[tuple[int, int], list[int]] = {}
    for cell in range(grid.size):
        for a, move in enumerate(moves):
            nxt = grid.neighbour(cell, move)
            targets[(cell, a)] = [cell if nxt is None or nxt in walls or cell in walls else nxt]
    b, _ = transitions_to_b(grid.size, len(moves), targets)
    d = None
    if start is not None:
        if not 0 <= start < grid.size or start in walls:
            raise SpatialError(f"start cell {start} is outside the grid or a wall")
        d = [1.0 if c == start else 0.0 for c in range(grid.size)]
    return DiscreteModelSpec(
        states=[grid.label(c) for c in range(grid.size)],
        b=b,
        actions=list(moves),
        d=d,
    )
