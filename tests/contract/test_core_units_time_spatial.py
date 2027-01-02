# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Core unit parsing, time boundaries, discretization schemes and spatial grids."""

from __future__ import annotations

from datetime import timedelta

import pytest

from gnn_connector.core import spatial, units
from gnn_connector.core.spatial import (
    GridWorld,
    LatLonGrid,
    SpatialError,
    geojson_points,
    grid_world_spec,
    index_from_declaration,
    index_hash,
    point,
)
from gnn_connector.core.time import (
    Clock,
    Drift,
    EventDriven,
    FixedStep,
    Instant,
    TimeError,
    discretize_times,
    normalize,
    parse_stamp,
    parse_zone,
    scheme_from_dict,
    to_utc_text,
)
from gnn_connector.core.units import UnitError, UnitRequirement


# --------------------------------------------------------------------- units
def test_bare_prefix_is_refused_while_prefixed_units_still_parse():
    with pytest.raises(UnitError) as error:
        units.parse("da")
    assert error.value.code == "GC-UNIT-001"
    assert units.parse("d").dimension == "time"
    assert units.parse("a").dimension == "time"
    assert units.parse("daL").dimension == "volume"
    assert units.parse("dam").dimension == "length"
    assert units.convert(1.0, "daL", "L").value_out == pytest.approx(10.0)
    assert units.convert(1.0, "dam", "m").value_out == pytest.approx(10.0)


def test_unit_conversions_dimensions_and_aliases():
    converted = units.convert(1.0, "km", "m")
    assert converted.value_out == pytest.approx(1000.0)
    assert converted.to_dict()["factor"] == pytest.approx(1000.0)
    assert units.convert(0.0, "Cel", "K").value_out == pytest.approx(273.15)
    assert units.convert(100.0, "Cel", "Cel").value_out == pytest.approx(100.0)
    assert units.compatible("mL", "L") and not units.compatible("m", "s")
    assert units.resolve("ml").code == "mL"
    with pytest.raises(UnitError) as mismatch:
        units.convert(1.0, "m", "s")
    assert mismatch.value.code == "GC-UNIT-002"
    with pytest.raises(UnitError) as unknown:
        units.resolve("bogus")
    assert unknown.value.code == "GC-UNIT-001"
    assert not units.is_known("bogus")


def test_unit_expressions_errors_and_requirements():
    assert units.parse("m2").dims == units.parse("m").dims ** 2
    assert units.parse("m/s").dims == units.parse("m").dims / units.parse("s").dims
    assert units.parse("{RFU}").dimension == "arbitrary:RFU"
    assert units.parse("1").dimension == "dimensionless"
    with pytest.raises(UnitError) as malformed:
        units.parse("m//s")
    assert malformed.value.code == "GC-UNIT-003"
    with pytest.raises(UnitError, match="offset"):
        units.parse("Cel/min")

    diagnostics = units.check_requirements(
        [
            UnitRequirement("x", "m", "length"),
            UnitRequirement("y", "s", "length"),
            UnitRequirement("z", "bogus", "length"),
        ]
    )
    assert [(d.code, d.message.split(":", 1)[0]) for d in diagnostics] == [
        ("GC-UNIT-002", "y"),
        ("GC-UNIT-001", "z"),
    ]


def test_scoped_alias_extends_without_redefining():
    child = units.REGISTRY.with_aliases("test-scope", {"tick": "s"})
    assert child.resolve("tick").dims == units.REGISTRY.resolve("s").dims
    with pytest.raises(UnitError) as conflict:
        units.REGISTRY.with_aliases("test-scope", {"m": "s"})
    assert conflict.value.code == "GC-UNIT-004"


# ---------------------------------------------------------------------- time
def test_zone_and_stamp_conversion_errors_are_time_errors():
    assert parse_zone("UTC").utcoffset(None) == timedelta(0)
    assert parse_zone("+05:30").utcoffset(None) == timedelta(hours=5, minutes=30)
    with pytest.raises(TimeError):
        parse_zone("local")
    assert to_utc_text("2026-01-01T05:30:00", parse_zone("+05:30")) == "2026-01-01T00:00:00Z"
    with pytest.raises(TimeError):
        parse_stamp("not a stamp")


def test_clock_normalization_applies_drift_and_requires_simulation_epochs():
    clock = Clock(
        zone="+02:00",
        kind="simulation",
        source="simulation",
        epoch="2026-01-01T00:00:00Z",
        drift=Drift(
            reference="instrument",
            offset_s=0.5,
            rate_ppm=1.0,
            measured_at="2026-01-01T00:00:00Z",
        ),
    )
    instant = normalize(10.0, clock)
    assert instant.utc == "2026-01-01T00:00:09.499990Z"
    assert instant.correction_s == pytest.approx(0.50001)
    assert instant.source == "simulation"
    with pytest.raises(TimeError, match="simulation clock"):
        normalize(1.0, Clock())
    with pytest.raises(TimeError):
        normalize(True, clock)
    with pytest.raises(TimeError):
        normalize(float("nan"), clock)
    loaded = Clock.from_dict({"kind": "simulation", "epoch": "2026-01-01T00:00:00Z"})
    assert loaded.source == "simulation"
    with pytest.raises(TimeError):
        Clock.from_dict({"kind": "wall", "unexpected": 1})


def test_fixed_step_uses_scale_aware_float_boundaries():
    hundredths = FixedStep("1970-01-01T00:00:00Z", 0.1)
    assert hundredths.steps([Instant("x", 0.3, "simulation", 0.3)]) == [3]

    seconds = FixedStep("1970-01-01T00:00:00Z", 1.0)
    assert seconds.steps([Instant("x", 0.9999999995, "simulation", 0.9999999995)]) == [0]
    assert seconds.steps([Instant("x", 1.0, "simulation", 1.0)]) == [1]
    with pytest.raises(TimeError, match="before"):
        seconds.steps([Instant("x", -0.5, "simulation", -0.5)])

    tight = FixedStep("1970-01-01T00:00:00Z", 1e-9)
    assert tight.steps([Instant("x", 3e-9, "simulation", 3e-9)]) == [3]


def test_event_driven_scheme_and_discretize_times():
    scheme = EventDriven()
    instants = [
        Instant("x", 2.0, "simulation", 2.0),
        Instant("x", 1.0, "simulation", 1.0),
        Instant("x", 2.0, "simulation", 2.0),
    ]
    assert scheme.steps(instants) == [1, 0, 1]
    assert discretize_times(
        ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z", "2026-01-01T00:00:00Z"],
        EventDriven(),
    ) == [0, 1, 0]
    assert isinstance(
        scheme_from_dict({"kind": "fixed_step", "start": "1970-01-01T00:00:00Z", "step_s": 1}),
        FixedStep,
    )
    assert isinstance(scheme_from_dict({"kind": "event_driven"}), EventDriven)
    with pytest.raises(TimeError):
        scheme_from_dict({"kind": "unknown"})


# ------------------------------------------------------------------- spatial
def test_points_grid_world_and_boundary_snapping():
    assert point([1, 2]) == (1.0, 2.0)
    assert point({"lat": 10, "lon": 20}) == (10.0, 20.0)
    with pytest.raises(SpatialError):
        point([1])
    with pytest.raises(SpatialError):
        point({"x": True, "y": 0})

    grid = GridWorld(8, 8, cell_size=0.1)
    assert grid.cell((0.0, 0.0)) == 0
    assert grid.cell((0.7, 0.7)) == 63
    assert grid.label(63) == "r7c7"
    assert grid.neighbour(0, "north") == 8
    assert grid.neighbour(63, "east") is None
    with pytest.raises(SpatialError):
        grid.cell((1.0, 0.0))


def test_latlon_grid_float_boundaries_and_scale_aware_sizes():
    grid = LatLonGrid(0.1, 0.0, 0.0, 0.8, 0.8)
    assert grid.rows == 8 and grid.cols == 8 and grid.size == 64
    assert grid.cell((0.7, 0.7)) == 63
    assert grid.cell((0.8, 0.8)) == 63
    assert grid.bounds(63) == pytest.approx((0.7, 0.7, 0.8, 0.8))
    assert grid.label(63) == "r7c7"
    feature = grid.feature(63)
    assert feature["geometry"]["type"] == "Polygon"
    assert feature["properties"] == {"cell": 63, "label": "r7c7"}
    with pytest.raises(SpatialError):
        grid.cell((0.81, 0.5))

    tiny = LatLonGrid(1e10, 0.0, 0.0, 1.0, 1.0)
    assert tiny.rows == 1 and tiny.cols == 1 and tiny.size == 1
    assert tiny.cell((0.5, 0.5)) == 0


def test_geojson_points_and_index_declarations():
    document = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [10, 20]},
                "properties": {"a": 1},
            },
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
                "properties": {},
            },
            "not a feature",
        ],
    }
    points, skipped = geojson_points(document)
    assert points == [((20.0, 10.0), {"a": 1})]
    assert skipped == 2
    with pytest.raises(SpatialError):
        geojson_points({"type": "Point", "coordinates": [200, 0]})

    index = index_from_declaration({"kind": "grid_world", "width": 2, "height": 3})
    assert isinstance(index, GridWorld) and index.size == 6
    assert index_hash(index).startswith("sha256:")
    with pytest.raises(SpatialError, match="unknown spatial index"):
        index_from_declaration({"kind": "unknown"})
    with pytest.raises(SpatialError, match="h3 library"):
        index_from_declaration({"kind": "h3"})
    with pytest.raises(SpatialError, match="grid_world"):
        index_from_declaration({"kind": "grid_world"})
    assert spatial.MOVES["stay"] == (0, 0)
    with pytest.raises(SpatialError, match="is not a number"):
        index_from_declaration({"kind": "grid_world", "width": True, "height": 2})
    with pytest.raises(SpatialError, match="is not a number"):
        index_from_declaration({"kind": "grid_world", "width": 2, "height": False})
    with pytest.raises(SpatialError, match="is not a number"):
        index_from_declaration(
            {"kind": "grid_world", "width": 2, "height": 2, "cell_size": True}
        )


def test_grid_world_spec_checks_moves_and_start():
    spec = grid_world_spec(GridWorld(2, 2), start=0)
    assert spec.states == ["r0c0", "r0c1", "r1c0", "r1c1"]
    assert spec.actions == ["stay", "north", "south", "east", "west"]
    assert spec.d == [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(SpatialError, match="unknown moves"):
        grid_world_spec(GridWorld(2, 2), moves=("jump",))
    with pytest.raises(SpatialError, match="start cell"):
        grid_world_spec(GridWorld(2, 2), start=4)
