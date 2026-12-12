"""Compatibility shim: the unit registry lives in :mod:`gnn_connector.core.units` (SPEC 24.2)."""

from __future__ import annotations

from gnn_connector.core.units import (
    ALIASES,
    REGISTRY,
    REGISTRY_VERSION,
    UNITS,
    Conversion,
    Dimension,
    Unit,
    UnitError,
    UnitRegistry,
    UnitRequirement,
    compatible,
    convert,
    is_known,
    resolve,
)

__all__ = [
    "ALIASES",
    "REGISTRY",
    "REGISTRY_VERSION",
    "UNITS",
    "Conversion",
    "Dimension",
    "Unit",
    "UnitError",
    "UnitRegistry",
    "UnitRequirement",
    "compatible",
    "convert",
    "is_known",
    "resolve",
]
