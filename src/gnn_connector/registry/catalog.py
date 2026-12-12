"""Versioned routing capabilities, read from manifest data without discovering plugins."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gnn_connector.cir.agents import agents_of
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.validate import validate
from gnn_connector.core.diagnostics import Severity
from gnn_connector.core.hashing import content_hash
from gnn_connector.registry.loader import load_registry


def capability_catalog(
    extra_manifests: Sequence[Path] = (), *, graph: CIRGraph | None = None
) -> dict[str, Any]:
    """Export sorted manifests with resolved direction safety and content hashes.

    The executable registry's explicit-manifest precedence is preserved. Factory
    names and tool probes are opaque data. Entry points are never enumerated.
    """
    registry = load_registry(extra_manifests=list(extra_manifests), include_entry_points=False)
    entries = [
        {
            "manifest": manifest.data,
            "manifest_hash": manifest.hash,
            "safety_by_direction": {
                direction: manifest.safety_class_for(direction).value
                for direction in manifest.directions
            },
        }
        for manifest in registry.list()
    ]
    catalog: dict[str, Any] = {
        "schema": "gnn-connector-capabilities/v1",
        "catalog_hash": content_hash(entries),
        "connectors": entries,
    }
    if graph is not None:
        errors = [d for d in validate(graph) if d.severity == Severity.ERROR]
        if errors:
            raise ValueError("; ".join(f"{d.code}: {d.message}" for d in errors))
        catalog["ownership"] = {"graph_id": graph.graph_id, **agents_of(graph).to_dict()}
    return catalog
