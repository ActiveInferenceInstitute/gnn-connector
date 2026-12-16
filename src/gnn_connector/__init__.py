"""GNN-Connector: typed connectors between Generalized Notation Notation and other systems.

Importing the package is light. The public API lives in :mod:`gnn_connector.interfaces.api`
and is re-exported lazily here.
"""

from __future__ import annotations

from typing import Any

__version__ = "2026.12.16"

_API = {
    "registry",
    "capability_catalog",
    "describe",
    "admit",
    "import_",
    "export",
    "roundtrip",
    "load_model",
    "load_any",
    "ModelSource",
    "ingest",
    "lower",
    "validate_target",
    "attest",
}

__all__ = ["__version__", *sorted(_API)]


def __getattr__(name: str) -> Any:
    if name in _API:
        from gnn_connector.interfaces import api

        return getattr(api, name)
    raise AttributeError(f"module 'gnn_connector' has no attribute {name!r}")
