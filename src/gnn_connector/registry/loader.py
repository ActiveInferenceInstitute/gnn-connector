"""Connector registry: built-ins, entry points, explicit paths (SPEC 6.3, 5.12).

Resolution order: explicit manifest path, workspace (built-in package data),
installed entry points (group ``gnn_connector.connectors``). Each loaded
manifest is hashed; the registry records every load in ``load_log``.

A connector is registered by its manifest alone: the manifest's ``factory``
(``module:Class``) names the implementation, and a manifest without one is a
planned connector. Adding a connector never edits this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from gnn_connector.connectors.base import Connector
from gnn_connector.registry.manifest import MANIFEST_DIR, ConnectorManifest, load_manifest

ENTRY_POINT_GROUP = "gnn_connector.connectors"

PLANNED_FACTORY = "gnn_connector.connectors.planned:PlannedConnector"


def builtin_factories(manifest_dir: Path = MANIFEST_DIR) -> dict[str, str]:
    """Connector id -> ``module:Class`` for every built-in manifest with a factory."""
    out: dict[str, str] = {}
    for path in sorted(manifest_dir.glob("*.yaml")):
        manifest = load_manifest(path)
        factory = manifest.data.get("factory")
        if factory:
            out[manifest.id] = str(factory)
    return out


# Back-compatible view of the built-ins, derived from the manifests.
BUILTINS: dict[str, str] = builtin_factories()


class RegistryError(LookupError):
    pass


def _factory(spec: str) -> Callable[[ConnectorManifest], Connector]:
    module_name, _, attr = spec.partition(":")
    factory: Callable[[ConnectorManifest], Connector] = getattr(
        importlib.import_module(module_name), attr
    )
    return factory


@dataclass
class Registry:
    manifests: dict[str, ConnectorManifest] = field(default_factory=dict)
    factories: dict[str, str] = field(default_factory=dict)
    load_log: list[dict[str, Any]] = field(default_factory=list)
    _instances: dict[str, Connector] = field(default_factory=dict, repr=False)

    def register(self, manifest: ConnectorManifest, factory: str, origin: str) -> None:
        if manifest.id in self.manifests:
            raise RegistryError(f"connector {manifest.id!r} registered twice")
        self.manifests[manifest.id] = manifest
        self.factories[manifest.id] = factory
        self.load_log.append(
            {
                "id": manifest.id,
                "version": manifest.version,
                "origin": origin,
                "manifest_hash": manifest.hash,
                "source": manifest.source,
            }
        )

    def get(self, connector_id: str) -> Connector:
        if connector_id not in self.manifests:
            known = ", ".join(sorted(self.manifests))
            raise RegistryError(f"unknown connector {connector_id!r}; known: {known}")
        if connector_id not in self._instances:
            factory = _factory(self.factories[connector_id])
            self._instances[connector_id] = factory(self.manifests[connector_id])
        return self._instances[connector_id]

    def resolve(self, connector_id: str, version: str | None = None) -> ConnectorManifest:
        manifest = self.manifests.get(connector_id)
        if manifest is None:
            raise RegistryError(f"unknown connector {connector_id!r}")
        if version is not None and manifest.version != version:
            raise RegistryError(f"{connector_id} is {manifest.version}, not {version}")
        return manifest

    def list(
        self,
        *,
        family: str | None = None,
        pattern: str | None = None,
        safety: str | None = None,
        license_id: str | None = None,
        status: str | None = None,
    ) -> list[ConnectorManifest]:
        out = []
        for manifest in sorted(self.manifests.values(), key=lambda m: m.id):
            if family and manifest.family != family:
                continue
            if pattern and pattern not in manifest.patterns:
                continue
            if safety and manifest.safety_class.value != safety:
                continue
            if license_id and manifest.data["license"] != license_id:
                continue
            if status and manifest.status != status:
                continue
            out.append(manifest)
        return out


def load_registry(
    *,
    extra_manifests: list[Path] | None = None,
    include_entry_points: bool = True,
    manifest_dir: Path = MANIFEST_DIR,
) -> Registry:
    registry = Registry()
    for path in extra_manifests or []:
        manifest = load_manifest(path)
        factory = manifest.data.get("factory")
        if not factory:
            raise RegistryError(f"{path}: no factory for {manifest.id}")
        registry.register(manifest, str(factory), "explicit")
    for path in sorted(manifest_dir.glob("*.yaml")):
        manifest = load_manifest(path)
        if manifest.id in registry.manifests:
            continue
        factory = manifest.data.get("factory")
        if factory:
            registry.register(manifest, str(factory), "builtin")
        else:  # planned connectors: manifest only
            registry.register(manifest, PLANNED_FACTORY, "builtin-planned")
    if include_entry_points:
        for entry in metadata.entry_points(group=ENTRY_POINT_GROUP):
            target = entry.load()
            manifest_path = target.manifest_path() if hasattr(target, "manifest_path") else None
            if manifest_path is None:
                continue
            loaded = load_manifest(Path(manifest_path))
            if loaded.id not in registry.manifests:
                registry.register(loaded, entry.value, f"entry-point:{entry.name}")
    return registry
