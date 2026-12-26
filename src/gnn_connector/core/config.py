"""Configuration: defaults <- project ``gnn-connector.yaml`` <- environment <- CLI (SPEC 14.6)."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.core.admission import ResourceBounds
from gnn_connector.runtime.lease import LeaseLimits, RateLimit
from gnn_connector.safety.classes import SafetyClass, SafetyPolicy

PROJECT_FILE = "gnn-connector.yaml"
ENV_PREFIX = "GNN_CONNECTOR_"

DEFAULTS: dict[str, Any] = {
    "network": {"default": "deny", "allow": []},
    "safety": {"max_class": "S1", "s2_requires_approval": True},
    "trust": {"profile": "default"},
    "leases": {"cpu_seconds": 120, "memory_mb": 2048, "wall_seconds": 300},
    "limits": {"max_nodes": 100000, "max_bytes": 64 * 1024 * 1024},
    "provenance": {"format": ["prov-jsonld", "rocrate"], "sign": None},
    "approvals": {"keys_file": None},
    "output": {"root": "output/gnn-connector"},
    "seed": 0,
    "workers": 1,
}

# Environment overrides: GNN_CONNECTOR_SAFETY_MAX_CLASS=S2 -> safety.max_class
_ENV_KEYS = {
    "SAFETY_MAX_CLASS": ("safety", "max_class"),
    "TRUST_PROFILE": ("trust", "profile"),
    "OUTPUT_ROOT": ("output", "root"),
    "APPROVAL_KEYS_FILE": ("approvals", "keys_file"),
    "SEED": ("seed",),
    "WORKERS": ("workers",),
}


def _merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(
    project_dir: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULTS)
    path = (project_dir or Path.cwd()) / PROJECT_FILE
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: invalid YAML: {exc}") from exc
        data = loaded or {}
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: config must be a mapping")
        block = data.get("gnn_connector") or data
        if not isinstance(block, Mapping):
            raise ValueError(f"{path}: gnn_connector config must be a mapping")
        _merge(config, block)
    env = os.environ if environ is None else environ
    for suffix, keys in _ENV_KEYS.items():
        value = env.get(ENV_PREFIX + suffix)
        if value is None:
            continue
        target = config
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = int(value) if keys in (("seed",), ("workers",)) else value
    if overrides:
        _merge(config, overrides)
    return config


def safety_policy(config: Mapping[str, Any]) -> SafetyPolicy:
    safety = config["safety"]
    network = config["network"]
    run_wide, per_connector = operator_rate_limits(network)
    return SafetyPolicy(
        max_class=SafetyClass(safety["max_class"]),
        s2_requires_approval=bool(safety["s2_requires_approval"]),
        network_default=str(network["default"]),
        network_allow=tuple(network.get("allow", [])),
        rate_limit=run_wide,
        rate_limits=per_connector,
    )


def operator_rate_limits(
    network: Mapping[str, Any],
) -> tuple[RateLimit | None, dict[str, RateLimit]]:
    """``network.rate_limit`` (every connector) and ``network.rate_limits.<id>``
    (one connector): operator budgets, which only tighten a manifest's (SPEC 13.1).
    Raises ``ValueError`` naming the bad key."""
    run_wide = None
    if network.get("rate_limit") is not None:
        try:
            run_wide = RateLimit.from_dict(network["rate_limit"], source="operator")
        except ValueError as exc:
            raise ValueError(f"network.rate_limit: {exc}") from exc
    entries = network.get("rate_limits") or {}
    if not isinstance(entries, Mapping):
        raise ValueError("network.rate_limits must map connector ids to rate limits")
    per_connector: dict[str, RateLimit] = {}
    for connector_id, data in entries.items():
        try:
            per_connector[str(connector_id)] = RateLimit.from_dict(data, source="operator")
        except ValueError as exc:
            raise ValueError(f"network.rate_limits.{connector_id}: {exc}") from exc
    return run_wide, per_connector


def lease_limits(config: Mapping[str, Any]) -> LeaseLimits:
    return LeaseLimits.from_dict(config["leases"])


def resource_bounds(config: Mapping[str, Any]) -> ResourceBounds:
    leases, limits = config["leases"], config["limits"]
    return ResourceBounds(
        cpu_seconds=float(leases["cpu_seconds"]),
        memory_mb=float(leases["memory_mb"]),
        max_nodes=int(limits["max_nodes"]),
    )
