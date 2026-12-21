"""Load and apply the published JSON Schemas in ``spec/`` (GC-MAN-001).

``spec/`` at the repository root is the single source. Wheels carry a copy at
``gnn_connector/_schemas`` (hatch ``force-include``); editable installs read
the repository directory directly.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMA_NAMES = (
    "approval",
    "attestation",
    "autoprotocol",
    "capability-catalog",
    "cir",
    "cir-annotations",
    "connector-manifest",
    "gnn-record",
    "gnn-render",
    "jspsych-timeline",
    "loss-report",
    "mapping-profile",
    "observation",
    "roadmap",
    "trust-profile",
)


def schema_dir() -> Path:
    here = Path(__file__).resolve().parent.parent
    packaged = here / "_schemas"
    if packaged.is_dir():
        return packaged
    repo = here.parent.parent / "spec"
    if repo.is_dir():
        return repo
    raise FileNotFoundError("GNN-Connector schemas not found (expected _schemas/ or spec/)")


@cache
def load_schema(name: str) -> dict[str, Any]:
    if name not in SCHEMA_NAMES:
        raise KeyError(f"unknown schema {name!r}")
    path = schema_dir() / f"{name}.schema.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


@cache
def _published_schemas() -> Registry[Any]:
    registry: Registry[Any] = Registry()
    return registry.with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in map(load_schema, SCHEMA_NAMES)
    )


@cache
def validator(name: str) -> Draft202012Validator:
    schema = load_schema(name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, registry=_published_schemas())


@cache
def retained_run_validator() -> Draft202012Validator:
    """Validate the evidence extension even outside a complete attestation."""
    schema = load_schema("attestation")["properties"]["gnn_run"]
    return Draft202012Validator(schema, registry=_published_schemas())


def schema_errors(name: str, instance: Any) -> list[str]:
    """Human-readable schema violations, sorted for determinism."""
    errors = validator(name).iter_errors(instance)
    return sorted(
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors
    )
