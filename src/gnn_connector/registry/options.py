"""Typed connector options: the manifest's ``options`` block (GC-MAN-001).

A manifest declares what ``Options.params`` may hold as a JSON Schema
(draft 2020-12) object, and which ``Options.profile`` values it accepts::

    options:
      profiles: [bpmn.skeleton, bpmn.reactive]
      params:
        type: object
        additionalProperties: false
        properties:
          factor: {type: string, description: hidden-state factor to draw}
          sidecar: {x-python-type: bytes | str, description: exported CIR sidecar}

Values that are not JSON (sidecar bytes, CIR graphs, artifacts, paths) declare
``x-python-type`` (``T``, ``list[T]`` or alternatives joined by ``|``, with
``T`` one of :data:`PYTHON_TYPES`); they are checked here with ``isinstance``
and skipped by the JSON Schema validation. The API refuses unknown or
ill-typed params with ``failed`` and a ``GC-API-02x`` diagnostic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.results import Artifact

PYTHON_TYPE_KEY = "x-python-type"
PYTHON_TYPES: dict[str, type] = {
    "bytes": bytes,
    "str": str,
    "Path": Path,
    "CIRGraph": CIRGraph,
    "Artifact": Artifact,
}
UNKNOWN_PARAM = "GC-API-020"
BAD_PARAM = "GC-API-021"
UNKNOWN_PROFILE = "GC-API-022"


def _alternatives(spec: str) -> list[tuple[bool, type]]:
    """``"bytes | str"`` -> [(False, bytes), (False, str)]; ``list[T]`` -> (True, T)."""
    out = []
    for part in (p.strip() for p in spec.split("|")):
        listed = part.startswith("list[") and part.endswith("]")
        name = part[5:-1].strip() if listed else part
        if name not in PYTHON_TYPES:
            raise ValueError(f"unknown {PYTHON_TYPE_KEY} {name!r}; use {sorted(PYTHON_TYPES)}")
        out.append((listed, PYTHON_TYPES[name]))
    return out


def python_type_matches(spec: str, value: Any) -> bool:
    for listed, kind in _alternatives(spec):
        if listed and isinstance(value, list) and all(isinstance(v, kind) for v in value):
            return True
        if not listed and isinstance(value, kind):
            return True
    return False


def options_problems(options: Mapping[str, Any]) -> list[str]:
    """Problems with a manifest's ``options`` block beyond its JSON Schema shape."""
    params = options.get("params")
    if params is None:
        return []
    problems = []
    try:
        Draft202012Validator.check_schema(params)
    except SchemaError as exc:
        problems.append(f"options.params is not a valid JSON Schema: {exc.message}")
    for key, prop in (params.get("properties") or {}).items():
        if isinstance(prop, Mapping) and PYTHON_TYPE_KEY in prop:
            try:
                _alternatives(str(prop[PYTHON_TYPE_KEY]))
            except ValueError as exc:
                problems.append(f"options.params.{key}: {exc}")
    return problems


@dataclass(frozen=True)
class OptionsSpec:
    """A connector's declared options; ``params`` None means undeclared (unchecked)."""

    connector: str
    params: Mapping[str, Any] | None
    profiles: tuple[str, ...] | None

    @classmethod
    def from_manifest(cls, connector: str, data: Mapping[str, Any]) -> OptionsSpec:
        block = data.get("options")
        if block is None:
            return cls(connector, None, None)
        profiles = block.get("profiles")
        return cls(connector, block.get("params"), tuple(profiles) if profiles is not None else ())

    @property
    def declared(self) -> bool:
        return self.params is not None

    def properties(self) -> dict[str, Mapping[str, Any]]:
        return dict((self.params or {}).get("properties") or {})

    def property(self, key: str) -> Mapping[str, Any] | None:
        return self.properties().get(key)

    def python_type(self, key: str) -> str | None:
        prop = self.property(key)
        return str(prop[PYTHON_TYPE_KEY]) if prop and PYTHON_TYPE_KEY in prop else None

    def check(self, params: Mapping[str, Any], profile: str | None = None) -> list[Diagnostic]:
        """Diagnostics for unknown profiles and unknown or ill-typed params."""
        out: list[Diagnostic] = []
        profiles = self.profiles
        if profiles is not None and profile is not None and profile not in profiles:
            accepted = ", ".join(profiles) or "none"
            out.append(
                error(
                    UNKNOWN_PROFILE,
                    f"{self.connector} has no profile {profile!r} (accepted: {accepted})",
                    repair_hint=f"see `gnn-connector describe {self.connector}`",
                )
            )
        if not self.declared:
            return out
        properties = self.properties()
        closed = (self.params or {}).get("additionalProperties") is False
        known = ", ".join(sorted(properties)) or "none"
        json_part: dict[str, Any] = {}
        for key, value in params.items():
            prop = properties.get(key)
            if prop is None:
                if closed:
                    out.append(
                        error(
                            UNKNOWN_PARAM,
                            f"{self.connector} has no parameter {key!r} (known: {known})",
                            repair_hint=f"see `gnn-connector describe {self.connector}`",
                        )
                    )
                    continue
                json_part[key] = value
                continue
            if value is None:
                continue  # an explicit None means "not given", as connectors read it
            spec = prop.get(PYTHON_TYPE_KEY)
            if spec is None:
                json_part[key] = value
                continue
            if not python_type_matches(str(spec), value):
                out.append(
                    error(
                        BAD_PARAM,
                        f"parameter {key!r} of {self.connector} must be {spec}, "
                        f"not {type(value).__name__}",
                    )
                )
            json_part[key] = None  # checked above; its schema carries no JSON type
        if self.params is not None:
            validator = Draft202012Validator(dict(self.params))
            for problem in sorted(validator.iter_errors(json_part), key=lambda e: list(e.path)):
                where = ".".join(str(p) for p in problem.absolute_path) or "<params>"
                out.append(
                    error(BAD_PARAM, f"parameter {where} of {self.connector}: {problem.message}")
                )
        return out

    def help(self) -> list[str]:
        """One line per parameter: ``name (type): description``."""
        lines = []
        for key, prop in sorted(self.properties().items()):
            kind = prop.get(PYTHON_TYPE_KEY) or prop.get("type") or "any"
            if isinstance(kind, list):
                kind = " | ".join(str(k) for k in kind)
            description = prop.get("description")
            lines.append(f"{key} ({kind})" + (f": {description}" if description else ""))
        return lines

    def describe(self) -> dict[str, Any]:
        return {
            "declared": self.declared,
            "profiles": list(self.profiles or ()),
            "params": dict(self.params) if self.params is not None else None,
            "help": self.help(),
        }
