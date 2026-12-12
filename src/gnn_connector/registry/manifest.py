"""Connector manifests: load, validate, hash (SPEC 6, GC-MAN-001..005)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import content_hash
from gnn_connector.core.schemas import schema_errors
from gnn_connector.registry.options import OptionsSpec, options_problems
from gnn_connector.runtime.lease import RateLimit
from gnn_connector.safety.classes import SafetyClass

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "data" / "manifests"
HOST_LICENSE = "Apache-2.0"

# Licenses compatible with distributing the connector inside an Apache-2.0 host.
COMPATIBLE_LICENSES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
        "CC-BY-4.0",
        "PSF-2.0",
        "Zlib",
        "N/A (open standard)",
    }
)


class ManifestError(ValueError):
    def __init__(self, source: str, problems: list[str]) -> None:
        super().__init__(f"{source}: " + "; ".join(problems))
        self.source = source
        self.problems = problems


@dataclass(frozen=True)
class ConnectorManifest:
    data: dict[str, Any] = field(repr=False)
    source: str = "<memory>"

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def version(self) -> str:
        return str(self.data["version"])

    @property
    def family(self) -> str:
        return str(self.data["family"])

    @property
    def status(self) -> str:
        return str(self.data["status"])

    @property
    def safety_class(self) -> SafetyClass:
        return SafetyClass(self.data["safety_class"])

    def safety_class_for(self, direction: str) -> SafetyClass:
        by_direction = self.data.get("safety_class_by_direction", {})
        return SafetyClass(by_direction.get(direction, self.data["safety_class"]))

    @property
    def directions(self) -> tuple[str, ...]:
        return tuple(self.data["directions"])

    @property
    def patterns(self) -> tuple[str, ...]:
        return tuple(self.data["patterns"])

    @property
    def model_kinds(self) -> tuple[str, ...]:
        return tuple(self.data.get("model_kinds", []))

    @property
    def runtime(self) -> dict[str, Any]:
        return dict(self.data["runtime"])

    @property
    def rate_limit(self) -> RateLimit | None:
        """``runtime.rate_limit``: the budget its network operations draw from (SPEC 13.1)."""
        data = self.data["runtime"].get("rate_limit")
        return None if data is None else RateLimit.from_dict(data, source="manifest")

    @property
    def tool_requirements(self) -> list[dict[str, Any]]:
        return list(self.data["upstream"].get("tool_requirements", []))

    def fidelity(self, direction: str, model_kind: str | None = None) -> Level | None:
        entry = self.data["fidelity"].get(direction)
        if entry is None:
            return None
        if model_kind and model_kind in entry.get("per_model_kind", {}):
            return Level(entry["per_model_kind"][model_kind])
        return Level(entry["level"])

    @property
    def options(self) -> OptionsSpec:
        """Declared ``Options.params`` schema and profiles (unchecked when undeclared)."""
        return OptionsSpec.from_manifest(self.id, self.data)

    @property
    def hash(self) -> str:
        return content_hash(self.data)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "family": self.family,
            "status": self.status,
            "display_name": self.data["display_name"],
            "patterns": list(self.patterns),
            "directions": list(self.directions),
            "safety_class": self.safety_class.value,
            "license": self.data["license"],
            "manifest_hash": self.hash,
        }


def validate_manifest(data: dict[str, Any]) -> tuple[list[str], list[Diagnostic]]:
    """Return (blocking problems, non-blocking diagnostics)."""
    problems = schema_errors("connector-manifest", data)
    notes: list[Diagnostic] = []
    if problems:
        return problems, notes
    if (
        data["safety_class"] == SafetyClass.S3.value
        or "S3" in data.get("safety_class_by_direction", {}).values()
    ):
        problems.append("safety class S3 is not implementable in this project (GC-SAF-003)")
    if (
        "ingest" in data["directions"]
        and ConnectorManifest(data).safety_class_for("ingest") is SafetyClass.S2
    ):
        problems.append(
            "ingest resolves to safety class S2; S2 ingest is not supported by policy "
            "(SPEC 13.1: an ingest is read-only external input): declare "
            "safety_class_by_direction.ingest S0 or S1"
        )
    network = data["runtime"].get("network", "none")
    if network == "read" and "rate_limit" not in data["runtime"]:
        problems.append(
            "runtime.network: read needs runtime.rate_limit (SPEC 13.1: S1 network access "
            "is allowed with allowlist and rate limits): declare the upstream's documented "
            "limit, or a conservative one, and its basis"
        )
    if network != "read" and "rate_limit" in data["runtime"]:
        problems.append("runtime.rate_limit declared without runtime.network: read")
    for direction in data["fidelity"]:
        if direction not in data["directions"]:
            problems.append(f"fidelity declared for undeclared direction {direction!r}")
    for direction in data["directions"]:
        if direction in ("import", "export") and direction not in data["fidelity"]:
            problems.append(f"direction {direction!r} declares no fidelity (GC-FID-001)")
    options = data.get("options")
    if options is not None:
        problems.extend(options_problems(options))
        undeclared = set(data.get("mapping_profiles", [])) - set(options.get("profiles", []))
        if undeclared:
            problems.append(f"options.profiles misses mapping profiles {sorted(undeclared)}")
    if "dispatch" in data["directions"] and "S2" not in (
        data["safety_class"],
        data.get("safety_class_by_direction", {}).get("dispatch"),
    ):
        problems.append("dispatch requires safety class S2 for that direction")
    for key in ("license", "data_license"):
        value = data.get(key)
        if value and value not in COMPATIBLE_LICENSES:
            notes.append(
                warning(
                    "GC-MAN-005",
                    f"{key} {value!r} is not on the compatibility list for an {HOST_LICENSE} host; "
                    "review before distribution",
                )
            )
    return problems, notes


def load_manifest(path: Path) -> ConnectorManifest:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ManifestError(str(path), [str(exc)]) from exc
    if not isinstance(data, dict):
        raise ManifestError(str(path), ["manifest must be a mapping"])
    problems, _ = validate_manifest(data)
    if problems:
        raise ManifestError(str(path), problems)
    return ConnectorManifest(data, str(path))


def manifest_diagnostics(data: dict[str, Any]) -> list[Diagnostic]:
    problems, notes = validate_manifest(data)
    return [error("GC-MAN-001", p) for p in problems] + notes
