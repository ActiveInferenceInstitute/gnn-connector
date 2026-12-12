"""Connector interface and thin defaults (SPEC 5.1-5.11).

Every connector subclasses :class:`Connector`. Methods it does not implement
return ``unsupported`` with a reason; they never raise (SPEC 5.1). Round-trip
comparison is defined by :meth:`Connector.projection`: the view of a CIR graph
that the connector's claimed fidelity level promises to preserve.

The shared pieces live elsewhere and are re-exported here for existing imports:
inputs and options in :mod:`core.sources`, projections in
:mod:`cir.projections`, the round-trip engine in :mod:`core.roundtrip`.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.ops import DiffReport, diff
from gnn_connector.cir.projections import (
    STRUCTURAL_EDGES,
    _label,
    compare_projections,
    generic_projection,
    variable_graph_projection,
)
from gnn_connector.core import roundtrip as _roundtrip
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.fidelity import Level
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.sources import DEFAULT_MAX_BYTES, InputError, Options, Source
from gnn_connector.core.units import UnitRequirement, requirements_from_cir
from gnn_connector.registry.manifest import ConnectorManifest
from gnn_connector.runtime import tools

__all__ = [
    "DEFAULT_MAX_BYTES",
    "STRUCTURAL_EDGES",
    "Connector",
    "InputError",
    "Options",
    "Source",
    "_label",
    "compare_projections",
    "generic_projection",
    "variable_graph_projection",
]


class Connector:
    """Base connector. Subclasses override the directions their manifest declares."""

    def __init__(self, manifest: ConnectorManifest) -> None:
        self.manifest = manifest

    @property
    def id(self) -> str:
        return self.manifest.id

    # -- SPEC 5.2 ---------------------------------------------------------
    def tool_status(self) -> list[dict[str, Any]]:
        """Presence of each manifest ``tool_requirements`` entry.

        A requirement naming a pinned tool of :mod:`runtime.tools` is located
        there (``GNN_CONNECTOR_<NAME>``, ``.tools/<name>/``, then ``PATH``);
        any other requirement is a ``PATH`` lookup of its executables.
        """
        out = []
        for tool in self.manifest.tool_requirements:
            spec = tools.for_requirement(tool)
            if spec is not None:
                location = tools.locate(spec)
                found = location.path if location else None
            else:
                found = next((p for e in tool["executables"] if (p := shutil.which(e))), None)
            out.append({"name": tool["name"], "found": found is not None, "path": found})
        return out

    def describe(self) -> OperationResult:
        data = self.manifest.summary()
        data["fidelity"] = self.manifest.data["fidelity"]
        data["model_kinds"] = list(self.manifest.model_kinds)
        data["runtime"] = self.manifest.runtime
        data["tools"] = self.tool_status()
        data["mapping_profiles"] = self.manifest.data.get("mapping_profiles", [])
        data["options"] = self.manifest.options.describe()
        data["self_test"] = self.self_test()
        return OperationResult("describe", self.id, Outcome.OK, data=data)

    def self_test(self) -> str:
        return "unavailable" if any(not t["found"] for t in self.tool_status()) else "ok"

    # -- SPEC 5.3 ---------------------------------------------------------
    def missing_tools(self) -> list[str]:
        return [t["name"] for t in self.tool_status() if not t["found"]]

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        return evaluate(self.manifest, request, missing_tools=self.missing_tools())

    def unit_requirements(self, cir: CIRGraph) -> tuple[UnitRequirement, ...]:
        """Quantities admission checks (SPEC 24.2): CIR ``units`` with their ``quantity``."""
        return requirements_from_cir(cir)

    def network_hosts(self, direction: str, opts: Options | None = None) -> tuple[str, ...]:
        """Hosts one ``direction`` request would contact, read from its options and never
        contacted here (GC-API-010). Admission refuses a host the manifest does not declare
        (``runtime.network``, ``runtime.network_allow``) or the run policy does not allow
        (SPEC 3.4, 13.1). Local connectors contact none; one that reads a remote endpoint
        returns that endpoint's host."""
        return ()

    # -- directions (default: unsupported, never raise) --------------------
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        return OperationResult.unsupported("import", self.id, f"{self.id} does not import")

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        return OperationResult.unsupported("export", self.id, f"{self.id} does not export")

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        return OperationResult.unsupported("ingest", self.id, f"{self.id} does not ingest")

    def lower(self, plan: dict[str, Any], opts: Options | None = None) -> OperationResult:
        return OperationResult.unsupported("lower", self.id, f"{self.id} does not lower policies")

    def validate_target(self, artifact: Artifact) -> OperationResult:
        return OperationResult.unsupported(
            "validate_target", self.id, f"{self.id} has no target validators"
        )

    def step(self, session: dict[str, Any], inp: dict[str, Any]) -> OperationResult:
        return OperationResult.unsupported("step", self.id, f"{self.id} does not co-simulate")

    def dispatch(self, artifact: Artifact, target: str) -> OperationResult:
        return OperationResult.unsupported("dispatch", self.id, f"{self.id} has no dispatch")

    # -- SPEC 5.10 / 5.11 -------------------------------------------------
    def claimed_level(self, direction: str = "export") -> Level:
        return self.manifest.fidelity(direction) or Level.L0

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        """What ``level`` preserves, as comparable data. Override per connector."""
        return generic_projection(graph, level)

    def compare(self, a: CIRGraph, b: CIRGraph, level: Level) -> list[dict[str, Any]]:
        return compare_projections(self.projection(a, level), self.projection(b, level))

    def roundtrip_model(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export then import; compare at the claimed export level (GC-FID-010)."""
        return _roundtrip.roundtrip_model(self, cir, opts)

    def roundtrip(self, src: Source, opts: Options | None = None) -> OperationResult:
        """Import, export, import again; compare the two CIR graphs at the claimed level."""
        return _roundtrip.roundtrip_source(self, src, opts)

    def diff(self, a: CIRGraph, b: CIRGraph) -> DiffReport:
        return diff(a, b)

    # -- GC-FID-021 ----------------------------------------------------------
    def reattach_sidecar(
        self,
        graph: CIRGraph,
        header: Mapping[str, str] | str | None,
        opts: Options | None,
        result: OperationResult,
        loss: Any,
    ) -> CIRGraph:
        """Apply ``Options.params["sidecar"]`` (bytes) if given; see :mod:`cir.sidecar`.

        ``header`` is the document's decoded header (:func:`cir.sidecar.parse_header`);
        a newer header version than this reader knows is reported (GC-SC-004). A bare
        string is read as the declared sidecar hash, as before header versioning.
        """
        if isinstance(header, Mapping):
            result.diagnostics.extend(sidecar.Header(header).diagnostics())
            declared_hash = header.get("sidecar")
        else:
            declared_hash = header
        data = (opts.params if opts else {}).get("sidecar")
        level = self.claimed_level("import")
        outcome = sidecar.reattach(
            graph, data, declared_hash, lambda a, b: self.compare(a, b, level)
        )
        result.diagnostics.extend(outcome.diagnostics)
        if outcome.sidecar is not None:
            loss.sidecars.append(outcome.sidecar)
        if outcome.restored:
            result.data["restored_from_sidecar"] = True
        return outcome.graph
