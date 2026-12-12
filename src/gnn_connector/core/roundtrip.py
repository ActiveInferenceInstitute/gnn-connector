"""Round-trip engine (SPEC 7.3, GC-FID-010): ``import(export(m)) == m`` at the claimed level.

The functions take any connector: what is compared is the connector's own
``projection()`` (through ``compare``), at its claimed export level. A
connector without both directions is ``unsupported``; a failing stage
returns that stage's outcome and reasons.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Protocol

from gnn_connector.core.fidelity import Level
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.sources import Options, Source

if TYPE_CHECKING:
    from gnn_connector.cir.graph import CIRGraph
    from gnn_connector.registry.manifest import ConnectorManifest


class RoundTripConnector(Protocol):
    """What the engine needs from a connector."""

    manifest: ConnectorManifest

    @property
    def id(self) -> str: ...

    def claimed_level(self, direction: str = "export") -> Level: ...

    def compare(self, a: CIRGraph, b: CIRGraph, level: Level) -> list[dict[str, Any]]: ...

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult: ...

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult: ...


def roundtrip_model(
    connector: RoundTripConnector, cir: CIRGraph, opts: Options | None = None
) -> OperationResult:
    """Export then import; compare at the claimed export level."""
    started = time.monotonic()
    directions = connector.manifest.directions
    if "export" not in directions or "import" not in directions:
        return OperationResult.unsupported(
            "roundtrip", connector.id, "round-trip needs both import and export directions"
        )
    exported = connector.export(cir, opts)
    if not exported.outcome.succeeded or not exported.artifacts:
        return fail_stage("export", exported, connector.id)
    primary = exported.artifacts[0]
    imported = connector.import_(Source(primary.name, primary.data, primary.media_type), opts)
    if not imported.outcome.succeeded or imported.cir is None:
        return fail_stage("import", imported, connector.id, prior=(exported,))
    return report(
        connector,
        cir,
        imported.cir,
        connector.claimed_level("export"),
        started,
        [exported, imported],
    )


def roundtrip_source(
    connector: RoundTripConnector, src: Source, opts: Options | None = None
) -> OperationResult:
    """Import, export, import again; compare the two CIR graphs at the claimed level."""
    started = time.monotonic()
    first = connector.import_(src, opts)
    if not first.outcome.succeeded or first.cir is None:
        return fail_stage("import", first, connector.id)
    result = roundtrip_model(connector, first.cir, opts)
    # The first import may discard native information before a projection is compared.
    # Preserve its loss and diagnostics even when the projected round trip passes.
    result.data.setdefault("stages", []).insert(0, first.to_dict())
    result.inputs = [src.ref()]
    result.timing_ms = int((time.monotonic() - started) * 1000)
    return result


def report(
    connector: RoundTripConnector,
    a: CIRGraph,
    b: CIRGraph,
    level: Level,
    started: float,
    stages: list[OperationResult],
) -> OperationResult:
    differences = connector.compare(a, b, level)
    passed = not differences
    data = {
        "level_claimed": level.value,
        "level_achieved": level.value if passed else below(level),
        "differences": differences,
        "pass": passed,
        "stages": [s.to_dict() for s in stages],
    }
    artifacts = [x for s in stages for x in s.artifacts]
    outcome = Outcome.OK if passed else Outcome.FAILED
    reasons = [] if passed else [f"round-trip differs at {level.value}"]
    return OperationResult(
        "roundtrip",
        connector.id,
        outcome,
        artifacts=artifacts,
        data=data,
        reasons=reasons,
        timing_ms=int((time.monotonic() - started) * 1000),
    )


def below(level: Level) -> str:
    return f"<{level.value}"


def fail_stage(
    stage: str,
    result: OperationResult,
    connector: str,
    *,
    prior: tuple[OperationResult, ...] = (),
) -> OperationResult:
    return OperationResult(
        "roundtrip",
        connector,
        result.outcome if not result.outcome.succeeded else Outcome.FAILED,
        diagnostics=result.diagnostics,
        data={"stages": [item.to_dict() for item in (*prior, result)]},
        reasons=[f"{stage} stage: {r}" for r in result.reasons]
        or [f"{stage} stage produced no output"],
    )
