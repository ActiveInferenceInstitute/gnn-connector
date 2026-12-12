"""Run a connector's tool probe (``<package>/child.py``) in its pinned environment, in a lease.

The probe script and a canonical JSON request are written into the lease's
scratch directory beside the input files; the tool runs
``python -I child.py request.json`` and prints one JSON document. Every input
(script included) is part of a captured run's key, so the hermetic suite's
replays break when the script or the request changes, never silently.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools


@dataclass
class ProbeResult:
    outcome: Outcome  # ok, unavailable (no tool) or failed (did not run, bad output)
    data: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    tool: dict[str, Any] | None = None  # attested identity (tools.tool_record)
    run: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.OK


def available(tool: str) -> bool:
    return tools.locate(tool) is not None


def run_probe(
    tool: str,
    script: Path,
    request: Mapping[str, Any],
    files: Mapping[str, bytes],
    schema: str,
) -> ProbeResult:
    inputs = {"child.py": script.read_bytes(), **files, "request.json": canonical_json(request)}
    run = tools.run(tool, ["-I", "child.py", "request.json"], inputs=inputs)
    if run.outcome is Outcome.UNAVAILABLE:
        return ProbeResult(Outcome.UNAVAILABLE, reason=run.problem())
    record = tools.tool_record(tool, run.location) if run.location is not None else None
    if not run.ran or run.exit_code != 0:
        tail = " ".join(run.stderr.strip().splitlines()[-3:])
        reason = run.problem() or f"{tool} probe exited {run.exit_code}: {tail}"
        return ProbeResult(Outcome.FAILED, reason=reason, tool=record, run=run.to_dict())
    try:
        data = json.loads(run.stdout)
    except ValueError:
        data = None
    if not isinstance(data, dict) or data.get("schema") != schema:
        return ProbeResult(
            Outcome.FAILED, reason=f"{tool} probe printed no {schema} document", tool=record
        )
    return ProbeResult(Outcome.OK, data, tool=record, run=run.to_dict())
