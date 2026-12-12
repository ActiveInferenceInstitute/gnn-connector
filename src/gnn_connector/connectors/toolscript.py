"""Run a connector's reader script inside a pinned Python tool environment.

Connectors that need third-party Python packages (scipy for MAT files, pgmpy
for Bayesian networks, netCDF4 for InferenceData) never import them: the
package lives only in ``.tools/<tool>/`` (:mod:`gnn_connector.runtime.tools`),
and a small script shipped under ``gnn_connector/data/tools/`` runs there in a
lease, isolated (``python -I``), reading input files from the scratch
directory and printing one JSON document. The script is passed as an input
file, so its hash is part of every captured run: editing it invalidates the
hermetic replays until they are recorded again.

A script exits 0 with its JSON document, :data:`EXIT_REFUSED` with
``{"refused": reason}`` for input it will not read (too large, too deep),
:data:`EXIT_ERROR` with ``{"error": message}`` for input it cannot read
(malformed), or anything else for a crash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools

SCRIPTS = Path(__file__).resolve().parents[1] / "data" / "tools"
EXIT_REFUSED = 3
EXIT_ERROR = 2


def script_bytes(name: str) -> bytes:
    return (SCRIPTS / name).read_bytes()


@dataclass
class ScriptResult:
    """Outcome of one script run: ``payload`` when it printed its document."""

    outcome: Outcome
    payload: dict[str, Any] | None = None
    reason: str | None = None
    tool: list[dict[str, Any]] = field(default_factory=list)
    lease: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.outcome is Outcome.OK and self.payload is not None


def run_script(tool: str, script: str, args: list[str], inputs: dict[str, bytes]) -> ScriptResult:
    """``python -I <script> <args...>`` in ``tool``'s environment, inputs in its scratch dir.

    ``unavailable`` when the tool is not built, ``refused`` when the script
    declined the input, ``failed`` when it crashed or printed no JSON.
    """
    run = tools.run(tool, ["-I", script, *args], inputs={script: script_bytes(script), **inputs})
    if run.outcome is not Outcome.OK:
        return ScriptResult(run.outcome, reason=run.problem())
    if run.location is None or run.lease is None:  # pragma: no cover - ran implies both
        return ScriptResult(Outcome.FAILED, reason=f"{tool} did not run")
    record = [tools.tool_record(tool, run.location)]
    lease = run.lease.to_dict()
    try:
        payload = json.loads(run.stdout) if run.stdout.strip() else None
    except ValueError:
        payload = None
    if run.exit_code == EXIT_REFUSED and isinstance(payload, dict) and "refused" in payload:
        return ScriptResult(Outcome.REFUSED, None, str(payload["refused"]), record, lease)
    if run.exit_code == EXIT_ERROR and isinstance(payload, dict) and "error" in payload:
        return ScriptResult(Outcome.FAILED, None, f"{script}: {payload['error']}", record, lease)
    if run.exit_code != 0 or not isinstance(payload, dict):
        tail = " | ".join(run.stderr.strip().splitlines()[-3:])
        return ScriptResult(
            Outcome.FAILED,
            None,
            f"{script} in {tool} exited {run.exit_code}: {tail or 'no JSON output'}",
            record,
            lease,
        )
    return ScriptResult(Outcome.OK, payload, None, record, lease)
