"""The pinned ``pddl`` tool (unified-planning with the pyperplan engine), in a lease.

The parent never imports unified-planning: it writes the driver
(:mod:`.up_driver`, read as text) and the PDDL files into the tool's scratch
directory and runs the tool environment's interpreter on them. The driver
prints one JSON object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools

TOOL = "pddl"
DRIVER = "up_driver.py"
DRIVER_SOURCE = Path(__file__).resolve().parent / DRIVER


@dataclass
class DriverRun:
    outcome: Outcome
    data: dict[str, Any]
    record: dict[str, Any] | None
    problem: str | None = None


def run(command: str, files: dict[str, str]) -> DriverRun:
    """``python -I up_driver.py <command> <files...>`` in a lease."""
    inputs = {DRIVER: DRIVER_SOURCE.read_bytes()}
    inputs.update({name: text.encode("utf-8") for name, text in files.items()})
    result = tools.run(TOOL, ["-I", DRIVER, command, *files], inputs=inputs)
    record = tools.tool_record(TOOL, result.location) if result.location else None
    if result.outcome is not Outcome.OK:
        return DriverRun(result.outcome, {}, record, result.problem())
    try:
        data = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        tail = (result.stderr.strip().splitlines() or ["no output"])[-1]
        return DriverRun(Outcome.FAILED, {}, record, f"the driver failed: {tail}")
    if not isinstance(data, dict):
        return DriverRun(Outcome.FAILED, {}, record, "the driver printed no object")
    return DriverRun(Outcome.OK, data, record)
