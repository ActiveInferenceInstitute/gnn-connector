"""Simulate an Opentrons protocol with the pinned Opentrons simulator, for ``opentrons.sim``.

Runs ONLY in the pinned ``opentrons`` tool environment (``.tools/opentrons``),
in a lease without network; never imported by GNN-Connector.

    python -I opentrons_simulate.py protocol.py

``protocol.py`` is the canonical protocol the connector re-emitted from the
statements it accepted (``connectors.opentrons_sim.canonical_protocol``):
nothing an artifact holds outside that grammar reaches this script, so the
simulator runs only text GNN-Connector wrote. Opentrons' configuration
directory is set inside the lease's scratch directory before ``opentrons`` is
imported, so nothing is written to the home directory.

Prints ``{"opentrons": <version>, "runlog": [{"level", "text"}, ...],
"truncated": bool}``, the simulator's run log. A protocol the simulator
rejects (an unknown labware or instrument load name, a well the labware does
not have, a pipette used without a tip, a pipette the robot cannot carry)
exits ``EXIT_ERROR`` with the simulator's own error detail; input over the
size cap exits ``EXIT_REFUSED``.
"""

from __future__ import annotations

import io
import json
import os
import sys
from typing import Any

EXIT_REFUSED = 3
EXIT_ERROR = 2
MAX_BYTES = 256 * 1024
MAX_ENTRIES = 20_000
MAX_MESSAGE = 2_000


def emit(document: dict[str, Any], code: int = 0) -> int:
    print(json.dumps(document, sort_keys=True))
    return code


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        return emit({"error": "usage: opentrons_simulate.py protocol.py"}, EXIT_ERROR)
    with open(argv[0], "rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return emit({"refused": f"protocol over {MAX_BYTES} bytes"}, EXIT_REFUSED)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return emit({"error": f"protocol is not UTF-8: {exc}"}, EXIT_ERROR)
    config = os.path.join(os.getcwd(), "opentrons-config")
    os.makedirs(config, exist_ok=True)
    os.environ["OT_API_CONFIG_DIR"] = config

    import importlib.metadata

    from opentrons import simulate
    from opentrons.util.entrypoint_util import ProtocolEngineExecuteError

    try:
        runlog, _bundle = simulate.simulate(
            io.StringIO(text), file_name="protocol.py", log_level="error"
        )
    except ProtocolEngineExecuteError as exc:
        # The engine's first error detail (what the opentrons_simulate CLI prints); the
        # occurrences also carry random ids and timestamps, which are left out.
        return emit({"error": exc.to_stderr_string()[:MAX_MESSAGE]}, EXIT_ERROR)
    except Exception as exc:  # the simulator's verdict on the protocol
        return emit({"error": f"{type(exc).__name__}: {exc}"[:MAX_MESSAGE]}, EXIT_ERROR)
    entries = []
    for entry in runlog[:MAX_ENTRIES]:
        payload = entry.get("payload") or {}
        entries.append({"level": int(entry.get("level", 0)), "text": str(payload.get("text", ""))})
    return emit(
        {
            "opentrons": importlib.metadata.version("opentrons"),
            "runlog": entries,
            "truncated": len(runlog) > MAX_ENTRIES,
        }
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
