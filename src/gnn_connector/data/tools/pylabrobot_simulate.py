"""Run a PyLabRobot protocol on the Chatterbox simulation backend, for ``pylabrobot.sim``.

Runs ONLY in the pinned ``pylabrobot`` tool environment (``.tools/pylabrobot``),
in a lease without network; never imported by GNN-Connector.

    python -I pylabrobot_simulate.py protocol.py

``protocol.py`` is the canonical protocol the connector re-emitted from the
statements it accepted (``connectors.pylabrobot_sim.canonical_protocol``): it
builds a ``LiquidHandler`` over ``LiquidHandlerChatterboxBackend`` and nothing
else, so the protocol runs only text GNN-Connector wrote. This script runs the
protocol's ``run()`` coroutine with:

* a ``pylabrobot.ini`` configuration in the lease's scratch directory with no
  log directory, so PyLabRobot reads no configuration from a parent directory
  and writes no log file;
* PyLabRobot's tip tracking on, so a protocol that takes a tip from an empty
  spot fails as it would on a robot;
* simulated time: ``asyncio.sleep`` records the wait in the run log and does
  not sleep (the lease's wall clock is minutes, a protocol's waits may be hours).

Prints ``{"pylabrobot": <version>, "runlog": [line, ...], "simulated_seconds":
<total wait>, "truncated": bool}``, where the run log is what the Chatterbox
backend printed. A protocol PyLabRobot rejects (no tip on the channel, a well
the plate does not have, a resource that does not fit its carrier site or
deck position, a tip spot already used) exits ``EXIT_ERROR`` with PyLabRobot's
error; input over the size cap exits ``EXIT_REFUSED``.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import sys
from typing import Any

EXIT_REFUSED = 3
EXIT_ERROR = 2
MAX_BYTES = 256 * 1024
MAX_LINES = 50_000
MAX_LINE = 400
MAX_MESSAGE = 2_000
# INI, not JSON: PyLabRobot 0.2.2 tries its INI loader first on the same stream, so a
# JSON configuration never loads.
CONFIG = "[logging]\n"


def emit(document: dict[str, Any], code: int = 0) -> int:
    print(json.dumps(document, sort_keys=True))
    return code


def lines(text: str) -> list[str]:
    return [line.rstrip()[:MAX_LINE] for line in text.splitlines() if line.strip()]


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        return emit({"error": "usage: pylabrobot_simulate.py protocol.py"}, EXIT_ERROR)
    with open(argv[0], "rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return emit({"refused": f"protocol over {MAX_BYTES} bytes"}, EXIT_REFUSED)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return emit({"error": f"protocol is not UTF-8: {exc}"}, EXIT_ERROR)
    # PyLabRobot reads pylabrobot.ini from the working directory or the nearest parent at
    # import; this one, in the scratch directory, sets no log directory.
    with open(os.path.join(os.getcwd(), "pylabrobot.ini"), "w", encoding="utf-8") as handle:
        handle.write(CONFIG)

    import importlib.metadata

    from pylabrobot.resources import set_tip_tracking

    set_tip_tracking(True)
    clock = [0.0]
    real_sleep = asyncio.sleep

    async def simulated_sleep(delay: float, result: Any = None) -> Any:
        clock[0] += float(delay)
        print(f"Waiting {float(delay)} s (simulated time; not slept)")
        return await real_sleep(0, result)

    asyncio.sleep = simulated_sleep  # type: ignore[assignment]
    captured = io.StringIO()
    namespace: dict[str, Any] = {"__name__": "gnn_connector_protocol"}
    try:
        code = compile(text, "protocol.py", "exec")
        with contextlib.redirect_stdout(captured):
            exec(code, namespace)  # noqa: S102 - the canonical protocol, in a lease
            asyncio.run(namespace["run"]())
    except Exception as exc:  # PyLabRobot's verdict on the protocol
        return emit(
            {"error": f"{type(exc).__name__}: {exc}"[:MAX_MESSAGE]},
            EXIT_ERROR,
        )
    finally:
        asyncio.sleep = real_sleep
    runlog = lines(captured.getvalue())
    return emit(
        {
            "pylabrobot": importlib.metadata.version("pylabrobot"),
            "runlog": runlog[:MAX_LINES],
            "simulated_seconds": round(clock[0], 6),
            "truncated": len(runlog) > MAX_LINES,
        }
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
