"""One bounded, read-only asyncua session for the admitted local simulation.

The parent sends selected NodeIds and explicit namespace indexes, never the
NodeSet, an endpoint URL or a list of values to set. Read only Value attributes.
"""

import asyncio
import json
import logging
import math
import sys
from datetime import UTC
from importlib.metadata import version
from pathlib import Path


def refuse(reason: str) -> None:
    print(json.dumps({"refused": reason}))
    sys.exit(3)


def reading(node: str, data) -> dict:
    stamp = data.SourceTimestamp
    value = data.Value.Value if data.Value is not None else None
    if not isinstance(value, bool | int | float) or not math.isfinite(value):
        value = None
    if stamp is not None and stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return {
        "node": node,
        "status": data.StatusCode.name,
        "value": value,
        "source_time": stamp.astimezone(UTC).isoformat().replace("+00:00", "Z") if stamp else None,
    }


async def observe(request: dict) -> list[dict]:
    from asyncua import Client, ua

    port, count, selected = request["port"], request["count"], request["read"]
    if (
        set(request) != {"port", "read", "count"}
        or type(port) is not int
        or not 1024 <= port <= 65535
        or type(count) is not int
        or not 1 <= count <= 8
        or not isinstance(selected, list)
        or not 1 <= len(selected) <= 16
    ):
        refuse("invalid simulation port, sample count or selection")
    ids = []
    for item in selected:
        ns, key = item["namespace"], item["identifier"]
        if (
            set(item) != {"node", "namespace", "identifier"}
            or type(ns) is not int
            or not 1 <= ns <= 65535
            or not (
                (type(key) is int and 0 <= key <= 0xFFFFFFFF)
                or (isinstance(key, str) and 1 <= len(key) <= 256)
            )
        ):
            refuse("invalid simulation NodeId")
        ids.append(ua.NodeId(key, ns))
    if len(set(ids)) != len(ids):
        refuse("duplicate simulation NodeId")

    url = f"opc.tcp://127.0.0.1:{port}/gnn-connector/"
    # The client's periodic server-state read must fall outside the entire lease.
    client = Client(url=url, timeout=2, watchdog_intervall=30, auto_reconnect=False)
    samples = []
    async with asyncio.timeout(10), client:
        nodes = [client.get_node(node_id) for node_id in ids]
        for index in range(count):
            if index:
                await asyncio.sleep(0.25)
            values = await client.read_attributes(nodes, ua.AttributeIds.Value)
            readings = [
                reading(item["node"], data) for item, data in zip(selected, values, strict=True)
            ]
            samples.append({"readings": readings})
    return samples


def main() -> None:
    logging.disable(logging.CRITICAL)
    path = Path(sys.argv[1])
    if path.stat().st_size > 128 * 1024:
        refuse("simulation request too large")
    try:
        installed = version("asyncua")
        if installed != "2.1.0":
            refuse("the simulation reader requires asyncua 2.1.0")
        samples = asyncio.run(observe(json.loads(path.read_bytes())))
    except Exception as exc:
        print(json.dumps({"error": f"local simulation read failed ({type(exc).__name__})"}))
        sys.exit(2)
    print(json.dumps({"asyncua": installed, "samples": samples}, allow_nan=False))


if __name__ == "__main__":
    main()
