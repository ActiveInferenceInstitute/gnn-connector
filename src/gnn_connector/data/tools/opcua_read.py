"""Read a NodeSet's variables from a local OPC UA test server (``opcua.nodeset`` ingest).

GNN-Connector runs this script in the pinned asyncua environment (``.tools/opcua``,
``.github/opcua-pin.json``), in a lease, as
``python -I opcua_read.py model.NodeSet2.xml request.json``. The connector has
already read the NodeSet through ``xmlsafe`` (no DTDs or entities).

The script starts an asyncua server on the loopback interface and loads the NodeSet
into it. For each sample it sets the sample's values on that server and stamps every
requested variable with the sample's time (its source timestamp), so a sample is the
state of the server at that time. It then reads the requested variables back through
an asyncua client over OPC UA. It connects to no other server, sets only the
requested variables of its own server, and calls no method.

``request.json``: ``{"namespaces": [uri, ...], "read": [node id, ...], "samples":
[{"time": "YYYY-MM-DDThh:mm:ssZ", "write": [{"node": node id, "value": v}]}]}``.
Node ids are the NodeSet's own (``ns=1`` is its first namespace URI).

Prints ``{"asyncua": version, "samples": [{"time": t, "readings": [{"node": id,
"value": v, "status": name, "source_time": t}]}]}``; ``source_time`` is null for a
variable that holds no value (it was not stamped, so its time is the server's clock).
Nothing else in the output depends on the clock or the port. Exits 2 with
``{"error": ...}`` when the NodeSet or a node cannot be used, and 3 with
``{"refused": ...}`` for input over the caps.
"""

import asyncio
import importlib.metadata
import json
import logging
import os
import socket
import sys
from datetime import UTC, datetime

MAX_NODESET_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_SAMPLES = 1000
MAX_NODES = 1000
CONNECT_SECONDS = 30


def stop(code: int, key: str, message: str) -> None:
    print(json.dumps({key: message}))
    sys.exit(code)


def stamp(text: str) -> datetime:
    if not (isinstance(text, str) and text.endswith("Z")):
        raise ValueError(f"time {text!r} is not a UTC stamp ending in Z")
    return datetime.fromisoformat(text[:-1] + "+00:00")


def utc(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def plain(value: object) -> object:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return {"unsupported": type(value).__name__}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def read(nodeset: str, request: dict) -> dict:
    from asyncua import Client, Server, ua

    namespaces = list(request.get("namespaces") or [])
    wanted = list(request.get("read") or [])
    samples = list(request.get("samples") or [])
    if len(samples) > MAX_SAMPLES or len(wanted) > MAX_NODES:
        stop(3, "refused", f"more than {MAX_SAMPLES} samples or {MAX_NODES} variables")

    server = Server()
    await server.init()
    url = f"opc.tcp://127.0.0.1:{free_port()}/gnn-connector/"
    server.set_endpoint(url)
    server.set_server_name("GNN-Connector local test server")
    server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
    try:
        await server.import_xml(nodeset)
    except Exception as exc:  # asyncua raises many types for a NodeSet it cannot load
        stop(2, "error", f"the NodeSet does not load: {type(exc).__name__}: {exc}")

    async with server:
        server_ns = await server.get_namespace_array()

        def node_id(text: str) -> "ua.NodeId":
            try:
                local = ua.NodeId.from_string(text)
            except Exception:
                stop(2, "error", f"{text!r} is not a node id")
            index = local.NamespaceIndex
            if index > 0:
                if index > len(namespaces) or namespaces[index - 1] not in server_ns:
                    stop(2, "error", f"{text}: namespace {index} is not the NodeSet's")
                index = server_ns.index(namespaces[index - 1])
            return ua.NodeId(local.Identifier, index, local.NodeIdType)

        nodes = {text: node_id(text) for text in wanted}
        out = []
        async with Client(url=url, timeout=CONNECT_SECONDS) as client:
            for sample in samples:
                moment = stamp(sample.get("time"))
                writes = {item["node"]: item["value"] for item in sample.get("write") or []}
                if not set(writes) <= set(nodes):
                    stop(2, "error", "a sample sets a variable that is not read")
                stamped = set()
                for text in sorted(nodes):
                    target = server.get_node(nodes[text])
                    try:
                        if text in writes:
                            value = writes[text]
                        else:
                            value = (await target.read_data_value()).Value.Value
                        if value is None:
                            continue  # a variable without a value keeps it (and no time)
                        variant = ua.Variant(value, await target.read_data_type_as_variant_type())
                        await target.write_value(
                            ua.DataValue(variant, SourceTimestamp=moment, ServerTimestamp=moment)
                        )
                    except Exception as exc:
                        stop(2, "error", f"{text}: cannot set {type(exc).__name__}: {exc}")
                    stamped.add(text)
                readings = []
                for text in wanted:
                    data = await client.get_node(nodes[text]).read_data_value()
                    readings.append(
                        {
                            "node": text,
                            "value": plain(data.Value.Value if data.Value else None),
                            "status": data.StatusCode.name,
                            # an unstamped variable's time is the server's clock: not reported
                            "source_time": utc(data.SourceTimestamp) if text in stamped else None,
                        }
                    )
                out.append({"time": utc(moment), "readings": readings})
    return {"asyncua": importlib.metadata.version("asyncua"), "samples": out}


def main() -> None:
    nodeset, request_path = sys.argv[1], sys.argv[2]
    if os.path.getsize(nodeset) > MAX_NODESET_BYTES:
        stop(3, "refused", f"the NodeSet is larger than {MAX_NODESET_BYTES} bytes")
    if os.path.getsize(request_path) > MAX_REQUEST_BYTES:
        stop(3, "refused", f"the request is larger than {MAX_REQUEST_BYTES} bytes")
    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)
    logging.disable(logging.CRITICAL)
    try:
        result = asyncio.run(read(nodeset, request))
    except ValueError as exc:
        stop(2, "error", str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
