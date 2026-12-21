"""Read selected NodeSet observations from an explicitly allowed loopback simulation."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.graph import Origin
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.opcua_nodeset import (
    REQUEST_FILE,
    NodesetError,
    OpcuaReadings,
    _integer,
    _Point,
    _points,
    _Reader,
    read_nodeset,
)
from gnn_connector.connectors.toolscript import run_script
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.discretize import FixedBins
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

HOST = "127.0.0.1"
NODE_ID = re.compile(r"ns=([1-9][0-9]{0,4});(?:i=(0|[1-9][0-9]{0,9})|s=([^;\x00-\x1f]{1,256}))")


def _selection(
    reader: _Reader,
    points: list[_Point],
    uris: list[str],
    indexes: Mapping[str, int],
    bins: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resolve only user-selected observations, without querying a namespace table."""
    if len(set(indexes.values())) != len(indexes):
        raise ValueError("each simulation namespace needs a distinct index")
    if not bins.keys() <= {p.name for p in points if p.kind == "continuous"}:
        raise ValueError("bin edges must name selected numeric observations")
    for spec in bins.values():
        FixedBins.of(spec["discretize"])
    selected = []
    used: set[str] = set()
    for point in points:
        element = reader.nodes[point.node_id].element
        for key in ("AccessLevel", "UserAccessLevel"):
            access = _integer(element, key, "1")
            if not 0 <= access <= 255 or access & 3 != 1:
                raise ValueError(f"{point.name} must be readable and not writable")
        match = NODE_ID.fullmatch(point.node_id)
        if not match or not 1 <= int(match[1]) <= len(uris):
            raise ValueError(f"{point.name} needs a numeric or string NodeId in a named namespace")
        uri = uris[int(match[1]) - 1]
        if not uri or uri not in indexes or uris.count(uri) != 1:
            raise ValueError(f"{point.name} needs one unambiguous namespace mapping")
        used.add(uri)
        identifier = int(match[2]) if match[2] is not None else match[3]
        if isinstance(identifier, int) and identifier > 0xFFFFFFFF:
            raise ValueError(f"{point.name} has an invalid numeric NodeId")
        selected.append(
            {"node": point.node_id, "namespace": indexes[uri], "identifier": identifier}
        )
    if used != indexes.keys():
        raise ValueError("provide namespace indexes only for the selected observations")
    return selected


class OpcuaObserveConnector(Connector):
    """A single leased read session. The original NodeSet replay remains separate."""

    def network_hosts(self, direction: str, opts: Options | None = None) -> tuple[str, ...]:
        return (HOST,) if direction == "ingest" else ()

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        result = super().admit(request)
        if result.outcome is not Outcome.OK:
            return result
        params = request.params
        reason = ""
        if not request.target_is_simulation or params.get("simulation") is not True:
            reason = "explicitly select an authorized local simulation"
        elif request.network_hosts != (HOST,) or HOST not in request.policy.network_allow:
            reason = f"the simulation requires an explicit {HOST} run allowlist entry"
        elif (
            type(params.get("port")) is not int
            or type(params.get("sample_count", 1)) is not int
            or not isinstance(params.get("namespace_indexes"), Mapping)
            or any(type(index) is not int for index in params["namespace_indexes"].values())
        ):
            reason = "the simulation port, sample count and namespace indexes must be integers"
        if reason:
            result.outcome = Outcome.REFUSED
            result.reasons.append(reason)
            result.checks.append({"check": "simulation", "passed": False, "detail": reason})
        return result

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        if (
            opts is None
            or opts.leased_hosts != (HOST,)
            or opts.params.get("simulation") is not True
        ):
            return OperationResult.refused("ingest", self.id, ["a leased simulation is required"])
        params = opts.params
        try:
            reader = read_nodeset(src.data, Origin(self.id, src.hash))
            points = _points(reader, params["variables"], observations_only=True)
            uris = reader.b.graph.metadata["opcua"]["namespace_uris"]
            selected = _selection(
                reader,
                points,
                uris,
                params["namespace_indexes"],
                params.get("observation_map") or {},
            )
        except (ValueError, OverflowError) as exc:
            if isinstance(exc, NodesetError) and exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("ingest", self.id, str(exc))
            code = "GC-OPCUA-001" if isinstance(exc, xmlsafe.XmlError) else "GC-OPCUA-004"
            if isinstance(exc, NodesetError):
                code = exc.code
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error(code, str(exc), span=Span(src.name))]
            )
        count = params.get("sample_count", 1)
        request = {"port": params["port"], "read": selected, "count": count}
        run = run_script(
            "opcua_observe",
            "opcua_observe.py",
            [REQUEST_FILE],
            {REQUEST_FILE: json.dumps(request, sort_keys=True).encode()},
        )
        return OpcuaReadings(self.manifest).convert(
            src, params, points, uris, count, run, simulation=True
        )
