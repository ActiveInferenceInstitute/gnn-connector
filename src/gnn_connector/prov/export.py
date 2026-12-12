"""PROV-O (JSON-LD) and RO-Crate 1.1 emission from attestations (SPEC 12.1, 12.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

PROV_CONTEXT: dict[str, Any] = {
    "prov": "http://www.w3.org/ns/prov#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "gc": "urn:aii:gnn-connector:",
}
ROCRATE_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
ROCRATE_PROFILE = "https://w3id.org/ro/crate/1.1"


def _hex(h: str) -> str:
    return h.split(":", 1)[1] if ":" in h else h


def _entity_id(ref: Mapping[str, Any]) -> str:
    return f"gc:entity:{_hex(str(ref['hash']))}"


def prov_document(attestations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One PROV Activity per attestation; inputs/outputs are Entities; connector and
    tools are SoftwareAgents. Content-hash IRIs make the graph deterministic."""
    graph: dict[str, dict[str, Any]] = {}
    for record in attestations:
        activity = f"gc:activity:{_hex(str(record['attestation_id']))}"
        connector = record["connector"]
        agent = f"gc:agent:{connector['id']}@{connector['version']}"
        graph[agent] = {
            "@id": agent,
            "@type": ["prov:Agent", "prov:SoftwareAgent"],
            "prov:label": connector["id"],
            "gc:manifestHash": connector["manifest_hash"],
        }
        used = []
        for ref in record.get("inputs", []):
            ent = _entity_id(ref)
            used.append({"@id": ent})
            graph.setdefault(ent, {"@id": ent, "@type": "prov:Entity", "prov:label": ref["name"]})
        node: dict[str, Any] = {
            "@id": activity,
            "@type": "prov:Activity",
            "prov:label": record["operation"],
            "prov:wasAssociatedWith": {"@id": agent},
            "prov:used": used,
            "prov:endedAtTime": {"@value": record["time"]["utc"], "@type": "xsd:dateTime"},
            "gc:outcome": record["outcome"],
            "gc:configHash": record["config_hash"],
        }
        if record.get("previous"):
            node["prov:wasInformedBy"] = {"@id": f"gc:activity:{_hex(str(record['previous']))}"}
        for tool in record.get("tools", []):
            tool_id = f"gc:agent:{tool['name']}@{tool['version']}"
            graph.setdefault(
                tool_id,
                {
                    "@id": tool_id,
                    "@type": ["prov:Agent", "prov:SoftwareAgent"],
                    "prov:label": tool["name"],
                },
            )
        graph[activity] = node
        for ref in record.get("outputs", []):
            ent = _entity_id(ref)
            graph[ent] = {
                "@id": ent,
                "@type": "prov:Entity",
                "prov:label": ref["name"],
                "prov:wasGeneratedBy": {"@id": activity},
                "prov:wasAttributedTo": {"@id": agent},
            }
    return {"@context": PROV_CONTEXT, "@graph": [graph[k] for k in sorted(graph)]}


def rocrate_metadata(
    name: str,
    files: Sequence[Mapping[str, Any]],
    attestations: Sequence[Mapping[str, Any]] = (),
    *,
    description: str = "",
    license_id: str | None = None,
) -> dict[str, Any]:
    """RO-Crate 1.1 ``ro-crate-metadata.json``. ``files`` items: name, hash, media_type, size."""
    parts = []
    entities: list[dict[str, Any]] = []
    for item in sorted(files, key=lambda f: f["name"]):
        parts.append({"@id": item["name"]})
        entities.append(
            {
                "@id": item["name"],
                "@type": "File",
                "encodingFormat": item.get("media_type", "application/octet-stream"),
                "contentSize": str(item.get("size", "")),
                "sha256": _hex(str(item["hash"])),
            }
        )
    root: dict[str, Any] = {
        "@id": "./",
        "@type": "Dataset",
        "name": name,
        "description": description or name,
        "hasPart": parts,
    }
    if license_id:
        root["license"] = license_id
    actions = []
    for record in attestations:
        connector = record["connector"]
        actions.append(
            {
                "@id": f"#action-{_hex(str(record['attestation_id']))[:16]}",
                "@type": "CreateAction",
                "name": f"{connector['id']} {record['operation']}",
                "endTime": record["time"]["utc"],
                "instrument": {"@id": f"#software-{connector['id']}"},
                "object": [{"@id": r["name"]} for r in record.get("inputs", [])],
                "result": [{"@id": r["name"]} for r in record.get("outputs", [])],
                "actionStatus": "CompletedActionStatus"
                if record["outcome"] in ("ok", "ok_with_warnings")
                else "FailedActionStatus",
            }
        )
        actions.append(
            {
                "@id": f"#software-{connector['id']}",
                "@type": "SoftwareApplication",
                "name": connector["id"],
                "version": connector["version"],
            }
        )
    unique_actions = {a["@id"]: a for a in actions}
    descriptor = {
        "@id": "ro-crate-metadata.json",
        "@type": "CreativeWork",
        "conformsTo": {"@id": ROCRATE_PROFILE},
        "about": {"@id": "./"},
    }
    graph = [descriptor, root, *entities, *(unique_actions[k] for k in sorted(unique_actions))]
    return {"@context": ROCRATE_CONTEXT, "@graph": graph}
