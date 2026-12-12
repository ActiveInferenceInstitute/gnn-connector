"""Action catalogs from interface descriptions: the CIR shape ``openapi.actions``,
``asyncapi.events`` and ``mcp.tools`` share.

An interface description lists what an agent could do (HTTP operations,
messages it could send, tools it could call) and what it could observe
(responses, messages it receives, tool results). Import never calls, sends or
connects: every entry is data, marked ``callable: false``. The CIR is:

* one action factor (``u`` unless ``action_factor`` names it) whose values are
  the catalog's entries, in document order;
* per entry a ``Control`` node ``act:<key>`` with its kind, its safety-class
  suggestion and the basis of the suggestion, linked to the action factor by a
  ``maps_to`` edge carrying the entry's value index;
* per finite argument (an ``enum``, a ``const``, a boolean, or ``oneOf``/
  ``anyOf`` of constants) an action ``Variable`` linked from the entry by
  ``contains``;
* per finite observation (response codes, enum fields of responses or
  messages, tool success) an observation ``Variable`` linked from the entry,
  or from a received channel's ``Event`` node, by ``observes``;
* no tensors: ``metadata.completion_required`` names the B (effects of
  actions) and A (what each observation says about hidden states) a model
  still needs.

Safety-class suggestions are data recorded beside each entry; they never
lower the class a policy applies, and nothing here can dispatch.

Documents are JSON or YAML (``yaml.safe_load`` after a node-count check that
bounds alias expansion); ``$ref`` is resolved only inside the document
(external references are never fetched, and reported).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import yaml

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.naming import identifier, unique
from gnn_connector.core.hashing import canonical_json

MAX_YAML_NODES = 200_000  # GC-PRF-001: bounds alias expansion
MAX_REF_DEPTH = 32
MAX_VALUES = 256  # a larger enum is not a useful categorical factor
MAX_ENTRIES = 5_000


class CatalogError(ValueError):
    """The document cannot be read as an interface description."""


def load_document(data: bytes) -> Any:
    """JSON, else YAML (safe loader, alias expansion bounded)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CatalogError(f"not UTF-8: {exc}") from None
    if text.lstrip().startswith(("{", "[")):
        try:
            return json.loads(text)
        except RecursionError:
            raise CatalogError("JSON nested too deeply") from None
        except ValueError as exc:
            raise CatalogError(f"malformed JSON: {str(exc)[:160]}") from None
    try:
        node = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise CatalogError(f"malformed YAML: {str(exc)[:160]}") from None
    except RecursionError:
        raise CatalogError("YAML nested too deeply") from None
    seen, stack = 0, [node] if node is not None else []
    while stack:
        current = stack.pop()
        seen += 1
        if seen > MAX_YAML_NODES:
            raise CatalogError(f"YAML expands to more than {MAX_YAML_NODES} nodes (GC-PRF-001)")
        if isinstance(current, yaml.SequenceNode):
            stack.extend(current.value)
        elif isinstance(current, yaml.MappingNode):
            for key, value in current.value:
                stack.extend((key, value))
    try:
        return yaml.safe_load(text)
    except (yaml.YAMLError, RecursionError) as exc:
        raise CatalogError(f"malformed YAML: {str(exc)[:160]}") from None


class Refs:
    """Local ``$ref`` (``#/a/b``) resolution with cycle and depth checks."""

    def __init__(self, root: Any) -> None:
        self.root = root
        self.external: set[str] = set()
        self.broken: set[str] = set()

    def pointer(self, ref: str) -> Any:
        if not ref.startswith("#"):
            self.external.add(ref)
            return None
        current = self.root
        for raw in [p for p in ref[1:].split("/") if p]:
            part = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(current, dict) and part in current:
                current = current[part]
            elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
                current = current[int(part)]
            else:
                self.broken.add(ref)
                return None
        return current

    def deref(self, value: Any) -> Any:
        """Follow ``$ref`` chains; ``None`` for external, broken or cyclic references."""
        chain: list[str] = []
        while isinstance(value, dict) and isinstance(value.get("$ref"), str):
            ref = value["$ref"]
            if ref in chain or len(chain) >= MAX_REF_DEPTH:
                self.broken.add(ref)
                return None
            chain.append(ref)
            value = self.pointer(ref)
        return value


def label_of(value: Any) -> str:
    """A categorical label for an enum member (strings as they are, others as JSON)."""
    return value if isinstance(value, str) else canonical_json(value).decode("utf-8")


def finite_values(schema: Any, refs: Refs, depth: int = 0) -> list[str] | None:
    """The values a JSON Schema allows when they are finitely many, else ``None``."""
    node = refs.deref(schema)
    if not isinstance(node, dict) or depth > MAX_REF_DEPTH:
        return None
    values: list[str] | None = None
    if isinstance(node.get("enum"), list) and node["enum"]:
        values = [label_of(v) for v in node["enum"]]
    elif "const" in node:
        values = [label_of(node["const"])]
    elif node.get("type") == "boolean":
        values = ["false", "true"]
    else:
        for key in ("oneOf", "anyOf"):
            branches = node.get(key)
            if isinstance(branches, list) and branches:
                parts = [finite_values(b, refs, depth + 1) for b in branches]
                if all(p is not None for p in parts):
                    values = [v for p in parts for v in p or []]
                break
    if values is None:
        return None
    values = list(dict.fromkeys(values))
    return values if 0 < len(values) <= MAX_VALUES else None


def object_properties(schema: Any, refs: Refs) -> Iterator[tuple[str, Any, bool]]:
    """(name, schema, required) of an object schema's top-level ``properties``."""
    node = refs.deref(schema)
    if not isinstance(node, dict):
        return
    raw_required = node.get("required")
    required: list[Any] = raw_required if isinstance(raw_required, list) else []
    props = node.get("properties")
    if isinstance(props, dict):
        for name, sub in props.items():
            yield str(name), sub, name in required


@dataclass
class Factor:
    """One finite argument or observation of an entry."""

    label: str  # the source name (parameter, field, channel)
    values: list[str]
    source: str  # where it comes from, e.g. "query parameter" or "payload field"
    description: str | None = None
    required: bool | None = None
    name: str = ""  # the GNN name, set by :func:`build_cir`


@dataclass
class Entry:
    """One catalog entry: an action value with its arguments and observations."""

    key: str
    kind: str  # http-operation, message-send, tool
    safety: str  # suggested class S0, S1 or S2
    basis: str
    label: str | None = None
    description: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    arguments: list[Factor] = field(default_factory=list)
    observations: list[Factor] = field(default_factory=list)
    unbounded: list[dict[str, str]] = field(default_factory=list)  # arguments not modeled


@dataclass
class Channel:
    """An observed channel without an action of its own (a received message stream)."""

    key: str
    details: dict[str, Any]
    observations: list[Factor]
    description: str | None = None


@dataclass
class Catalog:
    format: str  # openapi, asyncapi, mcp
    version: str
    title: str
    api_version: str | None
    entries: list[Entry]
    channels: list[Channel] = field(default_factory=list)


def _plain(text: str, fallback: str) -> str:
    return re.sub(r"\W+", "_", text, flags=re.ASCII).strip("_") or fallback


def _names(catalog: Catalog, action: str) -> None:
    """GNN names for every factor: ``u_<entry>_<argument>``, ``o_<entry>[_<field>]``."""
    raw: list[tuple[Factor, str]] = []
    for entry in catalog.entries:
        base = _plain(entry.key, "entry")
        for arg in entry.arguments:
            raw.append((arg, identifier(f"{base}_{arg.label}", action, f"{action}_arg")))
        for obs in entry.observations:
            tail = f"{base}_{obs.label}" if obs.label else base
            raw.append((obs, identifier(tail, "o", "o_entry")))
    for channel in catalog.channels:
        base = _plain(channel.key, "channel")
        for obs in channel.observations:
            tail = f"{base}_{obs.label}" if obs.label else base
            raw.append((obs, identifier(tail, "o", "o_channel")))
    names = unique([action, *[n for _, n in raw]])[1:]
    for (factor, _), name in zip(raw, names, strict=True):
        factor.name = name


def _variable(graph: CIRGraph, factor: Factor, role: Role, origin: Origin, order: int) -> str:
    node_id = f"v:{factor.name}"
    graph.add_node(
        Node(
            node_id,
            NodeKind.VARIABLE,
            origin,
            {
                "name": factor.name,
                "role": role.value,
                "dtype": "integer",
                "dimensions": [len(factor.values), 1] if role is Role.OBSERVATION else [1],
                "domain": {
                    "type": "categorical",
                    "size": len(factor.values),
                    "labels": list(factor.values),
                },
                "order": order,
                "source_name": factor.label,
                "source_kind": factor.source,
                **({"description": factor.description} if factor.description else {}),
                **({"required": factor.required} if factor.required is not None else {}),
            },
        )
    )
    return node_id


def build_cir(catalog: Catalog, connector: str, source_hash: str, action: str = "u") -> CIRGraph:
    """The catalog as CIR (see the module docstring)."""
    if not catalog.entries and not catalog.channels:
        raise CatalogError("the description has no operations, tools or channels to import")
    if len(catalog.entries) > MAX_ENTRIES:
        raise CatalogError(f"more than {MAX_ENTRIES} catalog entries (GC-PRF-001)")
    _names(catalog, action)
    origin = Origin(connector, source_hash)
    graph = CIRGraph()
    order = 0
    if catalog.entries:
        graph.add_node(
            Node(
                f"v:{action}",
                NodeKind.VARIABLE,
                origin,
                {
                    "name": action,
                    "role": Role.ACTION.value,
                    "dtype": "integer",
                    "dimensions": [1],
                    "domain": {
                        "type": "categorical",
                        "size": len(catalog.entries),
                        "labels": [e.key for e in catalog.entries],
                    },
                    "order": order,
                    "description": f"{catalog.format} catalog entries (never called here)",
                },
            )
        )
        order += 1
    for index, entry in enumerate(catalog.entries):
        node_id = f"act:{entry.key}"
        graph.add_node(
            Node(
                node_id,
                NodeKind.CONTROL,
                Origin(connector, source_hash, entry.key),
                {
                    "name": entry.key,
                    "entry_kind": entry.kind,
                    "safety_suggestion": entry.safety,
                    "safety_basis": entry.basis,
                    "callable": False,
                    **({"label": entry.label} if entry.label and entry.label != entry.key else {}),
                    **({"description": entry.description} if entry.description else {}),
                    **({"details": entry.details} if entry.details else {}),
                    **({"unbounded_arguments": entry.unbounded} if entry.unbounded else {}),
                },
            )
        )
        graph.add_edge(Edge(node_id, f"v:{action}", EdgeKind.MAPS_TO, origin, {"value": index}))
        for arg in entry.arguments:
            target = _variable(graph, arg, Role.ACTION, origin, order)
            order += 1
            graph.add_edge(Edge(node_id, target, EdgeKind.CONTAINS, origin))
        for obs in entry.observations:
            target = _variable(graph, obs, Role.OBSERVATION, origin, order)
            order += 1
            graph.add_edge(Edge(node_id, target, EdgeKind.OBSERVES, origin))
    for channel in catalog.channels:
        node_id = f"chan:{channel.key}"
        graph.add_node(
            Node(
                node_id,
                NodeKind.EVENT,
                Origin(connector, source_hash, channel.key),
                {
                    "name": channel.key,
                    "callable": False,
                    **({"description": channel.description} if channel.description else {}),
                    **({"details": channel.details} if channel.details else {}),
                },
            )
        )
        for obs in channel.observations:
            target = _variable(graph, obs, Role.OBSERVATION, origin, order)
            order += 1
            graph.add_edge(Edge(node_id, target, EdgeKind.OBSERVES, origin))
    observed = any(e.observations for e in catalog.entries) or any(
        c.observations for c in catalog.channels
    )
    completion = ["hidden-state factors: the description declares none"]
    if catalog.entries:
        completion.append(f"B: the effect of each value of {action} on hidden states")
    if observed:
        completion.append("A: what each observation value says about hidden states")
    completion.append("C: preferences over observations")
    graph.metadata.update(
        {
            "model_name": catalog.title,
            "model_kind": "discrete",
            "interface": {
                "format": catalog.format,
                "version": catalog.version,
                "title": catalog.title,
                **({"api_version": catalog.api_version} if catalog.api_version else {}),
            },
            "completion_required": completion,
        }
    )
    return graph


def catalog_document(catalog: Catalog, action: str = "u") -> dict[str, Any]:
    """The catalog as plain data (the ``catalog.json`` artifact)."""
    return {
        "catalog": "gnn-connector/action-catalog/v1",
        "format": catalog.format,
        "version": catalog.version,
        "title": catalog.title,
        "api_version": catalog.api_version,
        "action_factor": action if catalog.entries else None,
        "callable": False,
        "entries": [
            {
                "value": index,
                "key": e.key,
                "kind": e.kind,
                "label": e.label,
                "safety_suggestion": e.safety,
                "safety_basis": e.basis,
                "details": e.details,
                "arguments": [_factor_doc(a) for a in e.arguments],
                "observations": [_factor_doc(o) for o in e.observations],
                "unbounded_arguments": e.unbounded,
            }
            for index, e in enumerate(catalog.entries)
        ],
        "channels": [
            {
                "key": c.key,
                "details": c.details,
                "observations": [_factor_doc(o) for o in c.observations],
            }
            for c in catalog.channels
        ],
    }


def _factor_doc(factor: Factor) -> dict[str, Any]:
    return {
        "factor": factor.name,
        "source": factor.source,
        **({"name": factor.label} if factor.label else {}),
        "values": factor.values,
        **({"required": factor.required} if factor.required is not None else {}),
    }


def safety_counts(catalog: Catalog) -> dict[str, int]:
    counts = {"S0": 0, "S1": 0, "S2": 0}
    for entry in catalog.entries:
        counts[entry.safety] += 1
    return counts
