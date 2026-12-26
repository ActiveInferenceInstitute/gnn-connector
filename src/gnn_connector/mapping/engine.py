"""Declarative mapping rules (SPEC 8, GC-MAP-001..004).

A profile is YAML: rules with an ``id``, explicit ``priority``, a ``match``
object, an ``emit`` object and the ``loss_codes`` the rule may produce. The
engine is deterministic and side-effect free: it walks nodes in id order,
picks the highest-priority matching rule per node, refuses ties as ambiguous,
and renders ``{{ ... }}`` templates from a closed vocabulary (no ``eval``).
Connectors consume the resulting emissions (the SPEC 8.3 escape hatch is
Python that reads emissions; it still emits CIR and loss records).

Match keys: ``node_kind`` (CIR kind) and any node attribute compared for
equality; ``<attr>__in`` matches membership in a list.
Template names: ``node.id``, ``node.<attr>``, ``out_degree``, ``in_degree``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.cir.graph import CIRGraph, Node
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.hashing import content_hash
from gnn_connector.core.schemas import schema_errors

MAPPINGS_DIR = Path(__file__).resolve().parent.parent / "data" / "mappings"
_TEMPLATE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_.]*)\s*\}\}")


class MappingError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    id: str
    priority: int
    match: dict[str, Any]
    emit: dict[str, Any]
    loss_codes: tuple[str, ...]

    def matches(self, node: Node) -> bool:
        for key, expected in self.match.items():
            if key == "node_kind":
                if node.kind.value != expected:
                    return False
            elif key == "node_kind__in":
                if node.kind.value not in expected:
                    return False
            elif key.endswith("__in"):
                if node.get(key[:-4]) not in expected:
                    return False
            elif node.get(key) != expected:
                return False
        return True


@dataclass(frozen=True)
class Profile:
    name: str
    version: str
    rules: tuple[Rule, ...]
    source: dict[str, Any] = field(repr=False, compare=False, default_factory=dict)
    parameters: dict[str, Any] = field(compare=False, default_factory=dict)

    @cached_property
    def hash(self) -> str:
        """Profile hash recorded in attestations (GC-MAP-004)."""
        return content_hash(self.source)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Profile:
        problems = schema_errors("mapping-profile", data)
        if problems:
            raise MappingError("; ".join(problems))
        rules = tuple(
            Rule(
                r["id"],
                int(r["priority"]),
                dict(r["match"]),
                dict(r["emit"]),
                tuple(r["loss_codes"]),
            )
            for r in data["rules"]
        )
        ids = [r.id for r in rules]
        if len(ids) != len(set(ids)):
            raise MappingError("duplicate rule ids")
        return cls(
            data["mapping_profile"],
            str(data["version"]),
            rules,
            data,
            dict(data.get("parameters") or {}),
        )


def load_profile(name_or_path: str | Path) -> Profile:
    path = Path(name_or_path)
    if not path.is_file():  # a bare name (e.g. "bpmn.skeleton") resolves to packaged data
        path = MAPPINGS_DIR / f"{name_or_path}.yaml"
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise MappingError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise MappingError(f"{path}: profile must be a mapping")
    return Profile.from_dict(data)


@dataclass(frozen=True)
class Emission:
    rule_id: str
    node_id: str
    payload: dict[str, Any]


@dataclass
class MappingResult:
    profile: str
    profile_hash: str
    emissions: list[Emission] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def by_rule(self, rule_id: str) -> list[Emission]:
        return [e for e in self.emissions if e.rule_id == rule_id]


def _render(value: Any, scope: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {k: _render(v, scope) for k, v in value.items()}
    if isinstance(value, list):
        return [_render(v, scope) for v in value]
    if not isinstance(value, str):
        return value
    whole = _TEMPLATE.fullmatch(value.strip())
    if whole:  # a lone template keeps the value's type (e.g. int out_degree)
        return _lookup(whole.group(1), scope)
    return _TEMPLATE.sub(lambda m: str(_lookup(m.group(1), scope)), value)


def _lookup(name: str, scope: dict[str, Any]) -> Any:
    if name in ("out_degree", "in_degree"):
        return scope[name]
    if name == "node.id":
        return scope["node"].id
    if name == "node.kind":
        return scope["node"].kind.value
    if name.startswith("node."):
        attr = name[5:]
        node: Node = scope["node"]
        if attr not in node.attrs:
            raise MappingError(f"template references missing attribute {attr!r} on {node.id}")
        return node.attrs[attr]
    raise MappingError(f"template name {name!r} is outside the closed vocabulary")


def apply(profile: Profile, graph: CIRGraph) -> MappingResult:
    result = MappingResult(profile.name, profile.hash)
    ordered = sorted(profile.rules, key=lambda r: (-r.priority, r.id))
    for node_id in sorted(graph.nodes):
        node = graph.nodes[node_id]
        hits = [r for r in ordered if r.matches(node)]
        if not hits:
            result.unmatched.append(node_id)
            continue
        top = [r for r in hits if r.priority == hits[0].priority]
        if len(top) > 1:
            result.diagnostics.append(
                error(
                    "GC-MAP-002",
                    f"ambiguous match: rules {', '.join(r.id for r in top)} share priority "
                    f"{top[0].priority}",
                    span=Span(path=node_id),
                )
            )
            continue
        scope = {
            "node": node,
            "out_degree": len(graph.out_edges(node_id)),
            "in_degree": len(graph.in_edges(node_id)),
        }
        result.emissions.append(Emission(top[0].id, node_id, _render(top[0].emit, scope)))
    return result


def lint(profile: Profile) -> list[Diagnostic]:
    """Static checks: overlapping same-priority rules (GC-MAP-002)."""
    out: list[Diagnostic] = []
    rules = list(profile.rules)
    for i, a in enumerate(rules):
        for b in rules[i + 1 :]:
            if a.priority == b.priority and _overlap(a.match, b.match):
                out.append(
                    error(
                        "GC-MAP-002",
                        f"rules {a.id} and {b.id} can match the same node at priority {a.priority}",
                        repair_hint="give one rule a higher priority or narrow its match",
                    )
                )
    return out


def _overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    for key in set(a) & set(b):
        if key.endswith("__in"):
            if not set(a[key]) & set(b[key]):
                return False
        elif a[key] != b[key]:
            return False
    for key in set(a) ^ set(b):  # x == v against x__in [..]
        base = key[:-4] if key.endswith("__in") else key
        other_key = base if key.endswith("__in") else base + "__in"
        if key in a and other_key in b:
            values, scalar = (
                (a[key], b[other_key]) if key.endswith("__in") else (b[other_key], a[key])
            )
            if scalar not in values:
                return False
        if key in b and other_key in a:
            values, scalar = (
                (b[key], a[other_key]) if key.endswith("__in") else (a[other_key], b[key])
            )
            if scalar not in values:
                return False
    return True
