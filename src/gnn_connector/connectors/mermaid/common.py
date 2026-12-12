"""Shared Mermaid helpers: header comment, frontmatter, identifiers, declarations.

Exports start with optional YAML frontmatter (``title``) and one comment line
``%% gnn-connector key=value ...`` carrying the CIR id and the hash of the
sidecar (:mod:`gnn_connector.cir.sidecar`). A Mermaid file written by hand has
neither; import then falls back to defaults and records what must be completed.
"""

from __future__ import annotations

import json
import re
from typing import Any

import yaml

from gnn_connector.cir import sidecar
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.gnn_bridge.to_cir import parse_declaration

COMMENT = "%%"
SAFE_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RESERVED = frozenset(
    {
        "end",
        "graph",
        "subgraph",
        "flowchart",
        "style",
        "class",
        "classDef",
        "click",
        "direction",
        "default",
        "linkStyle",
        "state",
        "note",
    }
)
_DECL = re.compile(r"^(?P<name>[^\[\]]+?)\s*(?:\[(?P<decl>.*)\])?$")


def mermaid_id(name: str, index: int, used: set[str]) -> str:
    candidate = name if SAFE_ID.match(name) and name not in RESERVED else f"n{index}"
    while candidate in used:
        candidate = f"{candidate}_{index}"
    used.add(candidate)
    return candidate


def header(**fields: str | None) -> str:
    return f"  {COMMENT} {sidecar.header_fields(**fields)}"


def frontmatter(title: str | None) -> list[str]:
    if not title:
        return []
    return ["---", "title: " + json.dumps(title, ensure_ascii=False), "---"]


def read_frontmatter(text: str) -> tuple[dict[str, Any], list[str], str | None]:
    """(frontmatter mapping, remaining lines, problem): unreadable YAML is skipped and
    named in ``problem`` so the importer can report it."""
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                try:
                    meta = yaml.safe_load("\n".join(lines[1:index])) or {}
                except yaml.YAMLError as exc:
                    return {}, lines[index + 1 :], f"frontmatter is not YAML: {exc}"
                if not isinstance(meta, dict):
                    return {}, lines[index + 1 :], "frontmatter is not a mapping"
                return meta, lines[index + 1 :], None
    return {}, lines, None


def split_frontmatter(text: str) -> tuple[dict[str, Any], list[str]]:
    meta, lines, _ = read_frontmatter(text)
    return meta, lines


def directive_loss(lines: list[str]) -> list[LossItem]:
    """``%%{init: ...}%%`` directives configure rendering only; report them."""
    count = sum(1 for line in lines if line.strip().startswith("%%{"))
    if not count:
        return []
    return [LossItem("LOSS-MMD-STYLE", LossSeverity.INFO, f"{count} init directive(s)")]


def frontmatter_loss(problem: str | None) -> list[LossItem]:
    if problem is None:
        return []
    return [LossItem("LOSS-MMD-FRONTMATTER", LossSeverity.WARN, problem.splitlines()[0])]


def parse_header(lines: list[str]) -> dict[str, str]:
    return sidecar.parse_header(lines, COMMENT)


def declaration_text(node: Any) -> str | None:
    if node.get("declaration"):
        return str(node.get("declaration"))
    dims = node.get("dimensions") or node.get("shape")
    if not dims:
        domain = node.get("domain") or {}
        size = domain.get("size", domain.get("dim"))
        dims = [size] if size else None
    if not dims:
        return None
    dtype = node.get("dtype") or "float"
    return ",".join(str(d) for d in dims) + f",type={'int' if dtype == 'integer' else dtype}"


def parse_label(label: str) -> tuple[str, list[Any], str | None, str | None]:
    """``name[4,1,type=float]`` -> (name, dims, dtype, raw declaration)."""
    match = _DECL.match(label.strip())
    if not match:
        return label.strip(), [], None, None
    decl = match.group("decl")
    dims, dtype = parse_declaration(decl)
    return match.group("name").strip(), dims, dtype, decl
