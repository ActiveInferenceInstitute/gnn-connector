"""Additional Mermaid documentation views (#109): ER, mindmap, and Gantt.

Each view is a bidirectional L0 documentation projection over GNN-CIR sharing
:mod:`gnn_connector.connectors.mermaid.common` and :mod:`gnn_connector.cir.sidecar`:

* ``mermaid.er`` (``erDiagram``): variables and distributions as ER entities
  with role/dtype/shape attributes, and CIR edges as ER relationships.
* ``mermaid.mindmap`` (``mindmap``): hierarchical outline grouped by Agents,
  Hidden States, Observations, Actions, Parameters, Auxiliary, Distributions.
* ``mermaid.gantt`` (``gantt``): timeline of horizon steps, plan/trace
  annotations, or process phases grouped into sections.

All three emit a ``%% gnn-connector v=1 ...`` header and ``model.cir-sidecar.json``
so unchanged diagrams restore the exact CIR (L2, identical ``graph_id``), while
bare diagrams round-trip at L0 through their respective ``projection()``.
``validate_target`` validates diagram syntax with each view's subset parser and
reports the unpinned Mermaid CLI (``mmdc``) as ``unavailable``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.connectors.mermaid import common
from gnn_connector.core.diagnostics import Diagnostic, Span, error, info
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/vnd.mermaid"
MAX_LINES = 100_000

_ER_ENTITY_OPEN = re.compile(r"^(?P<id>[A-Za-z_][A-Za-z0-9_-]*)\s*\{$")
_ER_ATTR = re.compile(
    r"^(?P<dtype>[A-Za-z_][A-Za-z0-9_\[\]-]*)\s+(?P<name>[A-Za-z_][A-Za-z0-9_-]*)"
    r'(?:\s+"(?P<comment>[^"]*)")?$'
)
_ER_REL = re.compile(
    r"^(?P<a>[A-Za-z_][A-Za-z0-9_-]*)\s+"
    r"(?P<card>[|o}][|o{](?:--|\.\.)[|o}][|o{])\s+"
    r"(?P<b>[A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(?P<label>.+)$"
)
_SAFE_ER_ID = re.compile(r"[^A-Za-z0-9_]+")

_MINDMAP_SECTIONS: tuple[tuple[str, str], ...] = (
    ("Agents", "agent"),
    ("Hidden States", Role.HIDDEN_STATE.value),
    ("Observations", Role.OBSERVATION.value),
    ("Actions", Role.ACTION.value),
    ("Parameters", Role.PARAMETER.value),
    ("Auxiliary", Role.AUXILIARY.value),
    ("Distributions", "distribution"),
)
_SECTION_BY_LABEL = {label.lower(): key for label, key in _MINDMAP_SECTIONS}


def _safe_er_id(name: str, index: int, used: set[str]) -> str:
    base = _SAFE_ER_ID.sub("_", name).strip("_") or f"e{index}"
    if not base[0].isalpha():
        base = f"e_{base}"
    cand = base
    n = 1
    while cand in used:
        n += 1
        cand = f"{base}_{n}"
    used.add(cand)
    return cand


def _clean_text(text: str) -> str:
    return re.sub(r'[\r\n":]+', " ", str(text)).strip() or "item"


def _mmdc_unavailable(
    connector_id: str,
    artifact: Artifact,
    diagnostics: list[Diagnostic],
    extra: dict[str, Any],
) -> OperationResult:
    all_diags = [
        *diagnostics,
        info(
            "GC-MMD-043",
            "rendering with the Mermaid CLI is unavailable: no pinned mmdc tool",
        ),
    ]
    return OperationResult(
        "validate_target",
        connector_id,
        Outcome.OK,
        diagnostics=all_diags,
        inputs=[artifact.ref()],
        data={
            "structure": "ok" if not diagnostics else "failed",
            **extra,
            "mermaid_cli": {"outcome": "unavailable", "reason": "no pinned mmdc tool"},
        },
    ).settle()


# ===================================================================== ER
@dataclass
class _ErEntity:
    ident: str
    kind: str  # variable | distribution
    name: str
    role_or_family: str
    detail: str


@dataclass
class _ErView:
    entities: list[_ErEntity]
    relations: list[tuple[str, str, str]]  # (src_id, dst_id, kind)

    def comparable(self) -> dict[str, Any]:
        return {
            "entities": sorted([e.kind, e.name, e.role_or_family, e.detail] for e in self.entities),
            "relations": sorted([a, b, k] for a, b, k in self.relations),
        }


def _er_view(cir: CIRGraph) -> _ErView:
    used: set[str] = set()
    id_map: dict[str, str] = {}
    entities: list[_ErEntity] = []
    idx = 0
    for node in cir.variables():
        name = str(node.get("name") or node.id)
        eid = _safe_er_id(name, idx, used)
        idx += 1
        id_map[node.id] = eid
        role = str(node.get("role") or Role.AUXILIARY.value)
        decl = common.declaration_text(node) or "unspecified"
        entities.append(_ErEntity(eid, "variable", name, role, decl))
    for node in cir.distributions():
        name = str(node.get("name") or node.id)
        eid = _safe_er_id(name, idx, used)
        idx += 1
        id_map[node.id] = eid
        fam = str(node.get("family") or "distribution")
        shape = node.get("shape")
        detail = "x".join(str(x) for x in shape) if isinstance(shape, list) and shape else "tensor"
        entities.append(_ErEntity(eid, "distribution", name, fam, detail))

    relations: list[tuple[str, str, str]] = []
    seen_rel: set[tuple[str, str, str]] = set()
    for edge in sorted(cir.edges, key=Edge.sort_key):
        if edge.source in id_map and edge.target in id_map:
            triple = (id_map[edge.source], id_map[edge.target], edge.kind.value)
            if triple not in seen_rel:
                seen_rel.add(triple)
                relations.append(triple)
    return _ErView(entities, relations)


def _render_er(cir: CIRGraph, view: _ErView, sidecar_hash: str) -> str:
    title = str(cir.metadata.get("model_name") or "") or None
    lines = [
        *common.frontmatter(title),
        "erDiagram",
        common.header(cir=cir.graph_id, view="er", sidecar=sidecar_hash),
    ]
    for ent in view.entities:
        lines.append(f"  {ent.ident} {{")
        lines.append(f'    {ent.kind} {ent.role_or_family} "{_clean_text(ent.name)}|{ent.detail}"')
        lines.append("  }")
    for src, dst, kind in view.relations:
        lines.append(f"  {src} ||--o{{ {dst} : {kind}")
    return "\n".join(lines) + "\n"


@dataclass
class _ParsedEr:
    entities: dict[str, tuple[str, str, str, str]] = field(
        default_factory=dict
    )  # id -> (kind, name, role, detail)
    relations: list[tuple[str, str, str]] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)


def _parse_er(lines: list[str], file: str) -> _ParsedEr:
    parsed = _ParsedEr()
    started = False
    cur_entity: str | None = None
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("%%"):
            continue
        if not started:
            if line != "erDiagram":
                parsed.diagnostics.append(
                    error("GC-MMD-040", "not a Mermaid ER diagram", span=Span(file, lineno))
                )
                return parsed
            started = True
            continue
        if cur_entity is not None:
            if line == "}":
                cur_entity = None
                continue
            attr = _ER_ATTR.match(line)
            if attr:
                kind = attr.group("dtype")
                role = attr.group("name")
                comment = attr.group("comment") or ""
                if "|" in comment:
                    orig_name, detail = comment.split("|", 1)
                else:
                    orig_name, detail = cur_entity, comment or "unspecified"
                parsed.entities[cur_entity] = (
                    kind if kind in ("variable", "distribution") else "variable",
                    orig_name.strip() or cur_entity,
                    role,
                    detail.strip() or "unspecified",
                )
                continue
            parsed.diagnostics.append(
                error(
                    "GC-MMD-041",
                    f"cannot parse ER attribute {line[:80]!r}",
                    span=Span(file, lineno),
                )
            )
            continue
        opened = _ER_ENTITY_OPEN.match(line)
        if opened:
            cur_entity = opened.group("id")
            parsed.entities.setdefault(
                cur_entity, ("variable", cur_entity, Role.AUXILIARY.value, "unspecified")
            )
            continue
        rel = _ER_REL.match(line)
        if rel:
            a, b, lbl = rel.group("a"), rel.group("b"), rel.group("label").strip().strip('"')
            parsed.entities.setdefault(a, ("variable", a, Role.AUXILIARY.value, "unspecified"))
            parsed.entities.setdefault(b, ("variable", b, Role.AUXILIARY.value, "unspecified"))
            parsed.relations.append((a, b, lbl))
            continue
        parsed.diagnostics.append(
            error("GC-MMD-041", f"cannot parse ER line {line[:80]!r}", span=Span(file, lineno))
        )
    if not started:
        parsed.diagnostics.append(error("GC-MMD-040", "not a Mermaid ER diagram"))
    elif cur_entity is not None:
        parsed.diagnostics.append(error("GC-MMD-041", f"unclosed entity block {cur_entity!r}"))
    return parsed


class MermaidErConnector(Connector):
    """Mermaid ``erDiagram`` documentation view (``mermaid.er``)."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        view = _er_view(cir)
        if not view.entities:
            return OperationResult.unsupported(
                "export", self.id, "the model has no variables or distributions for an ER view"
            )
        side = sidecar.build(cir)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-MMD-ER-TENSORS",
                LossSeverity.INFO,
                "tensor values and equations are omitted from the ER view (kept in the sidecar)",
                recoverable_via="sidecar",
            )
        )
        loss.sidecars.append(sidecar.ref(side))
        text = _render_er(cir, view, side.hash)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.er.mmd", MEDIA_TYPE, text), side],
            data={"entities": len(view.entities), "relations": len(view.relations)},
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        try:
            text = src.text()
        except InputError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        meta, lines, problem = common.read_frontmatter(text)
        if len(lines) > MAX_LINES:
            return OperationResult.refused("import", self.id, [f"more than {MAX_LINES} lines"])
        loss.extend(common.frontmatter_loss(problem))
        loss.extend(common.directive_loss(lines))
        head = common.parse_header(lines)
        parsed = _parse_er(lines, src.name)
        if parsed.diagnostics:
            return OperationResult.failed(
                "import", self.id, "not a readable ER diagram", parsed.diagnostics
            )
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(metadata={"model_name": str(meta.get("title") or f"{src.name} (ER)")})
        node_ids: dict[str, str] = {}
        valid_roles = {r.value for r in Role}
        valid_edges = {e.value: e for e in EdgeKind}
        for order, (eid, (kind, name, role, detail)) in enumerate(parsed.entities.items()):
            if kind == "distribution":
                nid = f"d:{name}"
                while nid in graph.nodes:
                    nid = f"d:{eid}_{order}"
                shape = (
                    [int(x) for x in detail.split("x") if x.isdigit()]
                    if detail and detail != "tensor"
                    else []
                )
                attrs: dict[str, Any] = {
                    "name": name,
                    "family": role,
                    "values": "unspecified",
                    "order": order,
                }
                if shape:
                    attrs["shape"] = shape
                graph.add_node(Node(nid, NodeKind.DISTRIBUTION, origin, attrs))
                node_ids[eid] = nid
            else:
                nid = f"v:{name}"
                while nid in graph.nodes:
                    nid = f"v:{eid}_{order}"
                vrole = role if role in valid_roles else Role.AUXILIARY.value
                _, dims, dtype, _ = common.parse_label(
                    f"{name}[{detail}]" if detail != "unspecified" else name
                )
                size = dims[0] if dims and isinstance(dims[0], int) else None
                vattrs: dict[str, Any] = {
                    "name": name,
                    "role": vrole,
                    "order": order,
                    "domain": {"type": "categorical", "size": size},
                }
                if detail != "unspecified":
                    vattrs["declaration"] = detail
                if dims:
                    vattrs["dimensions"] = dims
                if dtype:
                    vattrs["dtype"] = "integer" if dtype == "int" else dtype
                graph.add_node(Node(nid, NodeKind.VARIABLE, origin, vattrs))
                node_ids[eid] = nid
        for a, b, label in parsed.relations:
            ek = valid_edges.get(label, EdgeKind.DEPENDS_ON)
            graph.add_edge(Edge(node_ids[a], node_ids[b], ek, origin))
        loss.add(
            LossItem(
                "LOSS-MMD-ER-TENSORS",
                LossSeverity.INFO,
                "ER diagrams carry no tensor values (attach sidecar to restore full model)",
                recoverable_via="sidecar",
            )
        )
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return _er_view(graph).comparable()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        _, lines, _ = common.read_frontmatter(text)
        parsed = _parse_er(lines, artifact.name)
        return _mmdc_unavailable(
            self.id,
            artifact,
            parsed.diagnostics,
            {"entities": len(parsed.entities), "relations": len(parsed.relations)},
        )


# ================================================================ MINDMAP
@dataclass
class _MindmapView:
    title: str
    branches: dict[str, list[str]]  # section_key -> sorted labels

    def comparable(self) -> dict[str, Any]:
        return {k: sorted(v) for k, v in sorted(self.branches.items()) if v}


def _mindmap_view(cir: CIRGraph) -> _MindmapView:
    branches: dict[str, list[str]] = {key: [] for _, key in _MINDMAP_SECTIONS}
    for node in sorted(cir.nodes_of(NodeKind.AGENT), key=lambda n: n.id):
        branches["agent"].append(_clean_text(str(node.get("name") or node.id)))
    for node in cir.variables():
        role = str(node.get("role") or Role.AUXILIARY.value)
        name = _clean_text(str(node.get("name") or node.id))
        if role in branches:
            branches[role].append(name)
    for node in cir.distributions():
        branches["distribution"].append(_clean_text(str(node.get("name") or node.id)))
    title = _clean_text(str(cir.metadata.get("model_name") or "GNN Model"))
    return _MindmapView(title, {k: sorted(set(v)) for k, v in branches.items() if v})


def _render_mindmap(cir: CIRGraph, view: _MindmapView, sidecar_hash: str) -> str:
    title = str(cir.metadata.get("model_name") or "") or None
    lines = [
        *common.frontmatter(title),
        "mindmap",
        common.header(cir=cir.graph_id, view="mindmap", sidecar=sidecar_hash),
        f"  root(({view.title}))",
    ]
    for label, key in _MINDMAP_SECTIONS:
        items = view.branches.get(key)
        if not items:
            continue
        lines.append(f"    {label}")
        for item in items:
            lines.append(f"      {item}")
    return "\n".join(lines) + "\n"


@dataclass
class _ParsedMindmap:
    title: str | None = None
    branches: dict[str, list[str]] = field(default_factory=dict)
    diagnostics: list[Diagnostic] = field(default_factory=list)


def _strip_mindmap_shape(text: str) -> str:
    s = text.strip()
    for open_d, close_d in (
        ("root((", "))"),
        ("((", "))"),
        ("(", ")"),
        ("[", "]"),
        ("{{", "}}"),
    ):
        if s.startswith(open_d) and s.endswith(close_d) and len(s) > len(open_d) + len(close_d):
            return s[len(open_d) : -len(close_d)].strip()
    return s


def _parse_mindmap(lines: list[str], file: str) -> _ParsedMindmap:
    parsed = _ParsedMindmap()
    started = False
    root_indent: int | None = None
    section_indent: int | None = None
    cur_section: str = Role.AUXILIARY.value
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("%%"):
            continue
        if not started:
            if stripped != "mindmap":
                parsed.diagnostics.append(
                    error("GC-MMD-050", "not a Mermaid mindmap", span=Span(file, lineno))
                )
                return parsed
            started = True
            continue
        indent = len(raw) - len(raw.lstrip(" \t"))
        label = _strip_mindmap_shape(stripped)
        if root_indent is None:
            root_indent = indent
            parsed.title = label
            continue
        if indent <= root_indent:
            parsed.diagnostics.append(
                error(
                    "GC-MMD-051",
                    "mindmap node is not indented under the root",
                    span=Span(file, lineno),
                )
            )
            continue
        if section_indent is None or indent <= section_indent:
            section_indent = indent
            mapped = _SECTION_BY_LABEL.get(label.lower())
            if mapped is not None:
                cur_section = mapped
            else:
                cur_section = Role.AUXILIARY.value
                parsed.branches.setdefault(cur_section, []).append(label)
            continue
        parsed.branches.setdefault(cur_section, []).append(label)
    if not started:
        parsed.diagnostics.append(error("GC-MMD-050", "not a Mermaid mindmap"))
    elif root_indent is None:
        parsed.diagnostics.append(error("GC-MMD-051", "mindmap has no root node"))
    return parsed


class MermaidMindmapConnector(Connector):
    """Mermaid ``mindmap`` documentation view (``mermaid.mindmap``)."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        view = _mindmap_view(cir)
        if not view.branches:
            return OperationResult.unsupported(
                "export", self.id, "the model has no nodes to outline in a mindmap"
            )
        side = sidecar.build(cir)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-MMD-MINDMAP-STRUCTURE",
                LossSeverity.INFO,
                "edges, domains and tensor values are omitted from the mindmap (kept in sidecar)",
                recoverable_via="sidecar",
            )
        )
        loss.sidecars.append(sidecar.ref(side))
        text = _render_mindmap(cir, view, side.hash)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.mindmap.mmd", MEDIA_TYPE, text), side],
            data={
                "sections": sorted(view.branches),
                "items": sum(len(v) for v in view.branches.values()),
            },
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        try:
            text = src.text()
        except InputError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        meta, lines, problem = common.read_frontmatter(text)
        if len(lines) > MAX_LINES:
            return OperationResult.refused("import", self.id, [f"more than {MAX_LINES} lines"])
        loss.extend(common.frontmatter_loss(problem))
        loss.extend(common.directive_loss(lines))
        head = common.parse_header(lines)
        parsed = _parse_mindmap(lines, src.name)
        if parsed.diagnostics:
            return OperationResult.failed(
                "import", self.id, "not a readable mindmap", parsed.diagnostics
            )
        origin = Origin(self.id, src.hash)
        title = str(meta.get("title") or parsed.title or f"{src.name} (mindmap)")
        graph = CIRGraph(metadata={"model_name": title})
        order = 0
        for key, items in sorted(parsed.branches.items()):
            for name in items:
                if key == "agent":
                    nid = f"agent:{name}"
                    if nid not in graph.nodes:
                        graph.add_node(Node(nid, NodeKind.AGENT, origin, {"name": name}))
                elif key == "distribution":
                    nid = f"d:{name}"
                    if nid not in graph.nodes:
                        graph.add_node(
                            Node(
                                nid,
                                NodeKind.DISTRIBUTION,
                                origin,
                                {
                                    "name": name,
                                    "family": name[:1] or "D",
                                    "values": "unspecified",
                                    "order": order,
                                },
                            )
                        )
                        order += 1
                else:
                    nid = f"v:{name}"
                    if nid not in graph.nodes:
                        graph.add_node(
                            Node(
                                nid,
                                NodeKind.VARIABLE,
                                origin,
                                {
                                    "name": name,
                                    "role": key,
                                    "order": order,
                                    "domain": {"type": "categorical", "size": None},
                                },
                            )
                        )
                        order += 1
        loss.add(
            LossItem(
                "LOSS-MMD-MINDMAP-STRUCTURE",
                LossSeverity.INFO,
                "mindmap imports node outlines without edges or tensors (use sidecar to restore)",
                recoverable_via="sidecar",
            )
        )
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return _mindmap_view(graph).comparable()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        _, lines, _ = common.read_frontmatter(text)
        parsed = _parse_mindmap(lines, artifact.name)
        return _mmdc_unavailable(
            self.id,
            artifact,
            parsed.diagnostics,
            {"sections": sorted(parsed.branches)},
        )
