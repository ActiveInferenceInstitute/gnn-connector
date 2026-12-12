"""``mermaid.sequence``: the perception-action loop as a Mermaid sequence diagram (SPEC 23.3).

A documentation view (L0) of who sends what to whom in one time step:

* participants are the environment (``env``, the generative process) and the
  agents: the model's ``Agent`` nodes, or one ``agent`` (aliased with the
  model's name) when it has none;
* inside ``loop each time step``, every observation variable is a message
  ``env ->> agent: o[3,1,type=int]`` to the agent that contains it, every
  action variable a message ``agent ->> env: u[1,type=int]``, and every
  ``communicates_with`` edge between agents a dashed message;
* the hidden-state factors are a note over ``env``.

Import reads the same subset of the ``sequenceDiagram`` grammar (Mermaid
12.4 ``sequenceDiagram.jison``): participants and actors with aliases,
messages with every arrow form, notes, titles, comments and the block
statements (``loop``, ``alt``/``else``, ``opt``, ``par``/``and``,
``critical``/``option``, ``break``, ``rect``, ``box``), whose structure is
dropped and reported. Messages from the environment become observation
variables of the receiving agent, messages to it action variables, messages
between agents ``communicates_with`` edges. With the exported sidecar the
full model is restored (``cir.sidecar``).

``validate_target`` checks the document structurally with the same parser;
the Mermaid CLI (``mmdc``, a Node.js and headless-browser tool) is not
pinned here, so its rendering check is reported as ``unavailable``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.connectors.graphview import containers
from gnn_connector.connectors.mermaid import common
from gnn_connector.core.diagnostics import Diagnostic, Span, error, info
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/vnd.mermaid"
ENV = "env"
DEFAULT_AGENT = "agent"
MAX_LINES = 100_000
# Arrows of sequenceDiagram.jison, longest first so "-->>" is not read as "->".
ARROWS = (
    "<<-->>",
    "<<->>",
    "-->>",
    "->>",
    "-->",
    "->",
    "--x",
    "-x",
    "--)",
    "-)",
)
_ACTOR = r"[^<>:\n,;@\s+\-][^<>:\n,;@\s]*?"
_SIGNAL = re.compile(
    rf"^(?P<a>{_ACTOR})\s*(?P<arrow>{'|'.join(re.escape(a) for a in ARROWS)})\s*"
    rf"(?P<act>[+-]?)\s*(?P<b>{_ACTOR})\s*:(?P<text>[^#;]*)$"
)
_PARTICIPANT = re.compile(
    r"^(?P<kind>participant|actor)\s+(?P<id>[^<>:\n,;@\s]+)(?:\s+as\s+(?P<alias>[^#;]*))?$",
    re.IGNORECASE,
)
_NOTE = re.compile(
    r"^note\s+(?P<place>left of|right of|over)\s+(?P<who>[^:]+?)\s*:(?P<text>[^#;]*)$",
    re.IGNORECASE,
)
_BLOCKS = ("loop", "alt", "opt", "par", "par_over", "critical", "break", "rect", "box")
_SECTIONS = ("else", "and", "option")
_IGNORED = ("autonumber", "activate", "deactivate", "create", "destroy", "link", "links",
            "properties", "details", "accTitle", "accDescr")  # fmt: skip
_IGNORED_LOWER = frozenset(w.lower() for w in _IGNORED)
_TEXT_UNSAFE = re.compile(r"[#;\n]")


def _safe(text: str) -> str:
    return _TEXT_UNSAFE.sub(" ", text).strip()


@dataclass(frozen=True)
class Message:
    source: str
    target: str
    name: str
    role: str  # observation, action, communication
    declaration: str | None = None


@dataclass
class View:
    agents: list[str]
    messages: list[Message]
    hidden: list[tuple[str, str | None]]
    aliases: dict[str, str] = field(default_factory=dict)

    def comparable(self) -> dict[str, Any]:
        return {
            "agents": sorted(self.agents),
            "messages": sorted(
                [m.source, m.target, m.name, m.role, m.declaration or ""] for m in self.messages
            ),
            "hidden": sorted([n, d or ""] for n, d in self.hidden),
        }


def sequence_view(cir: CIRGraph) -> View:
    """What the diagram shows of a CIR model (also its L0 projection)."""
    used: set[str] = {ENV}
    agents = sorted(cir.nodes_of(NodeKind.AGENT), key=lambda n: (n.get("order", 1 << 30), n.id))
    ids: dict[str, str] = {}
    for index, node in enumerate(agents):
        ids[node.id] = common.mermaid_id(str(node.get("name") or node.id), index, used)
    names = list(ids.values()) or [DEFAULT_AGENT]
    owner = containers(cir)
    messages: list[Message] = []
    hidden: list[tuple[str, str | None]] = []
    for node in cir.variables():
        role = node.get("role")
        name = str(node.get("name"))
        decl = common.declaration_text(node)
        agent = ids.get(owner.get(node.id, ""), names[0])
        if role == Role.OBSERVATION.value:
            messages.append(Message(ENV, agent, name, "observation", decl))
        elif role == Role.ACTION.value:
            messages.append(Message(agent, ENV, name, "action", decl))
        elif role == Role.HIDDEN_STATE.value:
            hidden.append((name, decl))
    for edge in sorted(cir.edges_of(EdgeKind.COMMUNICATES_WITH), key=Edge.sort_key):
        if edge.source in ids and edge.target in ids:
            label = str(edge.get("label") or edge.get("name") or "message")
            messages.append(Message(ids[edge.source], ids[edge.target], label, "communication"))
    aliases = {
        ids[n.id]: str(n.get("label") or n.get("name"))
        for n in agents
        if (n.get("label") or n.get("name")) != ids[n.id]
    }
    return View(names, messages, hidden, aliases)


def _message_line(message: Message) -> str:
    arrow = "-->>" if message.role == "communication" else "->>"
    text = f"{message.name}[{message.declaration}]" if message.declaration else message.name
    return f"    {message.source}{arrow}{message.target}: {_safe(text)}"


def render(cir: CIRGraph, view: View, sidecar_hash: str) -> str:
    title = str(cir.metadata.get("model_name") or "") or None
    lines = [
        *common.frontmatter(title),
        "sequenceDiagram",
        common.header(cir=cir.graph_id, environment=ENV, sidecar=sidecar_hash),
        "  participant env as Environment",
    ]
    for agent in view.agents:
        alias = view.aliases.get(agent) or (title if agent == DEFAULT_AGENT else None)
        lines.append(f"  participant {agent}" + (f" as {_safe(alias)}" if alias else ""))
    if view.hidden:
        hidden = " ".join(f"{n}[{d}]" if d else n for n, d in view.hidden)
        lines.append(f"  Note over env: hidden {_safe(hidden)}")
    if view.messages:
        lines.append("  loop each time step")
        lines += [_message_line(m) for m in view.messages]
        lines.append("  end")
    return "\n".join(lines) + "\n"


@dataclass
class Parsed:
    participants: dict[str, str | None] = field(default_factory=dict)  # id -> alias
    messages: list[tuple[str, str, str, str, int]] = field(default_factory=list)
    notes: list[tuple[list[str], str]] = field(default_factory=list)
    title: str | None = None
    blocks: int = 0
    ignored: int = 0
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def participant(self, ident: str) -> None:
        self.participants.setdefault(ident, None)


def parse(lines: list[str], file: str) -> Parsed:
    """The supported subset (see the module docstring); unknown lines are errors."""
    parsed = Parsed()
    depth = 0
    started = False
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("%%"):
            continue
        if not started:
            if line != "sequenceDiagram":
                parsed.diagnostics.append(
                    error("GC-MMD-030", "not a Mermaid sequence diagram", span=Span(file, number))
                )
                return parsed
            started = True
            continue
        word = line.split(None, 1)[0]
        keyword = word.lower()
        if keyword in _BLOCKS:
            depth += 1
            parsed.blocks += 1
            continue
        if keyword in _SECTIONS:
            if depth == 0:
                parsed.diagnostics.append(
                    error("GC-MMD-031", f"{word!r} outside a block", span=Span(file, number))
                )
            continue
        if keyword == "end":
            if depth == 0:
                parsed.diagnostics.append(
                    error("GC-MMD-031", "'end' without a block", span=Span(file, number))
                )
            depth = max(0, depth - 1)
            continue
        if keyword == "title" or line.lower().startswith("title:"):
            parsed.title = line.split(None, 1)[1].lstrip(":").strip() if " " in line else ""
            continue
        participant = _PARTICIPANT.match(line)
        if participant:
            alias = (participant.group("alias") or "").strip() or None
            parsed.participants[participant.group("id")] = alias
            continue
        note = _NOTE.match(line)
        if note:
            who = [w.strip() for w in note.group("who").split(",") if w.strip()]
            for ident in who:
                parsed.participant(ident)
            parsed.notes.append((who, note.group("text").strip()))
            continue
        if keyword.rstrip(":") in _IGNORED_LOWER:
            parsed.ignored += 1
            continue
        signal = _SIGNAL.match(line)
        if signal:
            a, b = signal.group("a").strip(), signal.group("b").strip()
            parsed.participant(a)
            parsed.participant(b)
            parsed.messages.append(
                (a, b, signal.group("arrow"), signal.group("text").strip(), number)
            )
            continue
        parsed.diagnostics.append(
            error("GC-MMD-032", f"cannot parse {line[:80]!r}", span=Span(file, number))
        )
    if not started:
        parsed.diagnostics.append(error("GC-MMD-030", "not a Mermaid sequence diagram"))
    elif depth:
        parsed.diagnostics.append(error("GC-MMD-031", f"{depth} block(s) without 'end'"))
    return parsed


def _variable(name: str, decl: str | None, role: Role, origin: Origin, order: int) -> Node:
    _, dims, dtype, _ = common.parse_label(f"{name}[{decl}]" if decl else name)
    attrs: dict[str, Any] = {"name": name, "role": role.value, "order": order}
    if decl:
        attrs["declaration"] = decl
    if dims:
        attrs["dimensions"] = dims
    if dtype:
        attrs["dtype"] = "integer" if dtype == "int" else dtype
    size = dims[0] if dims and isinstance(dims[0], int) else None
    attrs["domain"] = {"type": "categorical", "size": size}  # the view does not say
    return Node(f"v:{name}", NodeKind.VARIABLE, origin, attrs)


class MermaidSequenceConnector(Connector):
    """Implements the directions declared in ``mermaid.sequence.yaml``."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        view = sequence_view(cir)
        if not view.messages and not view.hidden:
            return OperationResult.unsupported(
                "export", self.id, "the model has no variables to show in a sequence view"
            )
        side = sidecar.build(cir)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-MMD-SEQ-TENSORS",
                LossSeverity.INFO,
                "distributions, connections and parameters are not shown (kept in the sidecar)",
                recoverable_via="sidecar",
            )
        )
        auxiliary = [n for n in cir.variables(Role.AUXILIARY)] + list(cir.variables(Role.PARAMETER))
        if auxiliary:
            loss.add(
                LossItem(
                    "LOSS-MMD-SEQ-AUXILIARY",
                    LossSeverity.INFO,
                    f"{len(auxiliary)} auxiliary or parameter variable(s) are not shown",
                    recoverable_via="sidecar",
                )
            )
        loss.sidecars.append(sidecar.ref(side))
        text = render(cir, view, side.hash)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.sequence.mmd", MEDIA_TYPE, text), side],
            data={"participants": [ENV, *view.agents], "messages": len(view.messages)},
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
        parsed = parse(lines, src.name)
        if parsed.diagnostics:
            return OperationResult.failed(
                "import", self.id, "not a readable sequence diagram", parsed.diagnostics
            )
        environment = head.get("environment") or (ENV if ENV in parsed.participants else None)
        graph = self._graph(parsed, environment, meta, src, loss)
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _graph(
        self,
        parsed: Parsed,
        environment: str | None,
        meta: dict[str, Any],
        src: Source,
        loss: LossReport,
    ) -> CIRGraph:
        origin = Origin(self.id, src.hash)
        agents = [p for p in parsed.participants if p != environment]
        title = meta.get("title") or parsed.title
        if not title and agents == [DEFAULT_AGENT]:
            title = parsed.participants.get(DEFAULT_AGENT)
        graph = CIRGraph(metadata={"model_name": str(title or f"{src.name} (sequence diagram)")})
        implicit = agents == [DEFAULT_AGENT] and environment is not None
        if not implicit:
            for order, agent in enumerate(agents):
                alias = parsed.participants.get(agent)
                graph.add_node(
                    Node(
                        f"agent:{agent}",
                        NodeKind.AGENT,
                        origin,
                        {"name": agent, "order": order, **({"label": alias} if alias else {})},
                    )
                )
        order = 0
        for who, text in parsed.notes:
            if environment in who and text.startswith("hidden "):
                for item in text[len("hidden ") :].split():
                    name, _, _, decl = common.parse_label(item)
                    if f"v:{name}" not in graph.nodes:
                        graph.add_node(_variable(name, decl, Role.HIDDEN_STATE, origin, order))
                        order += 1
            else:
                loss.add(LossItem("LOSS-MMD-SEQ-NOTES", LossSeverity.INFO, f"note: {text[:60]}"))
        for source, target, arrow, text, line in parsed.messages:
            name, _, _, decl = common.parse_label(text) if text else (f"m{line}", [], None, None)
            role = (
                Role.OBSERVATION
                if source == environment
                else Role.ACTION
                if target == environment
                else None
            )
            if role is None or not re.fullmatch(r"[^\s\[\]]+", name or ""):
                if source == target or implicit:
                    loss.add(LossItem("LOSS-MMD-SEQ-MESSAGE", LossSeverity.WARN, f"line {line}"))
                    continue
                graph.add_edge(
                    Edge(
                        f"agent:{source}",
                        f"agent:{target}",
                        EdgeKind.COMMUNICATES_WITH,
                        origin,
                        {"label": text, "arrow": arrow},
                    )
                )
                continue
            if f"v:{name}" in graph.nodes:
                loss.add(LossItem("LOSS-MMD-SEQ-REPEATED", LossSeverity.INFO, f"{name} sent again"))
                continue
            graph.add_node(_variable(name, decl, role, origin, order))
            order += 1
            owner = target if role is Role.OBSERVATION else source
            if not implicit:
                graph.add_edge(Edge(f"agent:{owner}", f"v:{name}", EdgeKind.CONTAINS, origin))
        if parsed.blocks:
            loss.add(
                LossItem(
                    "LOSS-MMD-SEQ-BLOCKS",
                    LossSeverity.INFO,
                    f"{parsed.blocks} block(s) (loop, alt, opt, par, ...) are flattened",
                )
            )
        if parsed.ignored:
            loss.add(
                LossItem(
                    "LOSS-MMD-SEQ-IGNORED",
                    LossSeverity.INFO,
                    f"{parsed.ignored} activation, numbering, link or accessibility statement(s)",
                )
            )
        if environment is None:
            loss.add(
                LossItem(
                    "LOSS-MMD-SEQ-NO-ENVIRONMENT",
                    LossSeverity.WARN,
                    "no environment participant: messages are agent communication only",
                )
            )
        loss.add(
            LossItem(
                "LOSS-MMD-SEQ-DOMAINS",
                LossSeverity.INFO,
                "a sequence view does not say whether a factor is categorical or continuous; "
                "categorical is assumed",
                recoverable_via="sidecar",
            )
        )
        graph.metadata["completion_required"] = [
            "distributions: a sequence view carries no tensors (use the sidecar)"
        ]
        return graph

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return sequence_view(graph).comparable()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structure with the subset parser; the Mermaid CLI is not pinned (unavailable)."""
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        _, lines, _ = common.read_frontmatter(text)
        parsed = parse(lines, artifact.name)
        diagnostics = list(parsed.diagnostics)
        diagnostics.append(
            info(
                "GC-MMD-033",
                "rendering with the Mermaid CLI is unavailable: no pinned mmdc tool",
            )
        )
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[artifact.ref()],
            data={
                "structure": "ok" if not parsed.diagnostics else "failed",
                "participants": sorted(parsed.participants),
                "messages": len(parsed.messages),
                "mermaid_cli": {"outcome": "unavailable", "reason": "no pinned mmdc tool"},
            },
        )
        return result.settle()
