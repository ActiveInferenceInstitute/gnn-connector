"""``plantuml.activity``: PlantUML activity diagrams <-> BPMN-style process CIR (W1).

The activity syntax (PlantUML's "new" activity diagrams) is block-structured,
so export *structures* the process flow graph and import builds a flow graph
from the blocks. Both sides meet in one block tree, which is also the L1
round-trip view:

=======================  ==================================================
PlantUML                 process CIR (``bpmn.process`` conventions)
=======================  ==================================================
``start``                start event
``:Receive order;``      task (intermediate events are drawn as activities)
``if (In stock?) then (yes)`` / ``else (no)`` / ``endif``
                         exclusive split, flows labeled ``yes``/``no``, join
``switch`` / ``case``    exclusive split with three or more branches
``fork`` / ``fork again`` / ``end fork``
                         parallel split and join
``|Sales|``              lane (an ``Agent`` with ``variant: lane``)
``stop`` / ``end``       end event
=======================  ==================================================

A split's branches end at its immediate post-dominator (the join, or a task
where branches meet); cycles and unstructured splits are ``unsupported``.
Import derives a GNN model with a ``bpmn.process`` mapping profile
(``bpmn.skeleton`` by default). Gateway conditions travel as the flow labels;
the full CIR travels in the hash-bound sidecar named in the ``'`` header.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.bpmn.parse import flow_nodes
from gnn_connector.connectors.bpmn.semantics import SemanticsError
from gnn_connector.connectors.bpmn.skeleton import build_profile_model
from gnn_connector.connectors.bpmn.write import derive_process, has_process
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.mapping.engine import load_profile

MEDIA_TYPE = "text/vnd.plantuml"
COMMENT = "'"
PROFILES = ("bpmn.skeleton", "bpmn.reactive", "bpmn.agentic")
SPLITS = {"exclusive", "inclusive", "event", "complex"}
GATEWAYS = SPLITS | {"parallel"}
MAX_LINES = 50_000
MAX_DEPTH = 64


class Unstructured(ValueError):
    """The process graph has no block structure (``unsupported``)."""


class PumlError(ValueError):
    """The text is not a supported activity diagram (``failed``)."""


# ------------------------------------------------------------------ block tree
@dataclass
class Act:
    name: str
    lane: str | None = None


@dataclass
class Branch:
    label: str | None
    body: list[Any] = field(default_factory=list)


@dataclass
class Choice:
    test: str
    branches: list[Branch]
    parallel: bool = False


Block = Act | Choice | str  # "start" | "stop"


def comparable(blocks: list[Block], lane: list[str | None] | None = None) -> list[Any]:
    """The block tree as data; an activity without a lane is in the lane drawn last
    before it (PlantUML has no way back to "no lane")."""
    current: list[str | None] = lane if lane is not None else [None]
    out: list[Any] = []
    for block in blocks:
        if isinstance(block, str):
            out.append(block)
        elif isinstance(block, Act):
            current[0] = block.lane if block.lane is not None else current[0]
            out.append(["activity", block.name, current[0]])
        else:
            out.append(
                [
                    "fork" if block.parallel else "if",
                    "" if block.parallel else block.test,
                    [[b.label or "", comparable(b.body, current)] for b in block.branches],
                ]
            )
    return out


# ------------------------------------------------------------------ structuring
class _Structurer:
    def __init__(self, graph: CIRGraph) -> None:
        self.graph = graph
        self.nodes = {n.id: n for n in flow_nodes(graph)}
        self.flows: dict[str, list[Edge]] = {k: [] for k in self.nodes}
        self.incoming: dict[str, int] = dict.fromkeys(self.nodes, 0)
        for edge in sorted(
            graph.edges_of(EdgeKind.FLOWS_TO), key=lambda e: (e.get("order", 0), e.target)
        ):
            if edge.source in self.nodes and edge.target in self.nodes:
                self.flows[edge.source].append(edge)
                self.incoming[edge.target] += 1
        self.lane = {
            e.target: str(graph.nodes[e.source].get("name") or e.source)
            for e in graph.edges_of(EdgeKind.CONTAINS)
            if graph.nodes[e.source].kind is NodeKind.AGENT
            and graph.nodes[e.source].get("variant") == "lane"
        }
        self.loss: list[LossItem] = []
        self._check_acyclic()
        self.pdom = self._post_dominators()

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}
        for root in self.nodes:
            stack = [(root, iter(self.flows[root]))]
            if root in state:
                continue
            state[root] = 1
            while stack:
                node, edges = stack[-1]
                edge = next(edges, None)
                if edge is None:
                    state[node] = 2
                    stack.pop()
                    continue
                if state.get(edge.target) == 1:
                    raise Unstructured("the process has a cycle (loops are not drawn in v1)")
                if edge.target not in state:
                    state[edge.target] = 1
                    stack.append((edge.target, iter(self.flows[edge.target])))

    def _post_dominators(self) -> dict[str, set[str]]:
        exit_ = "\x00exit"
        everything = set(self.nodes) | {exit_}
        pdom = {n: set(everything) for n in self.nodes}
        changed = True
        while changed:
            changed = False
            for n in self.nodes:
                succ = [e.target for e in self.flows[n]]
                new = {n} | (set.intersection(*(pdom[s] for s in succ)) if succ else {exit_})
                if new != pdom[n]:
                    pdom[n], changed = new, True
        return pdom

    def ipd(self, node: str) -> str | None:
        strict = self.pdom[node] - {node}
        for candidate in strict:
            if candidate in self.nodes and strict - {candidate} <= self.pdom[candidate]:
                return candidate
        return None  # only the virtual exit post-dominates: branches end separately

    def name(self, node: str) -> str:
        n = self.nodes[node]
        return str(n.get("name") or n.get("bpmn_id") or node)

    def walk(self, node: str | None, stop: str | None, depth: int = 0) -> list[Block]:
        if depth > MAX_DEPTH:
            raise Unstructured(f"splits nested deeper than {MAX_DEPTH}")
        out: list[Block] = []
        while node is not None and node != stop:
            n = self.nodes[node]
            variant = str(n.get("variant"))
            flows = self.flows[node]
            if variant == "start":
                out.append("start")
            elif variant == "end":
                out.append("stop")
                return out
            elif variant in GATEWAYS and len(flows) > 1:
                merge = self.ipd(node)
                parallel = variant == "parallel"
                if variant in ("inclusive", "event", "complex"):
                    self.loss.append(
                        LossItem(
                            "LOSS-PUML-ACT-GATEWAY",
                            LossSeverity.WARN,
                            f"{variant} gateway drawn as an exclusive if/switch",
                            scope=node,
                        )
                    )
                if merge is not None and self.nodes[merge].get("variant") in GATEWAYS:
                    if (self.nodes[merge].get("variant") == "parallel") != parallel:
                        raise Unstructured(f"{node}: split and join gateway types differ")
                elif parallel and merge is not None:
                    raise Unstructured(f"{node}: parallel branches do not meet at a join")
                branches = [
                    Branch(
                        str(e.get("name") or e.get("guard") or "") or None,
                        self.walk(e.target, merge, depth + 1),
                    )
                    for e in flows
                ]
                out.append(Choice("" if parallel else self.name(node), branches, parallel))
                if merge is None:
                    return out
                joined = self.nodes[merge]
                if joined.get("variant") in GATEWAYS and len(self.flows[merge]) <= 1:
                    node = self.flows[merge][0].target if self.flows[merge] else None
                else:
                    node = merge
                continue
            elif variant in GATEWAYS:
                pass  # a pass-through or a join reached in sequence
            else:
                if variant not in ("task", "call", "subprocess"):
                    self.loss.append(
                        LossItem(
                            "LOSS-PUML-ACT-EVENT",
                            LossSeverity.INFO,
                            f"{variant} event drawn as an activity",
                            scope=node,
                        )
                    )
                out.append(Act(self.name(node), self.lane.get(node)))
                if len(flows) > 1:
                    raise Unstructured(f"{node}: several outgoing flows without a gateway")
            node = flows[0].target if flows else None
        return out

    def tree(self) -> list[Block]:
        starts = [k for k, n in self.nodes.items() if n.get("variant") == "start"]
        if len(starts) != 1:
            raise Unstructured(f"{len(starts)} start events (exactly one is drawn)")
        blocks = self.walk(starts[0], None)
        drawn = _count_acts(blocks)
        others = [
            k for k, n in self.nodes.items() if n.get("variant") not in GATEWAYS | {"start", "end"}
        ]
        if drawn < len(others):
            raise Unstructured("some flow nodes are not reachable in block structure")
        return blocks


def _count_acts(blocks: list[Block]) -> int:
    total = 0
    for block in blocks:
        if isinstance(block, Act):
            total += 1
        elif isinstance(block, Choice):
            total += sum(_count_acts(b.body) for b in block.branches)
    return total


def structure(graph: CIRGraph) -> tuple[list[Block], list[LossItem]]:
    native = graph if has_process(graph) else derive_process(graph)
    walker = _Structurer(native)
    return walker.tree(), walker.loss


# ------------------------------------------------------------------ text
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("(", "[").replace(")", "]").strip()


def render(blocks: list[Block], indent: int, lines: list[str], lane: list[str | None]) -> None:
    pad = "  " * indent
    for block in blocks:
        if isinstance(block, str):
            lines.append(pad + block)
        elif isinstance(block, Act):
            if block.lane is not None and block.lane != lane[0]:
                lines.append(f"|{_clean(block.lane).replace('|', '/')}|")
                lane[0] = block.lane
            lines.append(f"{pad}:{block.name.replace(chr(10), ' ').strip()};")
        elif block.parallel:
            for k, branch in enumerate(block.branches):
                lines.append(pad + ("fork" if k == 0 else "fork again"))
                render(branch.body, indent + 1, lines, lane)
            lines.append(pad + "end fork")
        elif len(block.branches) == 2:
            first, second = block.branches
            then = f" ({_clean(first.label)})" if first.label else ""
            lines.append(f"{pad}if ({_clean(block.test)}) then{then}")
            render(first.body, indent + 1, lines, lane)
            lines.append(pad + "else" + (f" ({_clean(second.label)})" if second.label else ""))
            render(second.body, indent + 1, lines, lane)
            lines.append(pad + "endif")
        else:
            lines.append(f"{pad}switch ({_clean(block.test)})")
            for branch in block.branches:
                lines.append(f"{pad}case ({_clean(branch.label or '')})")
                render(branch.body, indent + 1, lines, lane)
            lines.append(pad + "endswitch")


_IF = re.compile(r"^if\s*\((?P<test>.*?)\)\s*(?:then\s*(?:\((?P<label>.+?)\))?)?\s*;?$")
_ELSEIF = re.compile(r"^else\s*if\s*\((?P<test>.*?)\)\s*(?:then\s*(?:\((?P<label>.+?)\))?)?\s*;?$")
_ELSE = re.compile(r"^else\s*(?:\((?P<label>.*?)\))?\s*;?$")
_SWITCH = re.compile(r"^switch\s*\((?P<test>.*?)\)\s*$")
_CASE = re.compile(r"^case\s*\((?P<label>.*?)\)\s*$")
_LANE = re.compile(r"^\|(?P<name>[^|]+)\|(?P<label>[^|]*)$")
_ACT = re.compile(r"^:(?P<label>.*);\s*$")


@dataclass
class _Frame:
    kind: str  # root | if | switch | fork
    choice: Choice | None
    blocks: list[Block]


class _Parser:
    def __init__(self, lines: list[str], file: str) -> None:
        self.lines = lines
        self.file = file
        self.title: str | None = None
        self.lane: str | None = None
        self.skipped: dict[str, int] = {}
        self.root = _Frame("root", None, [])
        self.stack = [self.root]

    def skip(self, what: str) -> None:
        self.skipped[what] = self.skipped.get(what, 0) + 1

    def add(self, block: Block) -> None:
        self.stack[-1].blocks.append(block)

    def open(self, kind: str, choice: Choice) -> None:
        self.add(choice)
        if len(self.stack) > MAX_DEPTH:
            raise PumlError(f"blocks nested deeper than {MAX_DEPTH}")
        self.stack.append(_Frame(kind, choice, choice.branches[-1].body if choice.branches else []))

    def branch(self, kind: str, label: str | None, number: int) -> None:
        frame = self.stack[-1]
        if frame.kind != kind or frame.choice is None:
            raise PumlError(f"line {number}: {label!r} outside a {kind}")
        frame.choice.branches.append(Branch(label))
        frame.blocks = frame.choice.branches[-1].body

    def close(self, kind: str, number: int) -> None:
        if self.stack[-1].kind != kind:
            raise PumlError(f"line {number}: end of {kind} without its start")
        self.stack.pop()

    def parse(self) -> list[Block]:
        mode = ""
        pending: list[str] = []
        for number, raw in enumerate(self.lines, start=1):
            line = raw.strip()
            if mode:
                ended = {
                    "note": line.startswith("end note") or line == "endnote",
                    "comment": line.endswith("'/"),
                    "skinparam": line == "}",
                }[mode]
                mode = "" if ended else mode
                continue
            if pending:  # a multi-line :activity
                pending.append(line)
                if line.endswith(";"):
                    self.act(" ".join(pending)[1:-1])
                    pending = []
                continue
            if line.startswith("/'"):
                mode = "" if line.endswith("'/") and len(line) > 3 else "comment"
                self.skip("comment")
                continue
            if not line or line.startswith(COMMENT) or re.match(r"^@(start|end)uml\b", line):
                continue
            if line.startswith(":") and not line.endswith(";"):
                pending = [line]
                continue
            self.statement(line, number)
            if line.startswith(("note ", "floating note")) and not re.search(r":|\"$", line):
                mode = "note"
            elif line.startswith("skinparam") and line.endswith("{"):
                mode = "skinparam"
        if pending:
            raise PumlError("unterminated multi-line activity")
        if len(self.stack) != 1:
            raise PumlError(f"unclosed {self.stack[-1].kind} block")
        return self.root.blocks

    def act(self, label: str) -> None:
        self.add(Act(re.sub(r"\s+", " ", label).strip(), self.lane))

    def statement(self, line: str, number: int) -> None:
        low = line.lower()
        if re.match(r"^start\s*;?$", low):
            self.add("start")
        elif re.match(r"^(stop|end|kill|detach)\s*;?$", low):
            if low.startswith(("kill", "detach")):
                self.skip("kill/detach read as stop")
            self.add("stop")
        elif match := _ACT.match(line):
            self.act(match.group("label"))
        elif match := _ELSEIF.match(line):
            frame = self.stack[-1]
            if frame.kind not in ("if", "elseif") or frame.choice is None:
                raise PumlError(f"line {number}: elseif outside an if")
            nested = Choice(match.group("test").strip(), [Branch(match.group("label"))])
            frame.choice.branches.append(Branch(None, [nested]))
            self.skip("elseif read as nested if")
            self.stack.append(_Frame("elseif", nested, nested.branches[0].body))
        elif match := _IF.match(line):
            self.open("if", Choice(match.group("test").strip(), [Branch(match.group("label"))]))
        elif match := _ELSE.match(line):
            if self.stack[-1].kind == "elseif":
                self.branch("elseif", match.group("label"), number)
            else:
                self.branch("if", match.group("label"), number)
        elif re.match(r"^end\s*if\s*;?$", low):
            while self.stack[-1].kind == "elseif":
                self.stack.pop()
            self.close("if", number)
        elif match := _SWITCH.match(line):
            frame = _Frame("switch", Choice(match.group("test").strip(), []), [])
            self.add(frame.choice)  # type: ignore[arg-type]
            self.stack.append(frame)
        elif match := _CASE.match(line):
            self.branch("switch", match.group("label"), number)
        elif re.match(r"^endswitch\b", low):
            self.close("switch", number)
        elif re.match(r"^fork\s*;?$", low):
            self.open("fork", Choice("", [Branch(None)], parallel=True))
        elif re.match(r"^fork\s+again\s*;?$", low):
            self.branch("fork", None, number)
        elif re.match(r"^(end\s*fork|fork\s*end|end\s*merge)\b", low):
            self.close("fork", number)
        elif match := _LANE.match(line):
            self.lane = match.group("name").strip()
        elif line.startswith("title "):
            self.title = line[6:].strip()
        elif re.match(r"^(while|repeat|endwhile|end\s+while|backward|goto|label|split)\b", low):
            raise Unstructured(f"line {number}: loops, gotos and splits are not supported in v1")
        elif re.match(
            r"^(note|floating note|skinparam|!|hide|show|scale|left to right|top to bottom|->)", low
        ):
            self.skip(low.split()[0] if low.split() else "directive")
        elif re.match(r"^(partition|package|rectangle|card|group)\b", low) or line == "}":
            self.skip("partition")
        else:
            raise PumlError(f"line {number}: cannot parse {line!r}")


# ------------------------------------------------------------------ blocks -> CIR
End = tuple[str, str | None, int | None]  # (source node, flow label, flow order)


class _Builder:
    def __init__(self, origin: Origin) -> None:
        self.origin = origin
        self.graph = CIRGraph()
        self.counter = 0
        self.flows = 0
        self.lanes: dict[str, str] = {}

    def node(self, kind: NodeKind, prefix: str, attrs: dict[str, Any]) -> str:
        self.counter += 1
        ident = f"{prefix}_{self.counter}"
        self.graph.add_node(
            Node(
                f"bpmn:{ident}",
                kind,
                self.origin,
                {"bpmn_id": ident, "order": self.counter, **attrs},
            )
        )
        return f"bpmn:{ident}"

    def flow(self, source: str, target: str, label: str | None, order: int | None = None) -> None:
        self.flows += 1
        attrs: dict[str, Any] = {
            "bpmn_id": f"Flow_{self.flows}",
            "order": order if order is not None else self.flows,
        }
        if label:
            attrs["name"] = label
        self.graph.add_edge(Edge(source, target, EdgeKind.FLOWS_TO, self.origin, attrs))

    def connect(self, ends: list[End], target: str) -> None:
        for source, label, order in ends:
            self.flow(source, target, label, order)

    def build(self, blocks: list[Block], ends: list[End]) -> list[End]:
        for block in blocks:
            if block == "start":
                start = self.node(
                    NodeKind.EVENT, "Start", {"variant": "start", "bpmn_type": "startEvent"}
                )
                ends = [(start, None, None)]
            elif block == "stop":
                end = self.node(NodeKind.EVENT, "End", {"variant": "end", "bpmn_type": "endEvent"})
                self.connect(ends, end)
                ends = []
            elif isinstance(block, Act):
                task = self.node(
                    NodeKind.PROCESS,
                    "Activity",
                    {"variant": "task", "bpmn_type": "task", "name": block.name},
                )
                self.connect(ends, task)
                if block.lane is not None:
                    self.graph.add_edge(
                        Edge(self.lane(block.lane), task, EdgeKind.CONTAINS, self.origin)
                    )
                ends = [(task, None, None)]
            elif isinstance(block, Choice):
                variant = "parallel" if block.parallel else "exclusive"
                tag = f"{variant}Gateway"
                attrs = {"variant": variant, "bpmn_type": tag}
                if block.test:
                    attrs["name"] = block.test
                split = self.node(NodeKind.CONTROL, "Gateway", attrs)
                self.connect(ends, split)
                outs: list[End] = []
                reserved = self.flows * 10_000  # branch order survives late (empty-branch) flows
                for k, branch in enumerate(block.branches):
                    outs += self.build(branch.body, [(split, branch.label, reserved + k)])
                if outs:
                    join = self.node(
                        NodeKind.CONTROL, "Gateway", {"variant": variant, "bpmn_type": tag}
                    )
                    self.connect(outs, join)
                    ends = [(join, None, None)]
                else:
                    ends = []
        return ends

    def lane(self, name: str) -> str:
        if name not in self.lanes:
            self.counter += 1
            ident = f"Lane_{self.counter}"
            self.graph.add_node(
                Node(
                    f"bpmn:{ident}",
                    NodeKind.AGENT,
                    self.origin,
                    {"bpmn_id": ident, "variant": "lane", "name": name},
                )
            )
            self.lanes[name] = f"bpmn:{ident}"
        return self.lanes[name]


class PlantUmlActivityConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        try:
            blocks, structure_loss = structure(cir)
        except (Unstructured, SelectionError) as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        loss = LossReport(self.id, "export", self.claimed_level("export"), structure_loss)
        side = sidecar.build(cir)
        lines = [
            "@startuml",
            f"{COMMENT} " + sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash),
        ]
        if cir.metadata.get("model_name"):
            lines.append(f"title {cir.metadata['model_name']}")
        render(blocks, 0, lines, [None])
        lines.append("@enduml")
        drawn = has_process(cir)
        loss.add(
            LossItem(
                "LOSS-NOT-IN-VIEW",
                LossSeverity.INFO,
                "only the process structure is drawn (ids, guards, triggers, data, model)"
                if drawn
                else "the model's transition support is drawn as a derived process",
                recoverable_via="sidecar",
            )
        )
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.activity.puml", MEDIA_TYPE, "\n".join(lines) + "\n"), side],
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        profile_name = opts.profile if opts and opts.profile else "bpmn.skeleton"
        if profile_name not in PROFILES:
            return OperationResult.unsupported(
                "import", self.id, f"profile {profile_name} is not one of {', '.join(PROFILES)}"
            )
        raw = src.text().splitlines()
        if len(raw) > MAX_LINES:
            return OperationResult.failed(
                "import", self.id, f"more than {MAX_LINES} lines (GC-PRF-001)"
            )
        starts = [i for i, ln in enumerate(raw) if re.match(r"^\s*@startuml\b", ln)]
        if not starts:
            return OperationResult.failed("import", self.id, "not a PlantUML @startuml document")
        head = sidecar.parse_header(raw, COMMENT)
        parser = _Parser(raw[starts[0] :], src.name)
        try:
            blocks = parser.parse()
        except PumlError as exc:
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-PUML-101", str(exc), span=Span(file=src.name))],
            )
        except Unstructured as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        if not any(b == "start" for b in blocks):
            return OperationResult.failed("import", self.id, "the diagram has no start")
        builder = _Builder(Origin(self.id, src.hash))
        builder.build(blocks, [])
        graph = builder.graph
        graph.metadata["model_name"] = parser.title
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        for what, count in sorted(parser.skipped.items()):
            loss.add(LossItem("LOSS-PUML-STYLE", LossSeverity.INFO, f"{count} {what} line(s)"))
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()], loss=loss)
        try:
            diagnostics, mapping_loss = build_profile_model(
                graph, load_profile(profile_name), self.id, src.hash
            )
        except SemanticsError as exc:
            return OperationResult.unsupported("import", self.id, f"{profile_name}: {exc}")
        result.diagnostics.extend(diagnostics)
        loss.extend(mapping_loss)
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir = graph
        result.data["mapping_profile"] = graph.metadata.get("mapping_profile")
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            blocks, _ = structure(graph)
        except (Unstructured, SelectionError) as exc:
            return {"error": str(exc)}
        return {"model_name": graph.metadata.get("model_name"), "blocks": comparable(blocks)}
