"""``langgraph.export``: plans and policies as LangGraph workflow skeletons (W7, export).

A model's plan or observation-conditioned policy
(:mod:`gnn_connector.connectors.policyview`) becomes a state-graph
description and a Python module that builds the same graph with LangGraph's
``StateGraph`` API:

* a plan is a chain ``START -> step_0_<action> -> ... -> END``;
* a policy is a loop: ``START -> observe``, a conditional edge from
  ``observe`` (the router ``route`` returns the node of the first rule whose
  conditions hold, else ``END``), and an edge from every action node back to
  ``observe``.

``graph.json`` lists the nodes and edges with the field names of
``langchain_core``'s ``Graph.to_json`` (``id``; ``source``, ``target``,
``data``, ``conditional``) plus the state fields and the router's rules; it
is written here, not produced by LangGraph.

The module (``graph_skeleton.py``) has no side effects: importing it defines
a ``TypedDict`` state, one function per node and the router, and ``build()``,
which imports LangGraph only when called and returns the uncompiled builder.
Node functions return state updates and never act; the agent builder fills
them in. The module is generated from data with every label written as a
Python string literal (``repr``), and ``validate_target`` parses it with
:mod:`ast` (never executes it) and checks that it only imports ``typing``,
``__future__`` and, inside ``build``, ``langgraph.graph``.
"""

from __future__ import annotations

import ast
import json
import keyword
import re
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.policyview import (
    NoPolicy,
    Policy,
    PolicyError,
    common_loss,
    policy_of,
)
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

START = "__start__"  # langgraph.constants.START
END = "__end__"  # langgraph.constants.END
OBSERVE = "observe"
ALLOWED_IMPORTS = {"__future__", "typing", "langgraph.graph"}
MAX_SKELETON_BYTES = 4 * 1024 * 1024


def python_name(text: str, prefix: str) -> str:
    name = re.sub(r"\W+", "_", text, flags=re.ASCII).strip("_")
    if not name or name[0].isdigit() or keyword.iskeyword(name):
        name = f"{prefix}_{name}" if name else prefix
    return name


class _Names:
    def __init__(self) -> None:
        self.used = {OBSERVE, "route", "build", "AgentState", "StateGraph", "START", "END"}

    def take(self, text: str, prefix: str) -> str:
        name = python_name(text, prefix)
        while name in self.used:
            name += "_"
        self.used.add(name)
        return name


def describe(cir: CIRGraph, policy: Policy) -> dict[str, Any]:
    """The graph as data: nodes, edges, state fields, router rules."""
    names = _Names()
    nodes: list[dict[str, Any]] = [{"id": START}]
    edges: list[dict[str, Any]] = []
    state = {"last_action": "str"}
    routes: list[dict[str, Any]] = []
    if policy.kind == "plan":
        previous = START
        for step, action in enumerate(policy.steps):
            node = names.take(f"step_{step}_{action}", "step")
            nodes.append({"id": node, "action": action, "step": step})
            edges.append({"source": previous, "target": node})
            previous = node
        edges.append({"source": previous, "target": END})
    else:
        nodes.append({"id": OBSERVE})
        edges.append({"source": START, "target": OBSERVE})
        for factor in policy.factors:
            state[factor] = "str"
        action_nodes: dict[str, str] = {}
        for rule in policy.rules:
            if rule.action not in action_nodes:
                node = names.take(f"act_{rule.action}", "act")
                action_nodes[rule.action] = node
                nodes.append({"id": node, "action": rule.action})
            routes.append(
                {
                    "when": [{"factor": f, "value": v} for f, v in rule.conditions],
                    "target": action_nodes[rule.action],
                }
            )
        for target in action_nodes.values():
            edges.append({"source": OBSERVE, "target": target, "data": target, "conditional": True})
        edges.append({"source": OBSERVE, "target": END, "data": END, "conditional": True})
        for target in action_nodes.values():
            edges.append({"source": target, "target": OBSERVE})
    nodes.append({"id": END})
    return {
        "graph": "gnn-connector/langgraph-skeleton/v1",
        "model_name": cir.metadata.get("model_name"),
        "kind": policy.kind,
        "action_factor": policy.action_factor,
        "state": state,
        "nodes": nodes,
        "edges": edges,
        **({"router": {"source": OBSERVE, "routes": routes, "default": END}} if routes else {}),
    }


def skeleton(graph: dict[str, Any]) -> str:
    """The Python module that builds ``graph`` with LangGraph (see the module docstring)."""
    title = str(graph.get("model_name") or "model")
    lines = [
        f'"""LangGraph skeleton of a GNN model\'s {graph["kind"]}, generated by gnn-connector.',
        "",
        "Importing this module has no side effects. Node functions return state updates",
        "and act on nothing; fill them in. build() imports LangGraph and returns the",
        "uncompiled StateGraph builder.",
        '"""',
        "",
        f"# Model: {title!r}",
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any, TypedDict",
        "",
        "",
        "class AgentState(TypedDict, total=False):",
    ]
    for field, kind in graph["state"].items():
        lines.append(f"    {python_name(field, 'field')}: {kind}")
    for node in graph["nodes"]:
        if node["id"] in (START, END):
            continue
        lines += ["", ""]
        lines.append(f"def {node['id']}(state: AgentState) -> dict[str, Any]:")
        if node["id"] == OBSERVE:
            lines.append(
                '    """Read the observation factors into the state (to be implemented)."""'
            )
            lines.append("    return {}")
        else:
            lines.append('    """Take this node\'s action (to be implemented)."""')
            lines.append(f"    return {{'last_action': {node['action']!r}}}")
    router = graph.get("router")
    if router:
        lines += ["", "", "def route(state: AgentState) -> str:"]
        lines.append('    """The first rule whose conditions hold names the next node."""')
        for item in router["routes"]:
            tests = " and ".join(
                f"state.get({python_name(c['factor'], 'field')!r}) == {c['value']!r}"
                for c in item["when"]
            )
            lines.append(f"    if {tests}:")
            lines.append(f"        return {item['target']!r}")
        lines.append(f"    return {END!r}")
    lines += ["", "", "def build() -> Any:"]
    lines.append('    """The StateGraph builder (uncompiled); imports LangGraph on call."""')
    lines.append("    from langgraph.graph import END, START, StateGraph")
    lines.append("")
    lines.append("    builder = StateGraph(AgentState)")
    for node in graph["nodes"]:
        if node["id"] not in (START, END):
            lines.append(f"    builder.add_node({node['id']!r}, {node['id']})")
    for edge in graph["edges"]:
        if edge.get("conditional"):
            continue
        source = "START" if edge["source"] == START else repr(edge["source"])
        target = "END" if edge["target"] == END else repr(edge["target"])
        lines.append(f"    builder.add_edge({source}, {target})")
    if router:
        targets = sorted({item["target"] for item in router["routes"]})
        mapping = ", ".join(f"{t!r}: {t!r}" for t in targets)
        lines.append(
            f"    builder.add_conditional_edges({OBSERVE!r}, route, {{{mapping}, {END!r}: END}})"
        )
    lines.append("    return builder")
    return "\n".join(lines) + "\n"


def check_skeleton(text: str) -> list[Diagnostic]:
    """Parse (never run) the module and check its imports and top-level statements."""
    if len(text.encode("utf-8")) > MAX_SKELETON_BYTES:
        return [error("GC-LANGGRAPH-001", "skeleton larger than 4 MiB (GC-PRF-001)")]
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return [error("GC-LANGGRAPH-001", f"the skeleton does not parse: {exc}")]
    out: list[Diagnostic] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        for module in modules:
            if module not in ALLOWED_IMPORTS:
                out.append(error("GC-LANGGRAPH-002", f"the skeleton imports {module!r}"))
    for statement in tree.body:
        allowed = (ast.ImportFrom, ast.ClassDef, ast.FunctionDef)
        docstring = isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
        if not isinstance(statement, allowed) and not docstring:
            out.append(
                error("GC-LANGGRAPH-003", f"top-level statement at line {statement.lineno} runs")
            )
        if isinstance(statement, ast.ImportFrom) and statement.module == "langgraph.graph":
            out.append(error("GC-LANGGRAPH-003", "LangGraph is imported at module level"))
    return out


def check_graph(graph: Any) -> list[Diagnostic]:
    """Edges join declared nodes; START leads somewhere and END is reachable."""
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        return [error("GC-LANGGRAPH-004", "not a graph description")]
    ids = [n.get("id") for n in graph["nodes"] if isinstance(n, dict)]
    out = []
    if len(set(ids)) != len(ids) or START not in ids or END not in ids:
        out.append(error("GC-LANGGRAPH-004", "node ids are not unique or START/END are missing"))
    successors: dict[str, list[str]] = {}
    for edge in graph.get("edges") or []:
        if (
            not isinstance(edge, dict)
            or edge.get("source") not in ids
            or edge.get("target") not in ids
        ):
            out.append(error("GC-LANGGRAPH-004", f"edge {edge!r} joins undeclared nodes"))
            continue
        successors.setdefault(str(edge["source"]), []).append(str(edge["target"]))
    seen, stack = {START}, [START]
    while stack:
        for nxt in successors.get(stack.pop(), []):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    if END not in seen:
        out.append(error("GC-LANGGRAPH-004", "END is not reachable from START"))
    return out


class LanggraphExportConnector(Connector):
    """Implements the directions declared in ``langgraph.export.yaml``."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            policy = policy_of(cir, params)
        except NoPolicy as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        except PolicyError as exc:
            return OperationResult.failed("export", self.id, str(exc))
        graph = describe(cir, policy)
        text = skeleton(graph)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend([*policy.loss, *common_loss(cir, policy, "LOSS-LANGGRAPH")])
        loss.add(
            LossItem(
                "LOSS-LANGGRAPH-BEHAVIOUR",
                LossSeverity.INFO,
                "node functions are stubs: only the control flow is generated",
            )
        )
        if policy.kind == "policy":
            loss.add(
                LossItem(
                    "LOSS-LANGGRAPH-UNCOVERED",
                    LossSeverity.INFO,
                    "observations no rule covers end the graph (the router returns END)",
                )
            )
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            diagnostics=[*check_graph(graph), *check_skeleton(text)],
            loss=loss,
            artifacts=[
                Artifact("graph.json", "application/json", pretty_json(graph)),
                Artifact("graph_skeleton.py", "text/x-python", text),
            ],
            data={
                "kind": policy.kind,
                "source": policy.source,
                "nodes": len(graph["nodes"]),
                "executed": False,
            },
        )
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """``graph_skeleton.py``: parsed with ast, never run; ``graph.json``: structure."""
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        if artifact.name.endswith(".json"):
            try:
                problems = check_graph(json.loads(text))
            except (ValueError, RecursionError) as exc:
                problems = [error("GC-LANGGRAPH-004", f"not JSON: {str(exc)[:120]}")]
        else:
            problems = check_skeleton(text)
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=problems,
            inputs=[artifact.ref()],
            data={"executed": False},
        )
        return result.settle()
