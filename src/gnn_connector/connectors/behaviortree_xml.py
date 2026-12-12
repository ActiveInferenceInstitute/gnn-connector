"""``behaviortree.xml``: plans and policies as BehaviorTree.CPP 4 XML trees (W7, export).

A model's plan or observation-conditioned policy
(:mod:`gnn_connector.connectors.policyview`) becomes one ``<BehaviorTree>``
of a ``<root BTCPP_format="4">`` document:

* a plan is a ``<Sequence>`` of ``<Action ID="..."/>`` nodes, one per step;
* a policy is a ``<Fallback>`` whose children are one ``<Sequence>`` per rule:
  a ``<Condition ID="FactorEquals" factor="..." value="..."/>`` per condition,
  then the rule's action. The first rule whose conditions hold acts; when none
  holds the fallback fails, as BehaviorTree.CPP's fallback does.

Every action and the condition node are declared in ``<TreeNodesModel>`` (the
condition with its two input ports) so loaders and Groot2 know them; their
implementations are the robot stack's. Node IDs are the action labels with
the characters BehaviorTree.CPP forbids in model names replaced by ``_``, and
prefixed when they would collide with a built-in node.

``validate_target`` re-reads the document with ``defusedxml`` and checks the
structural rules BehaviorTree.CPP's loader enforces (root element and format,
tree IDs, one child per ``<BehaviorTree>``, at least one child per control
node, none for leaves, IDs on explicit nodes, every leaf ID declared, model
names). Loading in BehaviorTree.CPP itself needs a C++ build and is not run.
"""

from __future__ import annotations

import re
from typing import Any
from xml.etree.ElementTree import Element, ParseError, SubElement, indent, tostring

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.policyview import (
    NoPolicy,
    Policy,
    PolicyError,
    common_loss,
    policy_of,
)
from gnn_connector.connectors.xmlsafe import XmlError, parse
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

FORMAT = "4"
CONDITION = "FactorEquals"
# Characters BehaviorTree.CPP 4.11 refuses in model names (basic_types.cpp, findForbiddenChar).
FORBIDDEN = re.compile(r"[ \t\n\r<>&\"'/\\:*?|.\x00-\x1f\x7f]")
# Nodes the default BehaviorTreeFactory registers (bt_factory.cpp, 4.11.1).
BUILTIN = frozenset(
    {
        "Fallback", "AsyncFallback", "Sequence", "AsyncSequence", "SequenceWithMemory",
        "SequenceStar", "Parallel", "ParallelAll", "ReactiveSequence", "ReactiveFallback",
        "IfThenElse", "WhileDoElse", "TryCatch", "Finally", "Inverter", "RetryUntilSuccessful",
        "KeepRunningUntilFailure", "Repeat", "Timeout", "Delay", "RunOnce", "ForceSuccess",
        "ForceFailure", "AlwaysSuccess", "AlwaysFailure", "Script", "ScriptCondition",
        "SetBlackboard", "Sleep", "UnsetBlackboard", "SubTree", "Precondition", "Switch2",
        "Switch3", "Switch4", "Switch5", "Switch6", "LoopInt", "LoopBool", "LoopDouble",
        "LoopString",
    }
)  # fmt: skip
# Their node types (controls need children, decorators exactly one, the rest are leaves).
CONTROLS = frozenset(
    {
        "Fallback", "AsyncFallback", "Sequence", "AsyncSequence", "SequenceWithMemory",
        "SequenceStar", "Parallel", "ParallelAll", "ReactiveSequence", "ReactiveFallback",
        "IfThenElse", "WhileDoElse", "TryCatch", "Finally", "Switch2", "Switch3", "Switch4",
        "Switch5", "Switch6",
    }
)  # fmt: skip
DECORATORS = frozenset(
    {
        "Inverter", "RetryUntilSuccessful", "KeepRunningUntilFailure", "Repeat", "Timeout",
        "Delay", "RunOnce", "ForceSuccess", "ForceFailure", "Precondition", "LoopInt",
        "LoopBool", "LoopDouble", "LoopString",
    }
)  # fmt: skip
EXPLICIT = frozenset({"Action", "Condition", "Control", "Decorator", "SubTree"})
MAX_DEPTH = 256  # BehaviorTree.CPP's loader limit


def node_id(label: str) -> str:
    """A model name BehaviorTree.CPP accepts for an action label."""
    name = FORBIDDEN.sub("_", label) or "action"
    if name in BUILTIN or name in ("Root", "root", CONDITION):
        name = f"Act_{name}"
    return name


def tree_id(text: str) -> str:
    name = FORBIDDEN.sub("_", text.strip()) or "Policy"
    return name if name not in BUILTIN and name not in ("Root", "root") else f"Tree_{name}"


def build(cir: CIRGraph, policy: Policy) -> tuple[bytes, dict[str, str]]:
    """The XML document and the action label -> node ID map."""
    ids: dict[str, str] = {}
    used: set[str] = set()
    for label in policy.actions:
        candidate = node_id(label)
        while candidate in used:
            candidate += "_"
        ids[label] = candidate
        used.add(candidate)
    main = tree_id(str(cir.metadata.get("model_name") or "Policy"))
    root = Element("root", {"BTCPP_format": FORMAT, "main_tree_to_execute": main})
    tree = SubElement(root, "BehaviorTree", {"ID": main})
    if policy.kind == "plan":
        sequence = SubElement(tree, "Sequence", {"name": "plan"})
        for step, label in enumerate(policy.steps):
            SubElement(sequence, "Action", {"ID": ids[label], "name": f"step_{step}"})
    else:
        fallback = SubElement(tree, "Fallback", {"name": "policy"})
        for number, rule in enumerate(policy.rules):
            sequence = SubElement(fallback, "Sequence", {"name": f"rule_{number}"})
            for factor, value in rule.conditions:
                SubElement(
                    sequence, "Condition", {"ID": CONDITION, "factor": factor, "value": value}
                )
            SubElement(sequence, "Action", {"ID": ids[rule.action]})
    model = SubElement(root, "TreeNodesModel")
    for label in sorted(
        set(policy.steps) | {r.action for r in policy.rules}, key=lambda label: ids[label]
    ):
        SubElement(model, "Action", {"ID": ids[label]})
    if policy.kind == "policy":
        condition = SubElement(model, "Condition", {"ID": CONDITION})
        SubElement(condition, "input_port", {"name": "factor"})
        SubElement(condition, "input_port", {"name": "value"})
    indent(root, space="  ")
    body = tostring(root, encoding="unicode", short_empty_elements=True)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n").encode("utf-8"), ids


def check(data: bytes) -> list[Diagnostic]:
    """The loader's structural rules (see the module docstring)."""
    try:
        root = parse(data)
    except (XmlError, ParseError, ValueError) as exc:
        return [error("GC-BT-001", f"not well-formed or unsafe XML: {exc}")]
    out: list[Diagnostic] = []
    if root.tag != "root":
        return [error("GC-BT-002", "the document element is not <root>")]
    if root.get("BTCPP_format") != FORMAT:
        out.append(error("GC-BT-002", 'the root does not declare BTCPP_format="4"'))
    models = [c for c in root if c.tag == "TreeNodesModel"]
    if len(models) > 1:
        out.append(error("GC-BT-003", "more than one <TreeNodesModel>"))
    declared = {c.get("ID") for m in models for c in m if c.get("ID")}
    trees = [c for c in root if c.tag == "BehaviorTree"]
    ids = [t.get("ID") for t in trees]
    if not trees:
        out.append(error("GC-BT-003", "no <BehaviorTree>"))
    if len(trees) > 1 and (None in ids or len(set(ids)) != len(ids)):
        out.append(error("GC-BT-003", "several trees need distinct ID attributes"))
    main = root.get("main_tree_to_execute")
    if main is not None and main not in ids:
        out.append(error("GC-BT-003", f"main_tree_to_execute {main!r} names no tree"))
    for tree in trees:
        if len(tree) != 1:
            out.append(error("GC-BT-004", f"tree {tree.get('ID')!r} must have exactly 1 child"))
        for child in tree:
            out.extend(_check_node(child, declared, 1))
    return out


def _check_node(node: Element, declared: set[str | None], depth: int) -> list[Diagnostic]:
    if depth > MAX_DEPTH:
        return [error("GC-BT-004", f"nesting deeper than {MAX_DEPTH}")]
    out: list[Diagnostic] = []
    name = node.tag
    identifier = node.get("ID") if name in EXPLICIT else name
    if name in EXPLICIT and not identifier:
        return [error("GC-BT-004", f"<{name}> must have the attribute ID")]
    if not identifier or FORBIDDEN.search(identifier) or identifier in ("Root", "root"):
        out.append(error("GC-BT-004", f"{identifier!r} is not a valid model name"))
    kind = node.get("ID") if name in ("Control", "Decorator") else name
    if name == "Control" or kind in CONTROLS:
        if len(node) == 0:
            out.append(error("GC-BT-004", f"{identifier!r} must have 1 or more children"))
    elif name == "Decorator" or kind in DECORATORS:
        if len(node) != 1:
            out.append(error("GC-BT-004", f"{identifier!r} must have exactly 1 child"))
    elif len(node):
        out.append(error("GC-BT-004", f"leaf {identifier!r} must not have children"))
    elif name in ("Action", "Condition") and identifier not in declared:
        out.append(error("GC-BT-005", f"{identifier!r} is not declared in <TreeNodesModel>"))
    elif name not in EXPLICIT and identifier not in BUILTIN and identifier not in declared:
        out.append(error("GC-BT-005", f"node {identifier!r} is neither built in nor declared"))
    for child in node:
        out.extend(_check_node(child, declared, depth + 1))
    return out


class BehaviortreeXmlConnector(Connector):
    """Implements the directions declared in ``behaviortree.xml.yaml``."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params: dict[str, Any] = dict(opts.params) if opts else {}
        try:
            policy = policy_of(cir, params)
        except NoPolicy as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        except PolicyError as exc:
            return OperationResult.failed("export", self.id, str(exc))
        data, ids = build(cir, policy)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend([*policy.loss, *common_loss(cir, policy, "LOSS-BT")])
        renamed = {label: i for label, i in ids.items() if label != i}
        if renamed:
            loss.add(
                LossItem(
                    "LOSS-BT-RENAMED",
                    LossSeverity.INFO,
                    "action labels renamed to valid node IDs: "
                    + ", ".join(f"{k} -> {v}" for k, v in sorted(renamed.items())),
                )
            )
        if policy.kind == "policy":
            loss.add(
                LossItem(
                    "LOSS-BT-UNCOVERED",
                    LossSeverity.INFO,
                    "observations no rule covers make the fallback fail (no default action)",
                )
            )
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            diagnostics=check(data),
            loss=loss,
            artifacts=[Artifact("policy.bt.xml", "application/xml", data)],
            data={
                "kind": policy.kind,
                "source": policy.source,
                "format": f"BTCPP_format {FORMAT}",
                "node_ids": ids,
                **({"steps": len(policy.steps)} if policy.kind == "plan" else {}),
                **({"rules": len(policy.rules)} if policy.kind == "policy" else {}),
            },
        )
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structural rules of the BehaviorTree.CPP 4 loader, in process."""
        problems = check(artifact.data)
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=problems,
            inputs=[artifact.ref()],
            data={"checked": "structure (BehaviorTree.CPP 4 loader rules); not loaded"},
        )
        return result.settle()
