"""``maude.spec``: the transition support of a GNN model as a Maude rewrite theory.

The state is a multiset of factor facts (``r-a(1) r-b(0)``, an associative and
commutative juxtaposition with identity ``empty``); one rewrite rule per
support edge of the LTS, labelled by its joint action, moves all factors at
once; ``start`` rewrites to each initial state (``gnn-init``). Declared
properties are equationally defined predicates (``owise`` for the rest)::

    --- gnn-connector {...}
    mod GNN-MODEL is
      protecting NAT .
      protecting BOOL .
      sorts Fact State .
      subsort Fact < State .
      op empty : -> State [ctor] .
      op __ : State State -> State [ctor assoc comm id: empty] .
      op s : Nat -> Fact [ctor] .
      op start : -> State [ctor] .
      rl [gnn-init] : start => s(0) .
      rl [u-1] : s(0) => s(1) .
      op Safe-1 : State -> Bool .
      eq Safe-1(s(2)) = true .
      eq Safe-1(S:State) = false [owise] .
    endm

``validate_target`` runs the pinned Maude 3.5.1 in a lease (no file,
directory or process capabilities: ``-allow-*`` and ``-trust`` are never
passed): one ``search [1] ... =>* S such that P(S)`` per property, then
``show path`` for each solution; paths come back as CIR ``trace`` annotations
when the model is passed. Only artifacts with exactly the exported shape (one
module, no top-level commands such as ``load``) are run.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from gnn_connector.cir.factor import unravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import (
    Finding,
    Mangler,
    Prepared,
    artifact_problem,
    attach_findings,
    comment_safe,
    excerpt,
    header_line,
    prepare,
    read_header,
    tool_source,
    tool_unavailable,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

MEDIA_TYPE = "text/x-maude"
TOOL = "maude"
MODEL, CHECKS = "model.maude", "checks.maude"
MODULE = "GNN-MODEL"
FLAGS = ("-no-banner", "-no-advise", "-batch", "-no-ansi-color", "-no-wrap")
# Maude keywords and the names of the module's own operators.
RESERVED = frozenset(
    {
        "mod", "endm", "fmod", "endfm", "is", "sort", "sorts", "subsort", "subsorts", "op",
        "ops", "var", "vars", "eq", "ceq", "rl", "crl", "mb", "cmb", "protecting",
        "extending", "including", "using", "if", "then", "else", "fi", "true", "false",
        "empty", "start", "State", "Fact", "Nat", "Bool", "search", "load", "in", "owise",
        "ctor", "assoc", "comm", "id", "not", "and", "or", "xor", "implies", "s",
        "sd", "quo", "rem", "gcd", "lcm", "min", "max", "gnn-init",
    }
)  # fmt: skip
_COMMAND = re.compile(r"^\s*(s?load|in|cd|ls|pwd|push|pop|search|rew|rewrite|red|reduce|set)\b")
_SOLUTION = re.compile(r"^Solution 1 \(state (\d+)\)")
_STATE = re.compile(r"^state (\d+), [A-Za-z]+: (.*)$")  # State, or Fact for one factor
_RULE = re.compile(r"^===\[ rl \[(?P<label>[^\]]+)\]")
_FACT = re.compile(r"([A-Za-z][A-Za-z0-9-]*)\((\d+)\)")


def comment(text: str) -> str:
    """A ``---`` comment line: never ``---(``, which opens a multi-line comment."""
    return "--- " + comment_safe(text, 400).lstrip(" (")


def maude_name(text: str) -> str:
    """Maude reads ``_`` in an operator name as a mixfix placeholder: use ``-``."""
    return text.replace("_", "-")


class MaudeSpecConnector(Connector):
    """Export: a Maude system module; validate_target: Maude search in a lease."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing Maude needs no tool; only validate_target runs it.
        return evaluate(self.manifest, request, missing_tools=[])

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED, case_insensitive=False)
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared
        text, rules = render(prepared, self.id, self.manifest.version)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        if prepared.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-MAUDE-OBSERVATIONS",
                    LossSeverity.WARN,
                    "A and C are dropped: the state holds hidden-state facts only (declared "
                    "properties may still use the observation propositions)",
                )
            )
        loss.add(
            LossItem(
                "LOSS-MAUDE-START",
                LossSeverity.INFO,
                "a start state rewrites to each initial state (gnn-init), so searches and paths "
                "begin one step earlier",
            )
        )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact(MODEL, MEDIA_TYPE, text)],
            data={
                "identifiers": names.table(),
                "rules": rules,
                "properties": [p.to_dict() for p in prepared.properties()],
            },
        ).settle()

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        """``search`` per property, then ``show path`` per solution."""
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        text = artifact.data.decode("utf-8", "replace")
        shape = shape_problem(text)
        if shape is not None:
            return OperationResult.refused("validate_target", self.id, [shape])
        props = list(header.get("properties") or [])
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        searches = [_search(p["id"]) for p in props]
        first = _maude(text, searches)
        if first.outcome is Outcome.UNAVAILABLE:
            return tool_unavailable(self.id, first.reason)
        if first.location is not None:
            result.tools.append(tools.tool_record(TOOL, first.location))
        blocks = _blocks(first.stdout)
        warned = re.search(rf'^Warning: "{re.escape(MODEL)}"', first.stderr, re.MULTILINE)
        if (
            first.outcome is not Outcome.OK
            or first.exit_code != 0
            or warned
            or len(blocks) != len(props)
        ):
            result.outcome = Outcome.FAILED
            result.reasons.append(f"Maude did not search ({len(blocks)} of {len(props)} results)")
            result.diagnostics.append(
                error("GC-MAUDE-001", "Maude: " + excerpt(first.stdout + "\n" + first.stderr))
            )
            return result
        solutions = {p["id"]: _solution(block) for p, block in zip(props, blocks, strict=True)}
        found = [p for p in props if solutions[p["id"]] is not None]
        paths: dict[str, str] = {}
        if found:
            commands = []
            for p in found:
                commands += [_search(p["id"]), f"show path {solutions[p['id']]} ."]
            second = _maude(text, commands)
            for p, block in zip(found, _blocks(second.stdout), strict=False):
                paths[p["id"]] = block
        findings = []
        for p in props:
            kind = "reachability" if p["kind"] == "goal" else "invariant"
            hit = solutions[p["id"]] is not None
            verdict = (
                ("reachable" if hit else "unreachable")
                if kind == "reachability"
                else ("violated" if hit else "holds")
            )
            steps = path_steps(paths.get(p["id"], ""), header) if hit else []
            findings.append(Finding(p["id"], kind, verdict, steps))
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source=tool_source(result, "maude", self.id, artifact),
            prefix="maude",
        )
        return result.settle()

    def check(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export, then validate the module against ``cir`` (paths as annotations)."""
        exported = self.export(cir, opts)
        if not exported.outcome.succeeded:
            return exported
        checked = self.validate_target(exported.artifacts[0], cir=cir)
        checked.loss = exported.loss
        checked.artifacts = exported.artifacts + checked.artifacts
        return checked


# ----------------------------------------------------------------- the tool
def shape_problem(text: str) -> str | None:
    """Why ``text`` is not one module without top-level commands (None when it is)."""
    body = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("---")]
    if not body or not body[0].strip().startswith(f"mod {MODULE} is") or body[-1].strip() != "endm":
        return f"the artifact is not one {MODULE} module (refused: only exported modules run)"
    if sum(1 for ln in body if ln.strip() == "endm") != 1:
        return "the artifact holds more than one module"
    if any(_COMMAND.match(ln) for ln in body):
        return "the artifact holds top-level Maude commands (refused)"
    return None


def _search(prop: str) -> str:
    return f"search [1] in {MODULE} : start =>* S:State such that {maude_name(prop)}(S:State) ."


def _maude(model: str, commands: Sequence[str]) -> tools.ToolRun:
    script = f"load {MODEL}\n" + "".join(f"{c}\n" for c in commands) + "quit .\n"
    return tools.run(
        TOOL,
        [*FLAGS, CHECKS],
        inputs={MODEL: model.encode("utf-8"), CHECKS: script.encode("utf-8")},
    )


def _blocks(stdout: str) -> list[str]:
    """Maude's output per command, split at its ``=====`` separators."""
    parts = re.split(r"^=+$", stdout, flags=re.MULTILINE)
    return [p for p in parts[1:] if p.strip()]


def _solution(block: str) -> int | None:
    for line in block.splitlines():
        if match := _SOLUTION.match(line.strip()):
            return int(match.group(1))
    return None


def path_steps(
    block: str, header: Mapping[str, Any]
) -> list[tuple[tuple[int, ...], tuple[int, ...] | None]]:
    """``show path`` output as joint states (``start`` dropped) and the actions taken."""
    facts = {maude_name(f["id"]): i for i, f in enumerate(header["factors"])}
    actions = {k: tuple(v) for k, v in (header.get("rules") or {}).items()}
    states: list[tuple[int, ...]] = []
    labels: list[str | None] = []
    pending: str | None = None
    for raw in block.splitlines():
        line = raw.strip()
        if match := _RULE.match(line):
            pending = match.group("label")
            continue
        if match := _STATE.match(line):
            values = {name: int(v) for name, v in _FACT.findall(match.group(2)) if name in facts}
            if len(values) != len(facts):
                pending = None
                continue  # the start state
            states.append(tuple(values[n] for n in facts))
            labels.append(pending)
            pending = None
    steps: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []
    for i, state in enumerate(states):
        label = labels[i + 1] if i + 1 < len(states) else None
        action = actions.get(label) if label is not None else None
        steps.append((state, action if header["controls"] and action is not None else None))
    return steps


# ------------------------------------------------------------------ rendering
def _term(prepared: Prepared, state: Sequence[int], ops: Sequence[str]) -> str:
    return " ".join(f"{op}({v})" for op, v in zip(ops, state, strict=True))


def render(prepared: Prepared, connector: str, version: str) -> tuple[str, dict[str, list[int]]]:
    """The module text and its rule labels (label -> joint action digits)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    ops = [maude_name(f) for f in prepared.factor_ids]
    labels: dict[str, list[int]] = {}
    label_of: dict[int, str] = {}
    for a in range(len(lts.action_labels)):
        digits = unravel(a, lts.action_radices) if lts.action_radices else ()
        suffix = "-".join(
            f"{maude_name(cid)}-{d}" for cid, d in zip(prepared.control_ids, digits, strict=True)
        )
        label = maude_name(names.name("rule", suffix or "noop"))
        labels[label] = list(digits)
        label_of[a] = label
    header = prepared.header(connector, rules=labels, reachable_states=len(lts.reachable()))
    out = [
        f"--- {header_line(header)}",
        f"--- Generated by GNN-Connector {connector} {version} from {prepared.model_name!r}",
        f"--- model {prepared.graph.graph_id}; regenerate it, do not edit it. The qualitative",
        "--- support of the model: transition, prior and observation probabilities are dropped.",
        f"mod {MODULE} is",
        "  protecting NAT .",
        "  protecting BOOL .",
        "  sorts Fact State .",
        "  subsort Fact < State .",
        "  op empty : -> State [ctor] .",
        "  op __ : State State -> State [ctor assoc comm id: empty] .",
    ]
    for position, (op, factor) in enumerate(zip(ops, model.factors, strict=True)):
        values = ", ".join(f"{v} = {prepared.value_label(position, v)}" for v in range(factor.size))
        note = values if factor.labels else f"0..{factor.size - 1}"
        out.append(f"  op {op} : Nat -> Fact [ctor] . --- {comment_safe(factor.name)}: {note}")
    out.append("  op start : -> State [ctor] .")
    out.append("  --- support of D: start rewrites to each initial state")
    for s in lts.initial:
        out.append(f"  rl [gnn-init] : start => {_term(prepared, lts.states[s], ops)} .")
    out.append("  --- support of B: one rule per transition, labelled by its joint action")
    for s, a, t in lts.transitions:
        source = _term(prepared, lts.states[s], ops)
        target = _term(prepared, lts.states[t], ops)
        out.append(f"  rl [{label_of[a]}] : {source} => {target} .")
    for pred in prepared.properties():
        op = maude_name(pred.ident)
        out.append(f"  --- {pred.kind}: {pred.text}")
        out.append(f"  op {op} : State -> Bool .")
        for s in pred.states(lts):
            out.append(f"  eq {op}({_term(prepared, lts.states[s], ops)}) = true .")
        out.append(f"  eq {op}(S:State) = false [owise] .")
    out.append("endm")
    return "\n".join(out) + "\n", labels
