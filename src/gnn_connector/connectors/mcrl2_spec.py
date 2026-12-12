"""``mcrl2.spec``: the transition support of a GNN model as an mCRL2 process specification.

Agents are processes over their factors' values; a step of agent ``u`` is the
action ``u(a)`` with the chosen action value. The LTS moves every factor at
once, so the agents run in parallel and ``allow`` keeps only the multi-action
of all of them: the synchronous product::

    % gnn-connector {...}
    act u_a, u_b: Nat;
    proc agent_u_a(r_a: Nat) =
        (r_a == 0) -> u_a(1) . agent_u_a(1)
      + ...;
    proc agent_u_b(r_b: Nat) = ...;
    init allow({u_a | u_b}, agent_u_a(0) || agent_u_b(0));

Uncontrolled factors join the first agent (or a process whose action is
``noop`` when the model has no control). Several initial states are reached
through ``gnn_init`` steps, the convention of ``lts.aut``; with its
``labels: mcrl2`` the two LTSs have the same labels, and ``validate_target``
checks strong bisimilarity between them when the model is passed.

``validate_target`` runs the pinned mCRL2 202507.0 tools in leases:
``mcrl22lps``, ``lps2lts --deadlock`` (state space, deadlocks with a trace of
actions), ``lps2pbes`` and ``pbes2bool`` for the deadlock-freedom formula
``[true*]<true>true`` (``deadlock.mcf``), and ``ltscompare`` against the
``lts.aut`` export.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.factor import joint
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

MEDIA_TYPE = "text/x-mcrl2"
MCF_MEDIA_TYPE = "text/x-mcf"
TOOL = "mcrl2"
MODEL, LPS, AUT, PBES, MCF = "model.mcrl2", "model.lps", "model.aut", "model.pbes", "deadlock.mcf"
TRACE = "model.lps_dlk_0.trc"
REFERENCE = "reference.aut"
INITIAL = "gnn_init"
DEADLOCK_FREE = "[true*]<true>true"
# mCRL2 keywords and predefined sorts and functions (mCRL2 language reference) and
# the generator's own names.
RESERVED = frozenset(
    {
        "sort", "cons", "map", "var", "eqn", "act", "proc", "init", "struct", "glob", "pbes",
        "delta", "tau", "sum", "block", "allow", "hide", "rename", "comm", "val", "mu", "nu",
        "delay", "yaled", "nil", "forall", "exists", "lambda", "whr", "end", "true", "false",
        "if", "div", "mod", "in", "Bool", "Pos", "Nat", "Int", "Real", "List", "Set", "Bag",
        "FSet", "FBag", "min", "max", "succ", "pred", "abs", "exp", "head", "tail", "rhead",
        "rtail", "count", "floor", "ceil", "round", "Pos2Nat", "Nat2Pos", "Int2Nat",
        "Nat2Int", "Int2Pos", "Pos2Int", "Real2Int", "Int2Real", "Nat2Real", "Pos2Real",
        "Real2Nat", "Real2Pos", "gnn_init", "noop",
    }
)  # fmt: skip
_DES = re.compile(r"^des\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)")


class Mcrl2SpecConnector(Connector):
    """Export: an mCRL2 specification and its deadlock formula; validate_target: mCRL2."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing mCRL2 needs no tool; only validate_target runs the toolset.
        return evaluate(self.manifest, request, missing_tools=[])

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED)
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared
        text, agents = render(prepared, self.id, self.manifest.version)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        if prepared.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-MCRL2-OBSERVATIONS",
                    LossSeverity.WARN,
                    "A and C are dropped: process parameters carry the hidden state, and "
                    "modal formulas speak about actions, not state predicates",
                )
            )
        if len(prepared.lts.initial) > 1:
            loss.add(
                LossItem(
                    "LOSS-MCRL2-INITIAL",
                    LossSeverity.INFO,
                    f"{len(prepared.lts.initial)} initial states are reached through "
                    f"{INITIAL} steps (the lts.aut convention)",
                )
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact(MODEL, MEDIA_TYPE, text),
                Artifact(MCF, MCF_MEDIA_TYPE, DEADLOCK_FREE + "\n"),
            ],
            data={"identifiers": names.table(), "agents": agents},
        ).settle()

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        """Linearize, explore, check deadlock freedom; with ``cir``, bisimilarity with
        the ``lts.aut`` export of the same model."""
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        linear = tools.run(
            TOOL, ["mcrl22lps", "-q", MODEL, LPS], inputs={MODEL: artifact.data}, outputs=[LPS]
        )
        if linear.outcome is Outcome.UNAVAILABLE:
            return tool_unavailable(self.id, linear.reason)
        if linear.location is not None:
            result.tools.append(tools.tool_record(TOOL, linear.location))
        if not _ok(linear, LPS):
            return _failed(result, "mcrl22lps", linear)
        lps = linear.files[LPS]
        explored = tools.run(
            TOOL,
            ["lps2lts", "-q", "--deadlock", "--trace=1", LPS, AUT],
            inputs={LPS: lps},
            outputs=[AUT, TRACE],
        )
        if not _ok(explored, AUT):
            return _failed(result, "lps2lts", explored)
        aut = explored.files[AUT].decode("utf-8", "replace")
        states = _states(aut)
        expected = header.get("lts_states")
        result.data["lts_states"] = states
        if states != expected:
            result.diagnostics.append(
                error(
                    "GC-MCRL2-002",
                    f"lps2lts found {states} states; the support LTS gives {expected}",
                )
            )
        deadlock = Finding("deadlock", "deadlock", "holds")
        if TRACE in explored.files:
            printed = tools.run(TOOL, ["tracepp", TRACE], inputs={TRACE: explored.files[TRACE]})
            actions = [ln.strip() for ln in printed.stdout.splitlines() if ln.strip()]
            deadlock = Finding(
                "deadlock", "deadlock", "violated", detail="actions: " + " . ".join(actions)
            )
        formula = tools.run(
            TOOL,
            ["lps2pbes", "-f", MCF, LPS, PBES],
            inputs={LPS: lps, MCF: (DEADLOCK_FREE + "\n").encode()},
            outputs=[PBES],
        )
        if not _ok(formula, PBES):
            return _failed(result, "lps2pbes", formula)
        solved = tools.run(TOOL, ["pbes2bool", PBES], inputs={PBES: formula.files[PBES]})
        answer = solved.stdout.strip().splitlines()[-1:] if solved.ran else []
        if answer not in (["true"], ["false"]):
            return _failed(result, "pbes2bool", solved)
        findings = [
            deadlock,
            Finding(MCF, "mu-calculus", "holds" if answer == ["true"] else "violated"),
        ]
        if cir is not None:
            result.data["bisimilar"] = self._bisimilar(result, cir, explored.files[AUT])
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source=tool_source(result, "mCRL2", self.id, artifact),
            prefix="mcrl2",
        )
        return result.settle()

    def _bisimilar(self, result: OperationResult, cir: CIRGraph, aut: bytes) -> bool | None:
        from gnn_connector.interfaces import api

        reference = api.get("lts.aut").export(cir, Options(params={"labels": "mcrl2"}))
        if not reference.outcome.succeeded:
            return None
        compared = tools.run(
            TOOL,
            ["ltscompare", "--equivalence=bisim", AUT, REFERENCE],
            inputs={AUT: aut, REFERENCE: reference.artifacts[0].data},
        )
        verdict = compared.stdout.strip().splitlines()[-1:] if compared.ran else []
        if verdict == ["true"]:
            return True
        result.diagnostics.append(
            error(
                "GC-MCRL2-003",
                "the mCRL2 LTS is not strongly bisimilar to the lts.aut export: "
                + excerpt(compared.stdout + compared.stderr),
            )
        )
        return False

    def check(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export, then validate (deadlock freedom, bisimilarity with ``lts.aut``)."""
        exported = self.export(cir, opts)
        if not exported.outcome.succeeded:
            return exported
        checked = self.validate_target(exported.artifacts[0], cir=cir)
        checked.loss = exported.loss
        checked.artifacts = exported.artifacts + checked.artifacts
        return checked


def _ok(run: tools.ToolRun, output: str) -> bool:
    return run.outcome is Outcome.OK and run.exit_code == 0 and output in run.files


def _failed(result: OperationResult, step: str, run: tools.ToolRun) -> OperationResult:
    result.outcome = Outcome.FAILED
    result.reasons.append(f"{step} failed (exit {run.exit_code})")
    result.diagnostics.append(
        error("GC-MCRL2-001", f"{step}: " + excerpt(run.stderr + "\n" + run.stdout))
    )
    return result


def _states(aut: str) -> int | None:
    match = _DES.match(aut.strip())
    return int(match.group(3)) if match else None


# ------------------------------------------------------------------ rendering
@dataclass(frozen=True)
class Agent:
    process: str
    action: str
    factors: tuple[str, ...]
    group: int | None

    def to_dict(self) -> dict[str, Any]:
        return {"process": self.process, "action": self.action, "factors": list(self.factors)}


def render(prepared: Prepared, connector: str, version: str) -> tuple[str, list[dict[str, Any]]]:
    """The specification text and its agents (process, action, factors)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    fids, cids = prepared.factor_ids, prepared.control_ids
    owned: dict[int | None, list[int]] = {}
    for position in range(len(fids)):
        group = prepared.control_of(position)
        owner = group if group is not None else (0 if cids else None)
        owned.setdefault(owner, []).append(position)
    groups: list[int | None] = list(range(len(cids))) if cids else [None]
    agents = [
        Agent(
            names.name("proc", f"agent_{cids[g]}" if g is not None else "environment"),
            cids[g] if g is not None else "noop",
            tuple(fids[p] for p in owned.get(g, [])),
            g,
        )
        for g in groups
    ]
    initial_states = [lts.states[s] for s in lts.initial]
    extra = len(initial_states) > 1
    header = prepared.header(
        connector,
        agents=[a.to_dict() for a in agents],
        lts_states=len(lts.reachable()) + (1 if extra else 0),
    )
    out = [
        f"% {header_line(header)}",
        f"% Generated by GNN-Connector {connector} {version} from {prepared.model_name!r}",
        f"% ({prepared.graph.graph_id}); regenerate it, do not edit it. The qualitative",
        "% support of the model: transition, prior and observation probabilities are dropped.",
    ]
    for position, (fid, factor) in enumerate(zip(fids, model.factors, strict=True)):
        if factor.labels:
            values = ", ".join(
                f"{v} = {prepared.value_label(position, v)}" for v in range(factor.size)
            )
            out.append(f"% {fid}: {values}")
    declared = [f"{cid}: Nat" for cid in cids]
    if not cids:
        declared.append("noop")
    if extra:
        declared.append(INITIAL)
    out.append("act " + "; ".join(declared) + ";")
    out.append("")
    for agent in agents:
        out.extend(_process(prepared, agent, owned.get(agent.group, [])))
        out.append("")
    calls = []
    for state in initial_states:
        parts = [
            f"{a.process}({', '.join(str(state[fids.index(f)]) for f in a.factors)})"
            if a.factors
            else a.process
            for a in agents
        ]
        calls.append(" || ".join(parts))
    body = " + ".join(f"{INITIAL} . ({c})" for c in calls) if extra else calls[0]
    if len(agents) > 1:
        allowed = " | ".join(a.action for a in agents)
        body = f"allow({{{allowed}{', ' + INITIAL if extra else ''}}}, {body})"
    out.append(f"init {body};")
    return "\n".join(out) + "\n", [a.to_dict() for a in agents]


def _process(prepared: Prepared, agent: Agent, positions: Sequence[int]) -> list[str]:
    fids, model = prepared.factor_ids, prepared.model
    group = agent.group
    sizes = [model.factors[p].size for p in positions]
    params = ", ".join(f"{fids[p]}: Nat" for p in positions)
    head = f"proc {agent.process}({params}) =" if positions else f"proc {agent.process} ="
    tables = [prepared.successors(p) for p in positions]
    summands = []
    actions = range(model.controls[group].size) if group is not None else [0]
    for prev in joint(sizes):
        for a in actions:
            options = [
                tables[i][(prev[i], a if prepared.control_of(p) is not None else 0)]
                for i, p in enumerate(positions)
            ]
            guard = " && ".join(f"{fids[p]} == {prev[i]}" for i, p in enumerate(positions))
            act = f"{agent.action}({a})" if group is not None else "noop"
            for nxt in joint([len(o) for o in options]):
                values = ", ".join(str(options[i][k]) for i, k in enumerate(nxt))
                call = f"{agent.process}({values})" if positions else agent.process
                summands.append(f"({guard}) -> {act} . {call}" if guard else f"{act} . {call}")
    if not summands:
        summands = ["delta"]
    comment = f"% agent {comment_safe(agent.action)}: factors {', '.join(agent.factors)}"
    return [comment, head, "    " + "\n  + ".join(summands) + ";"]
