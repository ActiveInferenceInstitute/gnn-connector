"""``alloy.export``: the transition support of a GNN model as an Alloy 6 model.

Alloy 6 adds mutable (``var``) fields and linear temporal logic; the Analyzer
checks bounded traces. From the shared support service
(:mod:`gnn_connector.connectors.checkers`)::

    -- gnn-connector {...}
    abstract sig S_s {}                        (one signature per factor value)
    one sig s_0, s_1, s_2 extends S_s {}
    abstract sig A_u {}                        (one per action value of a control group)
    one sig u_0, u_1, u_2 extends A_u {}
    one sig State { var s : one S_s, var u : one A_u }   (u: the action taken now)
    fun B_s : S_s -> A_u -> S_s { s_0 -> u_1 -> s_1 + ... }   (exactly the support of B)
    fact init { State.s in s_0 }               (support of D)
    fact step { always (State.s' in State.u.(State.s.B_s)) }
    pred obs_o_0 { State.s in s_0 + s_1 + s_2 }          (support of A, sign of C)
    assert Safe_1 { always not (State.s = s_2) }          (option forbid)
    check Safe_1 for 1 but 1..4 steps
    pred Goal_1 { State.s = s_2 }                          (option goal)
    run Reach_Goal_1 { eventually Goal_1 } for 1 but 1..4 steps

Every signature is ``one`` (or abstract over ``one`` children), so scope 1
suffices; the step bound defaults to the reachable states + 1, enough for a
lasso through any reachable state, so a bounded check of a declared property
is complete. ``validate_target`` runs the Alloy 6.2.0 dispatcher headless
(``exec``, JSON output) in a leased JVM, one command at a time; instances come
back as CIR ``trace`` annotations when the model is passed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import (
    Finding,
    Mangler,
    Predicate,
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

MEDIA_TYPE = "text/x-alloy"
TOOL = "alloy"
MAIN = "org.alloytools.alloy.core.infra.Alloy"
MODEL = "model.als"
MAX_STEPS = 64
# `open` reads other files (relative paths included): exported models never use it.
_OPEN = re.compile(r"^\s*open\b", re.M)
# Alloy 6.2.0 keywords (org.alloytools.alloy.core/parser/Alloy.lex) and generated names.
RESERVED = frozenset(
    {
        "abstract", "after", "all", "always", "and", "as", "assert", "before", "but",
        "check", "disj", "else", "enabled", "event", "eventually", "exactly", "expect",
        "extends", "fact", "for", "fun", "historically", "iden", "iff", "implies", "in",
        "Int", "int", "let", "lone", "module", "no", "none", "not", "once", "one", "open",
        "or", "pred", "private", "releases", "run", "seq", "set", "sig", "since", "some",
        "steps", "String", "sum", "this", "triggered", "univ", "until", "var", "State",
        "init", "step", "Univ", "integer", "disjoint", "enum",
    }
)  # fmt: skip


class AlloyExportConnector(Connector):
    """Export: an Alloy 6 model; validate_target: the headless Analyzer in a leased JVM."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing Alloy needs no tool; only validate_target runs the Analyzer.
        return evaluate(self.manifest, request, missing_tools=[])

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED)
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared
        steps = int(params.get("steps") or min(len(prepared.lts.reachable()) + 1, MAX_STEPS))
        text, commands = render(prepared, self.id, self.manifest.version, steps)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        complete = steps >= len(prepared.lts.reachable()) + 1
        if not complete:
            loss.add(
                LossItem(
                    "LOSS-ALLOY-BOUNDED",
                    LossSeverity.WARN,
                    f"{steps} steps is below the reachable states + 1: a check without a "
                    "counterexample is only bounded evidence",
                )
            )
        if prepared.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-ALLOY-OBSERVATIONS",
                    LossSeverity.INFO,
                    "observations are predicates (obs_<o>_<k>, pref_/avoid_), not fields",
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
                "commands": commands,
                "steps": steps,
                "complete": complete,
                "properties": [p.to_dict() for p in prepared.properties()],
            },
        ).settle()

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        """One headless ``exec`` per command; ``cir`` turns instances into annotations."""
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        if _OPEN.search(artifact.data.decode("utf-8", "replace")):
            return OperationResult.refused(
                "validate_target", self.id, ["the model opens other files (refused)"]
            )
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        findings: list[Finding] = []
        for command in header.get("commands") or []:
            run = tools.run(
                TOOL,
                [MAIN, "exec", "-q", "-t", "json", "-o", "-", "-c", command["id"], MODEL],
                inputs={MODEL: artifact.data},
            )
            if run.outcome is Outcome.UNAVAILABLE:
                return tool_unavailable(self.id, run.reason)
            if not result.tools and run.location is not None:
                result.tools.append(tools.tool_record(TOOL, run.location))
            parsed = _instances(run.stdout) if run.ran and run.exit_code == 0 else None
            if parsed is None:
                result.outcome = Outcome.FAILED
                result.reasons.append(f"the Alloy Analyzer failed on {command['id']}")
                result.diagnostics.append(
                    error("GC-ALLOY-001", f"Alloy {command['id']}: " + excerpt(run.stderr))
                )
                return result
            found = bool(parsed)
            kind = str(command["kind"])
            if kind == "reachability":
                verdict = "reachable" if found else "unreachable"
            else:
                verdict = "violated" if found else "holds"
            steps = instance_steps(parsed, header) if found else []
            findings.append(Finding(str(command["property"]), kind, verdict, steps))
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source=tool_source(result, "alloy", self.id, artifact),
            prefix="alloy",
        )
        result.data["bounded_steps"] = header.get("steps")
        return result.settle()

    def check(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export, then validate the model against ``cir`` (instances as annotations)."""
        exported = self.export(cir, opts)
        if not exported.outcome.succeeded:
            return exported
        checked = self.validate_target(exported.artifacts[0], cir=cir)
        checked.loss = exported.loss
        checked.artifacts = exported.artifacts + checked.artifacts
        return checked


# ------------------------------------------------------------------ rendering
def _union(items: Sequence[str]) -> str:
    return " + ".join(items) if items else "none"


def render(
    prepared: Prepared, connector: str, version: str, steps: int
) -> tuple[str, list[dict[str, Any]]]:
    """The Alloy text and its commands (name, property, kind)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    fids, cids = prepared.factor_ids, prepared.control_ids
    for prop in lts.propositions:
        prepared.prop_ids[prop.name] = names.name("prop", prop.name)
    value_sig = [names.name("sig", f"S_{fid}") for fid in fids]
    action_sig = [names.name("sig", f"A_{cid}") for cid in cids]
    value_atoms = [
        [names.name("atom", f"{fid}_{v}") for v in range(f.size)]
        for fid, f in zip(fids, model.factors, strict=True)
    ]
    action_atoms = [
        [names.name("atom", f"{cid}_{v}") for v in range(g.size)]
        for cid, g in zip(cids, model.controls, strict=True)
    ]
    support = [names.name("fun", f"B_{fid}") for fid in fids]
    atoms = {a: ["factor", i, v] for i, row in enumerate(value_atoms) for v, a in enumerate(row)}
    atoms.update(
        {a: ["control", i, v] for i, row in enumerate(action_atoms) for v, a in enumerate(row)}
    )
    commands = [{"id": p.ident, "property": p.ident, "kind": "invariant"} for p in prepared.forbid]
    reach = {g.ident: names.name("cmd", f"Reach_{g.ident}") for g in prepared.goal}
    commands += [
        {"id": reach[g.ident], "property": g.ident, "kind": "reachability"} for g in prepared.goal
    ]
    header = prepared.header(
        connector,
        atoms=atoms,
        commands=commands,
        steps=steps,
        reachable_states=len(lts.reachable()),
    )
    out = [
        f"-- {header_line(header)}",
        f"-- Generated by GNN-Connector {connector} {version} from {prepared.model_name!r}",
        f"-- ({prepared.graph.graph_id}); regenerate it, do not edit it.",
        "-- The qualitative support of the model: probabilities are dropped.",
        "",
    ]
    for position, factor in enumerate(model.factors):
        note = comment_safe(factor.name)
        if factor.labels:
            note += ": " + ", ".join(
                f"{a} = {prepared.value_label(position, v)}"
                for v, a in enumerate(value_atoms[position])
            )
        out.append(f"-- values of {note}")
        out.append(f"abstract sig {value_sig[position]} {{}}")
        out.append(f"one sig {', '.join(value_atoms[position])} extends {value_sig[position]} {{}}")
    for g, control in enumerate(model.controls):
        out.append(f"-- actions of {comment_safe(control.name)}")
        out.append(f"abstract sig {action_sig[g]} {{}}")
        out.append(f"one sig {', '.join(action_atoms[g])} extends {action_sig[g]} {{}}")
    fields = [f"var {fid} : one {value_sig[i]}" for i, fid in enumerate(fids)]
    fields += [f"var {cid} : one {action_sig[g]}" for g, cid in enumerate(cids)]
    out.append("-- the current state; a control field is the action taken from it")
    out.append("one sig State {\n  " + ",\n  ".join(fields) + "\n}")
    out.append("")
    moves = []
    for position, fid in enumerate(fids):
        group = prepared.control_of(position)
        own = value_atoms[position]
        edges = []
        for (prev, a), targets in sorted(prepared.successors(position).items()):
            for t in targets:
                via = f" -> {action_atoms[group][a]}" if group is not None else ""
                edges.append(f"{own[prev]}{via} -> {own[t]}")
        arity = f"{value_sig[position]}" + (f" -> {action_sig[group]}" if group is not None else "")
        out.append(f"-- support of {comment_safe(model.factors[position].b_name)}")
        out.append(f"fun {support[position]} : {arity} -> {value_sig[position]} {{")
        out.append("  " + (" +\n  ".join(edges) if edges else "none -> none"))
        out.append("}")
        if group is not None:
            moves.append(f"State.{fid}' in State.{cids[group]}.(State.{fid}.{support[position]})")
        else:
            moves.append(f"State.{fid}' in State.{fid}.{support[position]}")
    out.append("")
    out.append("-- support of D (every value of a factor without D)")
    starts = [
        f"State.{fid} in {_union([value_atoms[i][v] for v in prepared.initial_values(i)])}"
        for i, fid in enumerate(fids)
    ]
    out.append("fact init { " + " and ".join(starts) + " }")
    out.append("fact step { always (" + " and ".join(moves) + ") }")
    out.append("")
    for prop in lts.propositions:
        formula = _states_formula(prepared, value_atoms, prepared.props_holding(prop.name))
        out.append(f"pred {prepared.prop_ids[prop.name]} {{ {formula} }}")
    scope = f"for 1 but 1..{steps} steps"
    for pred in prepared.forbid:
        out.append(f"-- forbid: {pred.text}")
        out.append(
            f"assert {pred.ident} {{ always not ({_predicate(prepared, value_atoms, pred)}) }}"
        )
        out.append(f"check {pred.ident} {scope}")
    for pred in prepared.goal:
        out.append(f"-- goal: {pred.text} (an instance is a witness)")
        out.append(f"pred {pred.ident} {{ {_predicate(prepared, value_atoms, pred)} }}")
        out.append(f"run {reach[pred.ident]} {{ eventually {pred.ident} }} {scope}")
    return "\n".join(out) + "\n", commands


def _predicate(prepared: Prepared, atoms: Sequence[Sequence[str]], pred: Predicate) -> str:
    parts = [f"State.{prepared.factor_ids[f]} = {atoms[f][v]}" for f, v in pred.terms]
    parts += [prepared.prop_ids[p] for p in pred.props]
    return " and ".join(parts)


def _states_formula(
    prepared: Prepared, atoms: Sequence[Sequence[str]], states: Sequence[int]
) -> str:
    if not states:
        return "some none"
    if len(states) == prepared.lts.n_states:
        return "no none"
    ids = prepared.factor_ids
    if len(ids) == 1:
        return f"State.{ids[0]} in {_union([atoms[0][prepared.lts.states[s][0]] for s in states])}"
    tuples = [
        " -> ".join(atoms[i][v] for i, v in enumerate(prepared.lts.states[s])) for s in states
    ]
    return f"({' -> '.join(f'State.{i}' for i in ids)}) in ({_union(tuples)})"


# --------------------------------------------------------------------- output
def _instances(stdout: str) -> list[dict[str, Any]] | None:
    """The instances of one command's JSON (empty: no instance); None when unreadable."""
    if not stdout.strip():
        return []
    try:
        data = json.loads(stdout)
    except ValueError:
        return None
    instances = data.get("instances") if isinstance(data, dict) else None
    return list(instances) if isinstance(instances, list) else None


def instance_steps(
    instances: Sequence[Mapping[str, Any]], header: Mapping[str, Any]
) -> list[tuple[tuple[int, ...], tuple[int, ...] | None]]:
    """A temporal instance (one entry per state) as joint states and actions taken."""
    fids = [f["id"] for f in header["factors"]]
    cids = [g["id"] for g in header["controls"]]
    atoms = header.get("atoms") or {}
    out: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []
    ordered = sorted(instances, key=lambda i: int(i.get("state", 0)))

    def value(values: Mapping[str, Any], field: str) -> int | None:
        cell = values.get(field) or []
        atom = cell[0][0].split("$")[0] if cell and cell[0] else None
        entry = atoms.get(atom) if atom else None
        return int(entry[2]) if entry else None

    for n, instance in enumerate(ordered):
        values = (instance.get("values") or {}).get("State$0") or {}
        state = [value(values, f) for f in fids]
        action = [value(values, c) for c in cids]
        if any(v is None for v in state):
            return []
        last = n + 1 == len(ordered)
        known = cids and not last and all(a is not None for a in action)
        out.append(
            (
                tuple(int(v or 0) for v in state),
                tuple(int(a or 0) for a in action) if known else None,
            )
        )
    return out
