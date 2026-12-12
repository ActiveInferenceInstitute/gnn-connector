"""``smv.export``: the transition support of a GNN model in the SMV language (NuSMV).

From the shared support service (:mod:`gnn_connector.connectors.checkers`)::

    -- gnn-connector {...}               (reversible identifier map, properties)
    MODULE main
    IVAR
      u : 0..2;                          (one input variable per control group)
    VAR
      s : 0..2;                          (one state variable per hidden-state factor)
    DEFINE
      obs_o_0 := s in {0, 1, 2};         (support of A, sign of C)
      Goal_1 := s = 2;
    INIT
      s in {0};                          (support of D)
    TRANS
      case
        s = 0 & u = 1 : next(s) in {0, 1};   (support of B)
        ...
      esac;
    CTLSPEC NAME Goal_1_recoverable := AG EF Goal_1;   (goal recoverability)
    LTLSPEC NAME Safe_1 := G !(s = 2);                 (declared safety)
    INVARSPEC NAME Goal_1_reached := !Goal_1;          (violation: a witness path)

``validate_target`` runs the pinned NuSMV 2.6.0 in a lease (batch mode) and
reads every verdict; counterexamples (LTL lassos keep their loop) and goal
witnesses come back as CIR ``trace`` annotations when the model is passed.
"""

from __future__ import annotations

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

MEDIA_TYPE = "text/x-smv"
TOOL = "nusmv"
# NuSMV 2.6.0 keywords (its lexer, code/nusmv/core/parser/input.l.*) and names it reserves.
RESERVED = frozenset(
    {
        "MODULE", "DEFINE", "MDEFINE", "CONSTANTS", "VAR", "IVAR", "FROZENVAR", "INIT",
        "TRANS", "INVAR", "SPEC", "CTLSPEC", "LTLSPEC", "PSLSPEC", "COMPUTE", "NAME",
        "INVARSPEC", "FAIRNESS", "JUSTICE", "COMPASSION", "ISA", "ASSIGN", "CONSTRAINT",
        "SIMPWFF", "CTLWFF", "LTLWFF", "PSLWFF", "COMPWFF", "IN", "MIN", "MAX", "MIRROR",
        "PRED", "PREDICATES", "process", "array", "of", "boolean", "integer", "real",
        "word", "word1", "bool", "signed", "unsigned", "extend", "resize", "sizeof",
        "uwconst", "swconst", "EX", "AX", "EF", "AF", "EG", "AG", "E", "F", "O", "G", "H",
        "X", "Y", "Z", "A", "U", "S", "V", "T", "BU", "EBF", "ABF", "EBG", "ABG", "case",
        "esac", "mod", "next", "init", "union", "in", "xor", "xnor", "self", "TRUE",
        "FALSE", "count", "toint", "abs", "max", "min", "floor", "main", "COMPID",
        "CONSTARRAY", "FUN", "ITYPE", "NEXTWFF", "READ", "WRITE", "Word", "typeof",
    }
)  # fmt: skip
_RESULT = re.compile(
    r"^-- (?P<kind>specification|invariant) (?P<expr>.*?)\s+is (?P<value>true|false)\s*$"
)
_STATE = re.compile(r"^\s*-> State: \d+\.(?P<i>\d+) <-\s*$")
_INPUT = re.compile(r"^\s*-> Input: \d+\.(?P<i>\d+) <-\s*$")
_ASSIGN = re.compile(r"^\s+(?P<var>[A-Za-z_][A-Za-z0-9_$#-]*) = (?P<value>-?\d+|TRUE|FALSE)\s*$")
_LOOP = "-- Loop starts here"


class SmvExportConnector(Connector):
    """Export: an SMV model for NuSMV; validate_target: NuSMV in a lease."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing SMV needs no tool; only validate_target runs NuSMV.
        return evaluate(self.manifest, request, missing_tools=[])

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED)
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared
        text, specs = render(prepared, self.id, self.manifest.version)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        if prepared.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-SMV-OBSERVATIONS",
                    LossSeverity.INFO,
                    "observations are DEFINE predicates (obs_<o>_<k>, pref_/avoid_), not variables",
                )
            )
        if any(f.labels for f in prepared.model.factors):
            loss.add(
                LossItem(
                    "LOSS-SMV-LABELS",
                    LossSeverity.INFO,
                    "state labels are comments; variables range over value indices 0..n-1",
                )
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.smv", MEDIA_TYPE, text)],
            data={
                "identifiers": names.table(),
                "specifications": specs,
                "properties": [p.to_dict() for p in prepared.properties()],
            },
        ).settle()

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        """NuSMV (batch) on the model; ``cir`` turns its traces into CIR annotations."""
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        run = tools.run(TOOL, ["model.smv"], inputs={"model.smv": artifact.data})
        if run.outcome is Outcome.UNAVAILABLE:
            return tool_unavailable(self.id, run.reason)
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if run.location is not None:
            result.tools.append(tools.tool_record(TOOL, run.location))
        specs = list(header.get("specs") or [])
        verdicts = parse_results(run.stdout, header) if run.outcome is Outcome.OK else []
        if run.outcome is not Outcome.OK or run.exit_code != 0 or len(verdicts) != len(specs):
            result.outcome = Outcome.FAILED
            result.reasons.append(
                f"NuSMV did not check the model (exit {run.exit_code}, "
                f"{len(verdicts)} of {len(specs)} results)"
            )
            result.diagnostics.append(
                error("GC-SMV-001", "NuSMV: " + excerpt(run.stderr + "\n" + run.stdout))
            )
            return result
        findings = [
            _finding(spec, value, steps, loop)
            for spec, (value, steps, loop) in zip(specs, verdicts, strict=True)
        ]
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source=tool_source(result, "NuSMV", self.id, artifact),
            prefix="nusmv",
        )
        return result.settle()

    def check(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export, then validate the model against ``cir`` (traces as annotations)."""
        exported = self.export(cir, opts)
        if not exported.outcome.succeeded:
            return exported
        checked = self.validate_target(exported.artifacts[0], cir=cir)
        checked.loss = exported.loss
        checked.artifacts = exported.artifacts + checked.artifacts
        return checked


# ------------------------------------------------------------------ rendering
def _set(values: Sequence[int]) -> str:
    return "{" + ", ".join(map(str, values)) + "}"


def _states_formula(prepared: Prepared, states: Sequence[int]) -> str:
    ids = prepared.factor_ids
    if not states:
        return "FALSE"
    if len(states) == prepared.lts.n_states:
        return "TRUE"
    if len(ids) == 1:
        return f"{ids[0]} in {_set([prepared.lts.states[s][0] for s in states])}"
    return " | ".join(
        "("
        + " & ".join(f"{i} = {v}" for i, v in zip(ids, prepared.lts.states[s], strict=True))
        + ")"
        for s in states
    )


def _predicate(prepared: Prepared, pred: Predicate) -> str:
    parts = [f"{prepared.factor_ids[f]} = {v}" for f, v in pred.terms]
    parts += [prepared.prop_ids[p] for p in pred.props]
    return " & ".join(parts)


def render(prepared: Prepared, connector: str, version: str) -> tuple[str, list[dict[str, Any]]]:
    """The SMV text and the specifications in NuSMV's checking order (CTL, LTL, INVAR)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    fids, cids = prepared.factor_ids, prepared.control_ids
    for prop in lts.propositions:
        prepared.prop_ids[prop.name] = names.name("prop", prop.name)
    ctl = [
        {"id": f"{g.ident}_recoverable", "property": g.ident, "kind": "ctl", "text": "AG EF"}
        for g in prepared.goal
    ]
    ltl = [
        {"id": p.ident, "property": p.ident, "kind": "ltl", "text": "G !"} for p in prepared.forbid
    ]
    invar = [
        {"id": f"{g.ident}_reached", "property": g.ident, "kind": "reachability", "text": "!"}
        for g in prepared.goal
    ]
    specs = ctl + ltl + invar
    for spec in specs:
        names.reserve(str(spec["id"]))
    header = prepared.header(connector, specs=specs, reachable_states=len(lts.reachable()))
    out = [
        f"-- {header_line(header)}",
        f"-- Generated by GNN-Connector {connector} {version} from {prepared.model_name!r}",
        f"-- ({prepared.graph.graph_id}); regenerate it, do not edit it. The qualitative",
        "-- support of the model: transition, prior and observation probabilities are dropped.",
        "MODULE main",
    ]
    if cids:
        out.append("IVAR")
        for g, (cid, control) in enumerate(zip(cids, model.controls, strict=True)):
            values = ", ".join(f"{v} = {prepared.action_label(g, v)}" for v in range(control.size))
            out.append(
                f"  {cid} : 0..{control.size - 1}; -- {comment_safe(control.name)}: {values}"
            )
    out.append("VAR")
    for position, (fid, factor) in enumerate(zip(fids, model.factors, strict=True)):
        values = ", ".join(f"{v} = {prepared.value_label(position, v)}" for v in range(factor.size))
        note = values if factor.labels else comment_safe(factor.name)
        out.append(f"  {fid} : 0..{factor.size - 1}; -- {note}")
    defines = [
        f"  {prepared.prop_ids[p.name]} := "
        f"{_states_formula(prepared, prepared.props_holding(p.name))};"
        for p in lts.propositions
    ]
    defines += [f"  {g.ident} := {_predicate(prepared, g)};" for g in prepared.goal]
    if defines:
        out.append("DEFINE")
        out.extend(defines)
    out.append("-- support of D (every value of a factor without D)")
    out.append("INIT")
    out.append(
        "  "
        + " & ".join(f"{fid} in {_set(prepared.initial_values(i))}" for i, fid in enumerate(fids))
        + ";"
    )
    for position, fid in enumerate(fids):
        group = prepared.control_of(position)
        factor = model.factors[position]
        out.append(f"-- support of {comment_safe(factor.b_name)} for {fid}")
        out.append("TRANS")
        out.append("  case")
        for (prev, a), nxt in sorted(prepared.successors(position).items()):
            guard = f"{fid} = {prev}" + (f" & {cids[group]} = {a}" if group is not None else "")
            value = f"next({fid}) in {_set(nxt)}" if nxt else "FALSE"
            out.append(f"    {guard} : {value};")
        out.append("    TRUE : FALSE;")
        out.append("  esac;")
    for spec, goal in zip(ctl, prepared.goal, strict=True):
        out.append(f"-- goal recoverability: {goal.text}")
        out.append(f"CTLSPEC NAME {spec['id']} := AG EF {goal.ident};")
    for spec, pred in zip(ltl, prepared.forbid, strict=True):
        out.append(f"-- forbid: {pred.text}")
        out.append(f"LTLSPEC NAME {spec['id']} := G !({_predicate(prepared, pred)});")
    for spec, goal in zip(invar, prepared.goal, strict=True):
        out.append(f"-- goal reachability: a counterexample is a witness path to {goal.text}")
        out.append(f"INVARSPEC NAME {spec['id']} := !{goal.ident};")
    return "\n".join(out) + "\n", specs


# ----------------------------------------------------------------- NuSMV output
Steps = list[tuple[tuple[int, ...], tuple[int, ...] | None]]


def parse_results(stdout: str, header: Mapping[str, Any]) -> list[tuple[bool, Steps, int | None]]:
    """Every ``-- specification/invariant ... is true|false`` with its trace, in order."""
    blocks: list[tuple[bool, list[str]]] = []
    for line in stdout.splitlines():
        match = _RESULT.match(line)
        if match:
            blocks.append((match.group("value") == "true", []))
        elif blocks:
            blocks[-1][1].append(line)
    return [(value, *trace(lines, header)) for value, lines in blocks]


def trace(lines: Sequence[str], header: Mapping[str, Any]) -> tuple[Steps, int | None]:
    """A NuSMV trace (only changed values are printed) as full joint states, each with
    the input taken from it, and the lasso's loop start."""
    fids = [f["id"] for f in header["factors"]]
    cids = [g["id"] for g in header["controls"]]
    states: list[dict[str, int]] = []
    taken: dict[int, dict[str, int]] = {}  # state index -> input taken from it
    state: dict[str, int] = {}
    choice: dict[str, int] = {}
    target: dict[str, int] | None = None
    loop: int | None = None
    pending_loop = False
    for line in lines:
        if line.strip() == _LOOP:
            pending_loop = True
        elif _STATE.match(line):
            state = dict(state)
            states.append(state)
            target = state
            if pending_loop:
                loop, pending_loop = len(states) - 1, False
        elif _INPUT.match(line):
            choice = dict(choice)
            taken[len(states) - 1] = choice
            target = choice
        elif (
            target is not None
            and (match := _ASSIGN.match(line))
            and match.group("value") not in ("TRUE", "FALSE")
        ):
            target[match.group("var")] = int(match.group("value"))
    steps: Steps = []
    for i, values in enumerate(states):
        if not set(fids) <= set(values):
            return [], None
        action = taken.get(i) if i + 1 < len(states) else None
        digits = tuple(action[c] for c in cids) if action and set(cids) <= set(action) else None
        steps.append((tuple(values[f] for f in fids), digits))
    return steps, loop


def _finding(spec: Mapping[str, Any], value: bool, steps: Steps, loop: int | None) -> Finding:
    kind = str(spec["kind"])
    if kind == "reachability":
        verdict = "unreachable" if value else "reachable"
    else:
        verdict = "holds" if value else "violated"
    return Finding(
        str(spec["id"]),
        kind,
        verdict,
        [] if value else steps,
        loop_start=loop if not value and kind == "ltl" else None,
    )
