"""``tla.export``: the transition support of a GNN model as a semantic TLA+ module.

GNN's own TLA+ serializer writes variable signatures only (a round-trip
carrier with the model in a comment). This connector writes what TLC can
check, from the qualitative support (:mod:`gnn_connector.connectors.checkers`,
:mod:`gnn_connector.cir.lts`)::

    ---- MODULE LabIncubationAgent ----
    \\* gnn-connector {...}            (the reversible identifier map, properties)
    EXTENDS Naturals
    VARIABLES s
    vars == <<s>>
    Succ_s(p, a) == CASE p = 0 /\\ a = 0 -> {0} [] ...   (support of B)
    TypeOK == s \\in 0..2
    Init == s \\in {0}                                 (support of D)
    Action_u_0 == s' \\in Succ_s(s, 0)                  (one operator per action value)
    Next == Action_u_0 \\/ Action_u_1 \\/ Action_u_2
    Spec == Init /\\ [][Next]_vars
    obs_o_0 == s \\in {0, 1, 2}                        (support of A, sign of C)
    Safe_1 == ~(s = 2)                                 (option forbid)
    NotGoal_1 == ~(s = 2)                              (option goal: TLC's violation is a witness)
    ====

plus a TLC configuration (``INIT``, ``NEXT``, ``TypeOK`` and the safety
invariants). ``validate_target`` runs SANY and TLC (pinned ``tla2tools.jar``,
leased JVM): TLC's distinct-state count must equal the LTS's reachable states,
deadlocks are reported, and each property gets a verdict; with the model in
hand (``cir=``) counterexamples and witnesses come back as CIR ``trace``
annotations (:func:`cir.annotations.trace_from_lts`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from gnn_connector.cir.factor import joint
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import (
    Finding,
    Mangler,
    Predicate,
    Prepared,
    artifact_problem,
    ascii_identifier,
    attach_findings,
    comment_safe,
    header_line,
    prepare,
    read_header,
    tool_unavailable,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

MEDIA_TYPE = "text/x-tla"
CFG_MEDIA_TYPE = "text/x-tla-config"
TOOL = "tla"
TLC = ("tlc2.TLC", "-workers", "1", "-nowarning", "-fp", "0", "-cleanup", "-metadir", "meta")
EXIT_OK, EXIT_DEADLOCK, EXIT_VIOLATION = 0, 11, 12
_MODULE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# TLA+ keywords (Specifying Systems, section 15.1) and what EXTENDS Naturals defines.
RESERVED = frozenset(
    {
        "ASSUME",
        "ASSUMPTION",
        "AXIOM",
        "BOOLEAN",
        "CASE",
        "CHOOSE",
        "CONSTANT",
        "CONSTANTS",
        "DOMAIN",
        "ELSE",
        "ENABLED",
        "EXCEPT",
        "EXTENDS",
        "FALSE",
        "IF",
        "IN",
        "INSTANCE",
        "LET",
        "LOCAL",
        "MODULE",
        "OTHER",
        "STRING",
        "SUBSET",
        "THEN",
        "THEOREM",
        "TRUE",
        "UNCHANGED",
        "UNION",
        "VARIABLE",
        "VARIABLES",
        "WITH",
        "LAMBDA",
        "ACTION",
        "COROLLARY",
        "DEFINE",
        "BY",
        "HAVE",
        "HIDE",
        "LEMMA",
        "NEW",
        "OBVIOUS",
        "OMITTED",
        "ONLY",
        "PICK",
        "PROOF",
        "PROPOSITION",
        "PROVE",
        "QED",
        "RECURSIVE",
        "SUFFICES",
        "STATE",
        "TAKE",
        "TEMPORAL",
        "USE",
        "WITNESS",
        "Nat",
        "Naturals",
        "Init",
        "Next",
        "Spec",
        "vars",
        "TypeOK",
    }
)
_STATE = re.compile(r"^State (?P<n>\d+): <(?P<label>[^>]*)>\s*$")
_ASSIGN = re.compile(r"^(?:/\\\s*)?(?P<var>[A-Za-z_][A-Za-z0-9_]*) = (?P<value>-?\d+)\s*$")
_DISTINCT = re.compile(r"(\d+) distinct states? found")


class TlaExportConnector(Connector):
    """Export: TLA+ module and TLC configuration; validate_target: SANY and TLC."""

    # ------------------------------------------------------------ admission
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing TLA+ needs no tool; only validate_target runs TLC.
        return evaluate(self.manifest, request, missing_tools=[])

    # --------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        module = str(params.get("module") or _module_name(cir))
        if not _MODULE_NAME.match(module) or module in RESERVED:
            return OperationResult.failed(
                "export",
                self.id,
                f"module name {module!r} is not a TLA+ identifier",
                [error("GC-TLA-001", f"module name {module!r} is not a TLA+ identifier")],
            )
        names = Mangler({*RESERVED, module}, forbidden_prefixes=("WF_", "SF_"))
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared
        text, actions = render(prepared, module, self.id, self.manifest.version)
        config = render_config(prepared, ["TypeOK", *(p.ident for p in prepared.forbid)])
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        loss.extend(_loss(prepared))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact(f"{module}.tla", MEDIA_TYPE, text),
                Artifact(f"{module}.cfg", CFG_MEDIA_TYPE, config),
            ],
            data={
                "module": module,
                "identifiers": names.table(),
                "actions": actions,
                "reachable_states": len(prepared.lts.reachable()),
                "properties": [p.to_dict() for p in prepared.properties()],
            },
        ).settle()

    # ------------------------------------------------------ validate_target
    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        """SANY, then TLC per property; ``cir`` turns TLC's traces into CIR annotations."""
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}  # artifact_problem checked it
        module = str(header["module"])
        source = {f"{module}.tla": artifact.data}
        sany = tools.run(TOOL, ["tla2sany.SANY", f"{module}.tla"], inputs=source)
        if sany.outcome is Outcome.UNAVAILABLE:
            return tool_unavailable(self.id, sany.reason)
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if sany.location is not None:
            result.tools.append(tools.tool_record(TOOL, sany.location))
        if sany.outcome is not Outcome.OK or _sany_failed(sany.stdout):
            result.outcome = Outcome.FAILED
            result.reasons.append("SANY rejected the module")
            result.diagnostics.append(error("GC-TLA-002", "SANY: " + _excerpt(sany.stdout)))
            result.data["sany"] = sany.stdout
            return result
        findings: list[Finding] = []
        runs = [("TypeOK", "invariant", True)]
        runs += [
            (p["id"], "invariant", False) for p in header["properties"] if p["kind"] == "forbid"
        ]
        runs += [
            (f"Not{p['id']}", "reachability", False)
            for p in header["properties"]
            if p["kind"] == "goal"
        ]
        for invariant, kind, deadlock in runs:
            run = _tlc(module, artifact.data, invariant, deadlock)
            if run.outcome is not Outcome.OK or run.exit_code not in (
                EXIT_OK,
                EXIT_DEADLOCK,
                EXIT_VIOLATION,
            ):
                result.outcome = Outcome.FAILED
                result.reasons.append(f"TLC failed on {invariant} (exit {run.exit_code})")
                result.diagnostics.append(
                    error("GC-TLA-003", f"TLC {invariant}: " + _excerpt(run.stdout))
                )
                return result
            if deadlock:
                result.data["distinct_states"] = distinct_states(run.stdout)
            findings.append(_finding(header, invariant, kind, run.exit_code, run.stdout))
        expected = header.get("reachable_states")
        if result.data.get("distinct_states") != expected:
            result.diagnostics.append(
                error(
                    "GC-TLA-004",
                    f"TLC found {result.data.get('distinct_states')} distinct states; the "
                    f"support LTS has {expected} reachable states",
                )
            )
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source=_source(result, self.id, artifact),
            prefix="tlc",
        )
        return result.settle()

    def check(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export, then validate the module against ``cir`` (traces as annotations)."""
        exported = self.export(cir, opts)
        if not exported.outcome.succeeded:
            return exported
        checked = self.validate_target(exported.artifacts[0], cir=cir)
        checked.loss = exported.loss
        checked.artifacts = exported.artifacts + checked.artifacts
        return checked


# ------------------------------------------------------------------ rendering
def _module_name(cir: CIRGraph) -> str:
    """The model name in CamelCase, mangled like every identifier (``Modèle π`` ->
    ``Modu00E8leU03C0``)."""
    words = [ascii_identifier(w) for w in str(cir.metadata.get("model_name") or "").split()]
    name = "".join(w[:1].upper() + w[1:] for w in words).replace("_", "")
    return name if name and name[0].isalpha() and name not in RESERVED else "GnnModel"


def _set(values: Sequence[int]) -> str:
    return "{" + ", ".join(map(str, values)) + "}"


def _predicate(prepared: Prepared, pred: Predicate) -> str:
    parts = [f"{prepared.factor_ids[f]} = {v}" for f, v in pred.terms]
    parts += [prepared.prop_ids[p] for p in pred.props]
    return " /\\ ".join(parts) if len(parts) > 1 else parts[0]


def _states_formula(prepared: Prepared, states: Sequence[int]) -> str:
    """``TRUE`` exactly in ``states`` (LTS numbers), over the factor variables."""
    if not states:
        return "FALSE"
    ids = prepared.factor_ids
    if len(ids) == 1:
        return f"{ids[0]} \\in {_set([prepared.lts.states[s][0] for s in states])}"
    tuples = ", ".join("<<" + ", ".join(map(str, prepared.lts.states[s])) + ">>" for s in states)
    return f"<<{', '.join(ids)}>> \\in {{{tuples}}}"


def render(
    prepared: Prepared, module: str, connector: str, version: str
) -> tuple[str, dict[str, list[int]]]:
    """The module text and the action operators (name -> joint action digits)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    fids, cids = prepared.factor_ids, prepared.control_ids
    succ = [names.name("op", f"Succ_{fid}") for fid in fids]
    for prop in lts.propositions:
        prepared.prop_ids[prop.name] = names.name("prop", prop.name)
    actions: dict[str, list[int]] = {}
    for digits in joint(model.action_radices) if cids else [()]:
        suffix = "_".join(f"{cid}_{d}" for cid, d in zip(cids, digits, strict=True))
        actions[names.name("op", "Action_" + suffix if suffix else "Step")] = list(digits)
    header = prepared.header(
        connector,
        module=module,
        actions=actions,
        reachable_states=len(lts.reachable()),
    )
    out = [
        f"---- MODULE {module} ----",
        f"\\* {header_line(header)}",
        f"\\* Generated by GNN-Connector {connector} {version} from {prepared.model_name!r} "
        f"({prepared.graph.graph_id});",
        "\\* regenerate it, do not edit it. This is the qualitative support of the model:",
        "\\* transition, prior and observation probabilities are dropped, and a state is",
        "\\* reachable here exactly when it has positive probability of being reached.",
        "EXTENDS Naturals",
        "",
        f"VARIABLES {', '.join(fids)}",
        f"vars == <<{', '.join(fids)}>>",
        "",
    ]
    for position, (fid, factor) in enumerate(zip(fids, model.factors, strict=True)):
        named = f"{fid} ({comment_safe(factor.name)})" if fid != factor.name else fid
        values = ", ".join(f"{v} = {prepared.value_label(position, v)}" for v in range(factor.size))
        out.append(f"\\* {named}: " + (values if factor.labels else f"0..{factor.size - 1}"))
    out.append("")
    for position, fid in enumerate(fids):
        group = prepared.control_of(position)
        table = prepared.successors(position)
        owner = f"{fid}, {cids[group]}" if group is not None else fid
        out.append(f"\\* Support of {comment_safe(model.factors[position].b_name)} over ({owner}).")
        rows = []
        for (prev, a), nxt in sorted(table.items()):
            guard = f"p = {prev} /\\ a = {a}" if group is not None else f"p = {prev}"
            rows.append(f"{guard} -> {_set(nxt)}")
        params = "p, a" if group is not None else "p"
        pad = " " * (len(f"{succ[position]}({params}) == CASE "))
        out.append(f"{succ[position]}({params}) == CASE " + f"\n{pad[:-3]}[] ".join(rows))
        out.append("")
    out.append(
        "TypeOK == "
        + "\n          ".join(
            f"/\\ {fid} \\in 0..{f.size - 1}" for fid, f in zip(fids, model.factors, strict=True)
        )
    )
    out.append("")
    inits = [f"/\\ {fid} \\in {_set(prepared.initial_values(i))}" for i, fid in enumerate(fids)]
    out.append("\\* Support of D (every value of a factor without D).")
    out.append("Init == " + "\n        ".join(inits))
    out.append("")
    for name, chosen in actions.items():
        lines = []
        for position, fid in enumerate(fids):
            group = prepared.control_of(position)
            call = (
                f"{succ[position]}({fid}, {chosen[group]})"
                if group is not None
                else (f"{succ[position]}({fid})")
            )
            lines.append(f"/\\ {fid}' \\in {call}")
        label = " | ".join(f"{cids[g]}={prepared.action_label(g, d)}" for g, d in enumerate(chosen))
        out.append(f"\\* action {label or 'noop'}")
        out.append(f"{name} == " + f"\n{' ' * (len(name) + 4)}".join(lines))
    out.append("")
    out.append("Next == " + "\n        ".join(f"\\/ {name}" for name in actions))
    out.append("")
    out.append("Spec == Init /\\ [][Next]_vars")
    out.append("")
    if lts.propositions:
        out.append("\\* Propositions: possible observations (support of A), sign of C.")
        for prop in lts.propositions:
            out.append(
                f"{prepared.prop_ids[prop.name]} == "
                + _states_formula(prepared, prepared.props_holding(prop.name))
            )
        out.append("")
    for pred in prepared.forbid:
        out.append(f"\\* forbid: {pred.text}")
        out.append(f"{pred.ident} == ~({_predicate(prepared, pred)})")
    for pred in prepared.goal:
        out.append(f"\\* goal: {pred.text} (a violation of Not{pred.ident} is a witness)")
        out.append(f"{pred.ident} == {_predicate(prepared, pred)}")
        out.append(f"Not{pred.ident} == ~{pred.ident}")
    out.append("====")
    return "\n".join(out) + "\n", actions


def render_config(prepared: Prepared, invariants: Sequence[str]) -> str:
    return config_text(invariants)


def config_text(invariants: Sequence[str]) -> str:
    return "INIT Init\nNEXT Next\n" + "".join(f"INVARIANT {name}\n" for name in invariants)


def _loss(prepared: Prepared) -> list[LossItem]:
    out = []
    if any(f.labels for f in prepared.model.factors):
        out.append(
            LossItem(
                "LOSS-TLA-LABELS",
                LossSeverity.INFO,
                "state labels are comments; variables range over value indices 0..n-1",
            )
        )
    if prepared.model.modalities:
        out.append(
            LossItem(
                "LOSS-TLA-OBSERVATIONS",
                LossSeverity.INFO,
                "observations are state predicates (obs_<o>_<k>, pref_/avoid_), not variables",
            )
        )
    return out


# ---------------------------------------------------------------------- TLC
def _tlc(module: str, text: bytes, invariant: str, deadlock: bool) -> tools.ToolRun:
    args = [*TLC, *(() if deadlock else ("-deadlock",)), "-config", f"{module}.cfg", module]
    return tools.run(
        TOOL,
        args,
        inputs={
            f"{module}.tla": text,
            f"{module}.cfg": config_text([invariant]).encode(),
        },
    )


def _sany_failed(stdout: str) -> bool:
    return any(
        marker in stdout
        for marker in ("*** Errors", "***Parse Error***", "Semantic errors", "Fatal errors")
    )


def _excerpt(text: str, limit: int = 1200) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("Picked up")]
    out = "\n".join(lines)
    return out if len(out) <= limit else out[:limit] + " ..."


def distinct_states(stdout: str) -> int | None:
    found = _DISTINCT.search(stdout)
    return int(found.group(1)) if found else None


def tlc_trace(
    stdout: str, header: Mapping[str, Any]
) -> list[tuple[tuple[int, ...], tuple[int, ...] | None]]:
    """TLC's error trace as ``(joint state, joint action taken from it)``."""
    fids = [f["id"] for f in header["factors"]]
    actions = {k: tuple(v) for k, v in (header.get("actions") or {}).items()}
    states: list[dict[str, int]] = []
    labels: list[str] = []
    current: dict[str, int] | None = None
    for line in stdout.splitlines():
        if "violated by the initial state" in line:
            current = {}
            states.append(current)
            labels.append("Initial")
            continue
        if match := _STATE.match(line):
            current = {}
            states.append(current)
            labels.append(match.group("label").split(" ")[0])
            continue
        if current is not None and (match := _ASSIGN.match(line.strip())):
            current[match.group("var")] = int(match.group("value"))
        elif current is not None and not line.strip():
            current = None
    steps: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []
    for i, values in enumerate(states):
        if set(values) != set(fids):
            break
        state = tuple(values[f] for f in fids)
        action = actions.get(labels[i + 1]) if i + 1 < len(states) else None
        steps.append((state, action if header["controls"] else None))
    return steps


def _finding(
    header: Mapping[str, Any], invariant: str, kind: str, code: int | None, stdout: str
) -> Finding:
    prop = invariant[3:] if kind == "reachability" else invariant
    if code == EXIT_DEADLOCK:
        return Finding(prop, "deadlock", "violated", tlc_trace(stdout, header), detail="deadlock")
    if code == EXIT_VIOLATION:
        verdict = "reachable" if kind == "reachability" else "violated"
        return Finding(prop, kind, verdict, tlc_trace(stdout, header))
    return Finding(prop, kind, "unreachable" if kind == "reachability" else "holds")


def _source(result: OperationResult, connector: str, artifact: Artifact) -> dict[str, Any]:
    record = result.tools[0] if result.tools else {}
    return {
        "tool": "tla2tools",
        "version": str(record.get("version") or "unknown"),
        "connector": connector,
        "artifact_hash": artifact.hash,
    }
