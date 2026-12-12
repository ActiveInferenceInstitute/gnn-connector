"""``promela.export``: the transition support of a GNN model as a Promela model for SPIN.

Agents are processes: one ``proctype`` per control group (the agent owning the
factors its action drives; uncontrolled factors go to the first agent, or to an
``environment`` process when there is no control). The support LTS moves every
factor at once, so the model runs in synchronous rounds: each agent picks its
action and its factors' next values from the support of ``B`` (guarded
nondeterministic choices) and marks itself ready; a ``step`` process commits
all next values together. Factor variables change only at commits, so every
safety or reachability property over them has the LTS's answer::

    byte s;  byte next_s;  byte u;  bool ready_u;  bool started;
    #define obs_o_0 (s == 0 || s == 1 || s == 2)     (support of A, sign of C)
    #define bad_Safe_1 (started && (s == 2))         (option forbid)
    proctype agent_u() { do :: atomic { !ready_u -> if :: u = 0 :: u = 1 fi;
                                        if :: s == 0 && u == 1 -> next_s = 1 ... fi;
                                        ready_u = true } od }
    proctype step() { do :: atomic { ready_u -> s = next_s; printf(...); ready_u = false } od }
    init { atomic { if :: s = 0 fi; ...; started = true; run agent_u(); run step() } }
    ltl Safe_1 { [] !bad_Safe_1 }
    ltl Goal_1 { [] !goal_Goal_1 }                    (violation: a witness)

``validate_target`` runs the pinned SPIN 6.5.2 in a lease, once for deadlocks
(invalid end states) and once per property (``spin -run``, which compiles the
generated verifier with the host C compiler inside the lease); each property
run keeps only its own ``ltl`` block, so a trail replays against its claim.
Trails are replayed (``spin -t``) and the commits' ``GNN-STEP`` lines become
the trace, with both agents' actions.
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

MEDIA_TYPE = "text/x-promela"
TOOL = "spin"
MODEL = "model.pml"
TRAIL = "model.pml.trail"
# Promela keywords (SPIN 6 manual pages), names pan.c defines, and C keywords:
# Promela variables become C struct fields in the generated verifier.
RESERVED = frozenset(
    {
        "active", "assert", "atomic", "bit", "bool", "break", "byte", "chan", "d_step",
        "D_proctype", "do", "else", "empty", "enabled", "eval", "false", "fi", "for", "full",
        "get_priority", "goto", "hidden", "if", "in", "init", "inline", "int", "len", "local",
        "ltl", "mtype", "nempty", "never", "nfull", "notrace", "np_", "od", "of", "pc_value",
        "pid", "print", "printf", "printm", "priority", "proctype", "provided", "run", "select",
        "set_priority", "short", "show", "skip", "timeout", "trace", "true", "typedef",
        "unless", "unsigned", "xr", "xs", "c_code", "c_decl", "c_expr", "c_state", "c_track",
        "auto", "case", "char", "const", "continue", "default", "double", "enum", "extern",
        "float", "long", "register", "return", "signed", "sizeof", "static", "struct",
        "switch", "union", "void", "volatile", "while", "now", "state", "step", "started",
        "environment", "main", "pan", "trpt", "depth", "errors",
    }
)  # fmt: skip
_STEP = re.compile(r"GNN-(?P<kind>INIT|STEP)((?: -?\d+)+)")
# spin -run compiles embedded C into the verifier and the C preprocessor reads
# included files: an artifact with either is never run.
_EMBEDDED = re.compile(
    r"\bc_(?:code|decl|expr|state|track)\b|^\s*#\s*(?:include|line|pragma)\b", re.M
)
_ERRORS = re.compile(r"errors: (\d+)")


class PromelaExportConnector(Connector):
    """Export: a Promela model (agents as processes); validate_target: SPIN in a lease."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing Promela needs no tool; only validate_target runs SPIN.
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
        loss.add(
            LossItem(
                "LOSS-PROMELA-ROUNDS",
                LossSeverity.INFO,
                "the synchronous LTS step is a round (agents choose, then one commit): SPIN's "
                "state count includes the intermediate states; factor values change only at "
                "commits",
            )
        )
        if prepared.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-PROMELA-OBSERVATIONS",
                    LossSeverity.INFO,
                    "observations are #define predicates (obs_<o>_<k>, pref_/avoid_), not "
                    "channels or variables",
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
                "agents": agents,
                "properties": [p.to_dict() for p in prepared.properties()],
            },
        ).settle()

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        """SPIN per property (and for deadlocks); ``cir`` turns trails into annotations."""
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        text = artifact.data.decode("utf-8", "replace")
        if _EMBEDDED.search(text):
            return OperationResult.refused(
                "validate_target",
                self.id,
                [
                    "the model embeds C code or includes files (refused: spin -run would compile "
                    "or read them)"
                ],
            )
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        findings: list[Finding] = []
        runs = [("deadlock", "deadlock", None)]
        runs += [(p["id"], _kind(p["kind"]), p["id"]) for p in header.get("properties") or []]
        for prop, kind, claim in runs:
            model = only_claim(text, claim).encode("utf-8")
            args = ["-run", MODEL] if claim else ["-run", "-noclaim", MODEL]
            search = tools.run(TOOL, args, inputs={MODEL: model}, outputs=[TRAIL])
            if search.outcome is Outcome.UNAVAILABLE:
                return tool_unavailable(self.id, search.reason)
            if not result.tools and search.location is not None:
                result.tools.append(tools.tool_record(TOOL, search.location))
            errors = _ERRORS.search(search.stdout)
            if search.outcome is not Outcome.OK or errors is None:
                result.outcome = Outcome.FAILED
                result.reasons.append(f"SPIN did not verify {prop} (exit {search.exit_code})")
                result.diagnostics.append(
                    error(
                        "GC-PROMELA-001", f"SPIN {prop}: " + excerpt(search.stdout + search.stderr)
                    )
                )
                return result
            if int(errors.group(1)) == 0:
                verdict = "unreachable" if kind == "reachability" else "holds"
                findings.append(Finding(prop, kind, verdict))
                continue
            steps: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []
            if TRAIL in search.files:
                replayed = tools.run(
                    TOOL, ["-t", MODEL], inputs={MODEL: model, TRAIL: search.files[TRAIL]}
                )
                steps = trail_steps(replayed.stdout, header)
            verdict = "reachable" if kind == "reachability" else "violated"
            findings.append(Finding(prop, kind, verdict, steps))
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source=tool_source(result, "spin", self.id, artifact),
            prefix="spin",
        )
        return result.settle()

    def check(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """Export, then validate the model against ``cir`` (trails as annotations)."""
        exported = self.export(cir, opts)
        if not exported.outcome.succeeded:
            return exported
        checked = self.validate_target(exported.artifacts[0], cir=cir)
        checked.loss = exported.loss
        checked.artifacts = exported.artifacts + checked.artifacts
        return checked


# ------------------------------------------------------------------ rendering
def _kind(kind: str) -> str:
    return "reachability" if kind == "goal" else "invariant"


def _type(size: int) -> str:
    return "byte" if size <= 256 else "int"


def _states_formula(prepared: Prepared, states: Sequence[int]) -> str:
    ids = prepared.factor_ids
    if not states:
        return "false"
    if len(states) == prepared.lts.n_states:
        return "true"
    return " || ".join(
        "("
        + " && ".join(f"{i} == {v}" for i, v in zip(ids, prepared.lts.states[s], strict=True))
        + ")"
        for s in states
    )


def _predicate(prepared: Prepared, pred: Predicate) -> str:
    parts = [f"{prepared.factor_ids[f]} == {v}" for f, v in pred.terms]
    parts += [prepared.prop_ids[p] for p in pred.props]
    return " && ".join(parts)


def render(prepared: Prepared, connector: str, version: str) -> tuple[str, list[dict[str, Any]]]:
    """The Promela text and its agents (process name, control, factors)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    fids, cids = prepared.factor_ids, prepared.control_ids
    for prop in lts.propositions:
        prepared.prop_ids[prop.name] = names.name("prop", prop.name)
    nxt = [names.name("aux", f"next_{fid}") for fid in fids]
    agents: list[dict[str, Any]] = []
    owned: dict[int | None, list[int]] = {}
    for position in range(len(fids)):
        group = prepared.control_of(position)
        owner = group if group is not None else (0 if cids else None)
        owned.setdefault(owner, []).append(position)
    for group in [*range(len(cids))] if cids else [None]:
        proc = names.name("proc", f"agent_{cids[group]}" if group is not None else "environment")
        ready = names.name("aux", f"ready_{proc}")
        agents.append(
            {
                "process": proc,
                "ready": ready,
                "control": cids[group] if group is not None else None,
                "factors": [fids[p] for p in owned.get(group, [])],
            }
        )
    bad = {p.ident: names.name("aux", f"bad_{p.ident}") for p in prepared.forbid}
    good = {g.ident: names.name("aux", f"goal_{g.ident}") for g in prepared.goal}
    header = prepared.header(connector, agents=agents, reachable_states=len(lts.reachable()))
    out = [
        f"/* {header_line(header)} */",
        f"/* Generated by GNN-Connector {connector} {version} from {prepared.model_name!r}",
        f"   ({prepared.graph.graph_id}); regenerate it, do not edit it. The qualitative",
        "   support of the model: transition, prior and observation probabilities are dropped.",
        "   Each LTS step is a round: every agent picks its action and next values, then step",
        "   commits them together. */",
        "",
    ]
    for position, (fid, factor) in enumerate(zip(fids, model.factors, strict=True)):
        labels = ", ".join(f"{v} = {prepared.value_label(position, v)}" for v in range(factor.size))
        note = labels if factor.labels else comment_safe(factor.name)
        out.append(f"{_type(factor.size)} {fid}; /* 0..{factor.size - 1}: {note} */")
        out.append(f"{_type(factor.size)} {nxt[position]};")
    for g, (cid, control) in enumerate(zip(cids, model.controls, strict=True)):
        labels = ", ".join(f"{v} = {prepared.action_label(g, v)}" for v in range(control.size))
        out.append(f"{_type(control.size)} {cid}; /* action taken in the round: {labels} */")
    for agent in agents:
        out.append(f"bool {agent['ready']};")
    out.append("bool started;")
    out.append("")
    for prop in lts.propositions:
        formula = _states_formula(prepared, prepared.props_holding(prop.name))
        out.append(f"#define {prepared.prop_ids[prop.name]} ({formula})")
    for pred in prepared.forbid:
        out.append(f"#define {bad[pred.ident]} (started && ({_predicate(prepared, pred)}))")
    for pred in prepared.goal:
        out.append(f"#define {good[pred.ident]} (started && ({_predicate(prepared, pred)}))")
    out.append("")
    for group, agent in zip([*range(len(cids))] if cids else [None], agents, strict=True):
        out.append(f"proctype {agent['process']}() {{")
        out.append("  do")
        out.append("  :: atomic {")
        out.append(f"       !{agent['ready']} ->")
        if group is not None:
            out.append("       if")
            out.extend(f"       :: {cids[group]} = {v}" for v in range(model.controls[group].size))
            out.append("       fi;")
        for position in owned.get(group, []):
            fid = fids[position]
            own = prepared.control_of(position)
            out.append(f"       /* support of {comment_safe(model.factors[position].b_name)} */")
            out.append("       if")
            for (prev, a), targets in sorted(prepared.successors(position).items()):
                guard = f"{fid} == {prev}" + (f" && {cids[own]} == {a}" if own is not None else "")
                for target in targets:
                    out.append(f"       :: {guard} -> {nxt[position]} = {target}")
            out.append("       fi;")
        out.append(f"       {agent['ready']} = true")
        out.append("     }")
        out.append("  od")
        out.append("}")
        out.append("")
    ready = " && ".join(a["ready"] for a in agents)
    printed = [*cids, *fids]
    out += [
        "proctype step() {",
        "  do",
        "  :: atomic {",
        f"       {ready} ->",
        *(f"       {fid} = {nxt[i]};" for i, fid in enumerate(fids)),
        f'       printf("GNN-STEP{" %d" * len(printed)}\\n", {", ".join(printed)});',
        "       " + "; ".join(f"{a['ready']} = false" for a in agents),
        "     }",
        "  od",
        "}",
        "",
        "init {",
        "  atomic {",
        "    /* support of D (every value of a factor without D) */",
    ]
    for position, fid in enumerate(fids):
        choices = " ".join(f":: {fid} = {v}" for v in prepared.initial_values(position))
        out.append(f"    if {choices} fi;")
    out.append(f'    printf("GNN-INIT{" %d" * len(fids)}\\n", {", ".join(fids)});')
    out.append("    started = true;")
    out.extend(f"    run {a['process']}();" for a in agents)
    out.append("    run step()")
    out.append("  }")
    out.append("}")
    for pred in prepared.forbid:
        out.append(f"/* forbid: {pred.text} */")
        out.append(f"ltl {pred.ident} {{ [] !{bad[pred.ident]} }}")
    for pred in prepared.goal:
        out.append(f"/* goal: {pred.text} (a violation is a witness) */")
        out.append(f"ltl {pred.ident} {{ [] !{good[pred.ident]} }}")
    return "\n".join(out) + "\n", agents


# ----------------------------------------------------------------------- SPIN
def only_claim(text: str, keep: str | None) -> str:
    """The model with only the ``ltl`` block named ``keep`` (none for ``None``)."""
    lines = []
    for line in text.splitlines():
        if line.startswith("ltl ") and line.split()[1] != keep:
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def trail_steps(
    stdout: str, header: Mapping[str, Any]
) -> list[tuple[tuple[int, ...], tuple[int, ...] | None]]:
    """The replayed trail's commits: ``GNN-INIT`` values, then each ``GNN-STEP``."""
    n_factors = len(header["factors"])
    n_controls = len(header["controls"])
    states: list[tuple[int, ...]] = []
    actions: list[tuple[int, ...] | None] = []
    for match in _STEP.finditer(stdout):
        values = tuple(int(v) for v in match.group(2).split())
        if match.group("kind") == "INIT" and len(values) == n_factors:
            states, actions = [values], []
        elif states and len(values) == n_controls + n_factors:
            actions.append(values[:n_controls] if n_controls else None)
            states.append(values[n_controls:])
    return [(state, actions[i] if i < len(actions) else None) for i, state in enumerate(states)]
