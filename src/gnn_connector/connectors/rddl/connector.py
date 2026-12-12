"""``rddl.ippc``: RDDL domains and instances (IPPC) <-> CIR, checked by pyRDDLGym (issue #49).

Import parses the verified subset of RDDL (:mod:`.syntax`), grounds the
instance and reads its exact factored model (:mod:`.semantics`): bool and
enum state fluents, tabular CPFs (``if``, ``switch``, ``Bernoulli``,
``Discrete``, ``KronDelta`` and arithmetic over non-fluents), observation
fluents as modalities, ``init-state`` as ``D``. Export writes one document
with domain, non-fluents and instance (:mod:`.write`). The claimed level (L1)
is the model's structure and tensors: factor sizes, ``B``, the initial state,
control-group sizes and ``A`` (identity observations of a fully observed
model are equivalent to none); names, labels and ``C`` are not compared.

``validate_target`` runs the pinned pyRDDLGym 2.7 in a lease
(``data/tools/rddl_enumerate.py``): its own simulator evaluates every CPF for
every joint state and legal joint action, with the random draws enumerated,
and the exact distribution of next states (and observations) must equal the
product of the imported tensors.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.factor import FactorError, factored_cir, factored_model, joint
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.formal.exact import horizon_of
from gnn_connector.connectors.rddl.semantics import (
    DEFAULT_MAX_STATES,
    Grounded,
    Key,
    factored,
    ground,
)
from gnn_connector.connectors.rddl.syntax import (
    RddlError,
    RddlLimit,
    RddlUnsupported,
    parse,
)
from gnn_connector.connectors.rddl.write import identity_over_one, render
from gnn_connector.connectors.toolscript import run_script
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/x-rddl"
ARTIFACT = "model.rddl"
TOOL = "rddl"
SCRIPT = "rddl_enumerate.py"
DEFAULT_HORIZON = 40
MAX_QUERIES = 2048
TOLERANCE = 1e-9
MAX_MISMATCHES = 20


class RddlIppcConnector(Connector):
    """Import and export (``rddl.ippc.yaml``); pyRDDLGym only for ``validate_target``."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Parsing, grounding and writing need no tool; pyRDDLGym only checks.
        return evaluate(self.manifest, request, missing_tools=[])

    # ---------------------------------------------------------------- import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        data = src.data
        extra = params.get("instance_text")
        if extra:
            data += b"\n" + (extra.encode("utf-8") if isinstance(extra, str) else bytes(extra))
        grounded = self._read(data, src.name, params, "import")
        if isinstance(grounded, OperationResult):
            return grounded
        record = grounded.record
        metadata: dict[str, Any] = {
            "model_name": record["domain"],
            "rddl": record,
            "model_parameters": {"num_hidden_states": grounded.model.n_states},
        }
        if record.get("horizon"):
            metadata["model_parameters"]["num_timesteps"] = record["horizon"]
        graph = factored_cir(grounded.model, Origin(self.id, src.hash), metadata=metadata)
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"), grounded.loss)
        header = sidecar.parse_header(src.text().splitlines()[:20], "//")
        if header.get("cir"):
            graph.metadata["source_cir"] = header["cir"]
        graph = self.reattach_sidecar(graph, header, opts, result, loss)
        result.data["rddl"] = summary(grounded)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _read(
        self, data: bytes, name: str, params: dict[str, Any], operation: str
    ) -> Grounded | OperationResult:
        try:
            doc = parse(data)
            inst = ground(doc, params.get("instance"))
            return factored(inst, max_states=int(params.get("max_states", DEFAULT_MAX_STATES)))
        except RddlLimit as exc:
            return OperationResult.refused(operation, self.id, [f"{self.id}: {exc}"])
        except RddlUnsupported as exc:
            return OperationResult.unsupported(operation, self.id, f"{self.id}: {exc}")
        except RddlError as exc:
            return OperationResult.failed(
                operation,
                self.id,
                str(exc),
                [error("GC-RDDL-001", str(exc), span=Span(name, line=exc.line))],
            )

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            model = factored_model(cir)
        except FactorError as exc:
            return OperationResult.unsupported(
                "export", self.id, f"{self.id} needs a discrete factored model: {exc}"
            )
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        if model.notes:
            loss.add(LossItem("LOSS-FACTOR-PARTIAL", LossSeverity.WARN, "; ".join(model.notes)))
        horizon = params.get("horizon") or horizon_of(cir)
        if horizon is None:
            horizon = DEFAULT_HORIZON
            loss.add(
                LossItem(
                    "LOSS-RDDL-HORIZON",
                    LossSeverity.INFO,
                    f"no ModelTimeHorizon/num_timesteps: horizon {DEFAULT_HORIZON} written",
                )
            )
        discount = float(params.get("discount", 1.0))
        loss.add(
            LossItem(
                "LOSS-RDDL-DISCOUNT",
                LossSeverity.INFO,
                f"discount {discount} from "
                + ("the discount option" if "discount" in params else "the default")
                + ": GNN models have no discount factor",
            )
        )
        side = sidecar.build(cir)
        name = str(cir.metadata.get("model_name") or "model")
        recorded = cir.metadata.get("rddl")
        recorded = recorded if isinstance(recorded, dict) else {}
        header = [
            sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash),
            f"Generated by GNN-Connector {self.id} {self.manifest.version} from "
            f"{_comment(name)!r}; regenerate it, do not edit it.",
        ]
        written = render(
            model,
            name=str(recorded.get("domain") or name),
            horizon=int(horizon),
            discount=discount,
            header=header,
            blocks=(recorded.get("non_fluents"), recorded.get("instance")),
        )
        loss.extend(written.loss)
        used = _represented(cir, model)
        others = sorted(set(cir.nodes) - used)
        if others:
            loss.add(
                LossItem(
                    "LOSS-NOT-IN-VIEW",
                    LossSeverity.INFO,
                    f"{len(others)} node(s) have no place in an RDDL domain",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact(ARTIFACT, MEDIA_TYPE, written.text), side],
            data={
                "rddl": {
                    "mdp": written.observed or not model.modalities,
                    "horizon": int(horizon),
                    "discount": discount,
                    "identifiers": written.identifiers,
                    "values": written.values,
                }
            },
        ).settle()

    # ------------------------------------------------------------ projection
    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            model = factored_model(graph)
        except FactorError as exc:
            return {"error": str(exc)}
        position = {f.name: i for i, f in enumerate(model.factors)}
        return {
            "factors": [
                {
                    "size": f.size,
                    "b": _rounded(f.b),
                    "initial": _mode(f.d),
                    "controlled": f.control is not None,
                }
                for f in model.factors
            ],
            "controls": sorted(g.size for g in model.controls),
            "modalities": [
                {
                    "size": m.size,
                    "depends_on": [position[d] for d in m.depends_on],
                    "a": _rounded(m.a),
                }
                for m in model.modalities
                if not identity_over_one(model, m)
            ],
        }

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        """pyRDDLGym's exact transitions for every state and legal action against ours."""
        grounded = self._read(artifact.data, artifact.name, {}, "validate_target")
        if isinstance(grounded, OperationResult):
            return grounded
        radices = grounded.radices()
        n_queries = math.prod(radices) * len(grounded.joint_actions)
        if n_queries > MAX_QUERIES:
            return OperationResult.unsupported(
                "validate_target",
                self.id,
                f"{self.id}: {n_queries} state-action pairs exceed {MAX_QUERIES} "
                "(validation enumerates every one)",
            )
        states = [grounded.assignment(d) for d in joint(radices)]
        queries = [
            {"state": _grounded(grounded, s, "state"), "action": _grounded(grounded, a, "action")}
            for s in states
            for a in grounded.joint_actions
        ]
        request = {"model": ARTIFACT, "queries": queries}
        run = run_script(
            TOOL,
            SCRIPT,
            ["request.json"],
            {
                ARTIFACT: artifact.data,
                "request.json": json.dumps(request, sort_keys=True).encode("utf-8"),
            },
        )
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        result.tools.extend(run.tool)
        if run.lease is not None:
            result.data["lease"] = run.lease
        if not run.ok or run.payload is None:
            result.outcome = run.outcome
            result.reasons.append(run.reason or "pyRDDLGym did not run")
            if run.outcome is Outcome.FAILED:
                result.diagnostics.append(error("GC-RDDL-002", run.reason or "pyRDDLGym failed"))
            return result
        payload = run.payload
        comparison = compare(grounded, states, payload)
        result.data["comparison"] = comparison
        result.data["pyrddlgym"] = {
            k: payload.get(k) for k in ("pyrddlgym", "pomdp", "horizon", "discount", "paths")
        }
        if not comparison["equal"]:
            result.outcome = Outcome.FAILED
            result.reasons.append(
                "pyRDDLGym's transitions differ from the imported tensors "
                f"({len(comparison['mismatches'])} mismatch(es) shown)"
            )
            result.diagnostics.append(
                error("GC-RDDL-003", f"transitions differ: {comparison['mismatches'][0]}")
            )
        return result.settle()


# ------------------------------------------------------------------ helpers
def summary(grounded: Grounded) -> dict[str, Any]:
    return {
        "factors": [[f.label for f in comp] for comp in grounded.components],
        "states": math.prod(grounded.radices()),
        "joint_actions": len(grounded.joint_actions),
        "control_groups": [g.name for g in grounded.groups],
        "observations": [o.fluent.label for o in grounded.observations],
    }


def _comment(text: str) -> str:
    return "".join(ch if ch.isprintable() else " " for ch in text)[:120]


def _mode(values: Any) -> int | None:
    if values is None:
        return None
    numbers = [float(v) for v in values]
    return numbers.index(max(numbers))


def _rounded(values: Any) -> Any:
    if isinstance(values, (list, tuple)):
        return [_rounded(v) for v in values]
    return round(float(values), 12)


def _represented(cir: CIRGraph, model: Any) -> set[str]:
    names = {f.name for f in model.factors} | {g.name for g in model.controls}
    names |= {m.name for m in model.modalities}
    names |= {f.b_name for f in model.factors} | {f.d_name for f in model.factors if f.d_name}
    names |= {m.a_name for m in model.modalities} | {m.c_name for m in model.modalities if m.c_name}
    return {n.id for n in cir.nodes.values() if str(n.get("name")) in names}


def _grounded(grounded: Grounded, assignment: dict[Key, Any], kind: str) -> dict[str, Any]:
    fluents = grounded.inst.states if kind == "state" else grounded.inst.actions
    return {f.grounded: assignment[f.key] for f in fluents}


def expected(
    grounded: Grounded, state: dict[Key, Any], action: dict[Key, Any]
) -> dict[tuple[tuple[int, ...], tuple[Any, ...]], float]:
    """Our distribution of (next component digits, observation values) for one query."""
    digits = grounded.digits(state)
    per_component = []
    for c, b in enumerate(grounded.b):
        g = grounded.control[c]
        a = grounded.groups[g].index(action) if g is not None else 0
        per_component.append([(n, b[n][digits[c]][a]) for n in range(len(b)) if b[n][digits[c]][a]])
    out: dict[tuple[tuple[int, ...], tuple[Any, ...]], float] = {}
    for combo in _product(per_component):
        nxt = tuple(n for n, _ in combo)
        p = math.prod((q for _, q in combo), start=Fraction(1))
        observations: list[list[tuple[Any, Fraction]]] = []
        for o in grounded.observations:
            column = []
            for value in range(len(o.fluent.values)):
                cell = o.a[value]
                for c in o.depends:
                    cell = cell[nxt[c]]
                if cell:
                    column.append((o.fluent.values[value], cell))
            observations.append(column)
        for obs in _product(observations):
            q = math.prod((w for _, w in obs), start=Fraction(1))
            key = (nxt, tuple(v for v, _ in obs))
            out[key] = out.get(key, 0.0) + float(p * q)
    return out


def _product(options: list[list[Any]]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = [()]
    for values in options:
        out = [(*prefix, v) for prefix in out for v in values]
    return out


def compare(
    grounded: Grounded, states: list[dict[Key, Any]], payload: dict[str, Any]
) -> dict[str, Any]:
    """pyRDDLGym's enumerated outcomes against :func:`expected`, query by query."""
    by_name = {f.grounded: f for f in grounded.inst.states}
    obs_names = [o.fluent.grounded for o in grounded.observations]
    mismatches: list[str] = []
    results = payload.get("results") or []
    queries = [(s, a) for s in states for a in grounded.joint_actions]
    if len(results) != len(queries):
        mismatches.append(f"pyRDDLGym answered {len(results)} of {len(queries)} queries")
    for (state, action), outcomes in zip(queries, results, strict=False):
        found: dict[tuple[tuple[int, ...], tuple[Any, ...]], float] = {}
        for outcome in outcomes:
            try:
                nxt = {by_name[k].key: v for k, v in outcome["state"].items()}
                key = (
                    grounded.digits(nxt),
                    tuple(outcome.get("obs", {}).get(name) for name in obs_names),
                )
            except (KeyError, RddlError, TypeError) as exc:
                mismatches.append(f"unreadable outcome {outcome!r}: {exc}")
                continue
            found[key] = found.get(key, 0.0) + float(outcome["p"])
        want = expected(grounded, state, action)
        keys = set(want) | set(found)
        bad = [k for k in keys if abs(want.get(k, 0.0) - found.get(k, 0.0)) > TOLERANCE]
        if bad:
            k = sorted(bad, key=repr)[0]
            mismatches.append(
                f"state {_show(state)} action {_show(action)}: next {k}: expected "
                f"{want.get(k, 0.0)}, pyRDDLGym {found.get(k, 0.0)}"
            )
    initial = payload.get("initial") or {}
    ours = {f.grounded: grounded.inst.init[f.key] for f in grounded.inst.states}
    if initial and initial != ours:
        mismatches.append(f"initial state: ours {ours}, pyRDDLGym {initial}")
    return {
        "equal": not mismatches,
        "queries": len(queries),
        "outcomes": sum(len(r) for r in results),
        "exact": True,
        "mismatches": mismatches[:MAX_MISMATCHES],
    }


def _show(assignment: dict[Key, Any]) -> str:
    parts = []
    for (name, args), value in assignment.items():
        label = f"{name}({','.join(args)})" if args else name
        parts.append(f"{label}={value}")
    return "{" + ", ".join(parts) + "}"
