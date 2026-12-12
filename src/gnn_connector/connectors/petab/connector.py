"""``petab.problem``: PEtab 1 problems -> linearized continuous GNN models; measurements (#122).

Import reads the problem YAML (checked against the vendored PEtab 1 schema),
the parameter, observable, condition and measurement tables, and the SBML
model they name (resolved from ``files`` or below ``base_dir``; never fetched).
One simulation condition (option ``condition``, default the first measured
one) is applied to the SBML model together with the parameter table's nominal
values; the SBML reader of ``sbml.model`` builds the ODE and the shared
linearization service linearizes it with the PEtab **observables as outputs**
(``H`` rows: exact when the formula is affine in the states, the tangent with
``LOSS-PETAB-OBSERVABLE-NONLINEAR`` otherwise) and the PEtab **noise model as
``R``** (standard deviations from ``noiseFormula`` and the measurement table's
``noiseParameters``; Laplace and log-scale noise are converted with loss).
Priors, bounds, scales and estimation flags are carried as declarations.

Ingest turns a measurement table (or every table of a problem) into
observation records: factor ``observableId``, a continuous value, the time
``t0 + time`` in the model's time unit, the condition as source.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gnn_connector.cir import linearize as lin
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.petab.tables import (
    _MEASUREMENT_COLUMNS,
    Files,
    PetabError,
    Problem,
    overrides_vary,
    placeholders,
    read_measurements,
    read_problem,
    read_tsv,
)
from gnn_connector.connectors.sbml.parse import NotLevel3, SbmlError, SbmlModel, parse_sbml
from gnn_connector.connectors.sbml.semantics import SemanticsError, build_ode
from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import ode
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.hashing import canonical_json, pretty_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.tiers import TrustError, assign_tier, load_profile

DEFAULT_Q = 1e-6
EPOCH = "1970-01-01T00:00:00Z"


def _value(text: str) -> ex.Num | ex.Sym:
    try:
        return ex.Num(float(text))
    except ValueError:
        return ex.Sym(text)


def _files(raw: Any) -> dict[str, bytes]:
    return {a.name: a.data for a in raw or []}


def apply_condition(model: SbmlModel, problem: Problem, condition: str) -> list[LossItem]:
    """Parameter-table nominal values, then the condition's overrides, onto the SBML model."""
    loss: list[LossItem] = []
    for parameter in problem.parameters.values():
        if parameter.id in model.parameters and parameter.nominal is not None:
            model.parameters[parameter.id].value = parameter.nominal
            model.initial_assignments.pop(parameter.id, None)
    row = problem.conditions[condition]
    for column, text in sorted(row.items()):
        if column in ("conditionId", "conditionName") or text == "" or text.lower() == "nan":
            continue
        value = _value(text)
        if isinstance(value, ex.Sym):
            source = problem.parameters.get(value.name)
            if source is not None and source.nominal is not None:
                number = source.nominal
            elif value.name in model.parameters and model.parameters[value.name].value is not None:
                number = float(model.parameters[value.name].value or 0.0)
            else:
                raise PetabError(f"condition {condition}: {column} = {text!r} has no value")
        else:
            number = value.value
        if column in model.parameters:
            model.parameters[column].value = number
        elif column in model.species:
            species = model.species[column]
            if species.has_only_substance_units:
                species.initial_amount, species.initial_concentration = number, None
            else:
                species.initial_amount, species.initial_concentration = None, number
        elif column in model.compartments:
            model.compartments[column].size = number
        else:
            raise PetabError(f"condition table column {column!r} is not an SBML entity")
        model.initial_assignments.pop(column, None)
    return loss


def _state_symbols(model: SbmlModel, states: list[str]) -> set[str]:
    return set(states) | set(model.species)


def _derived(model: SbmlModel) -> set[str]:
    return {r.variable for r in model.rules if r.variable} | {r.id for r in model.reactions}


class PetabProblemConnector(Connector):
    # ------------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        files = Files(_files(params.get("files")), params.get("base_dir"))
        try:
            problem, document = read_problem(src.data, files)
            model = parse_sbml(problem.sbml or b"")
        except NotLevel3 as exc:
            return OperationResult.unsupported(
                "import", self.id, f"{exc}: convert the model to Level 3 (sbml.model with libSBML)"
            )
        except (PetabError, SbmlError) as exc:
            if getattr(exc, "unsupported", False):
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-PETAB-001", str(exc), span=Span(src.name))]
            )
        measured = [m.condition for m in problem.measurements]
        condition = str(params.get("condition") or (measured[0] if measured else ""))
        if condition not in problem.conditions:
            return OperationResult.failed(
                "import", self.id, f"condition {condition!r} is not in the condition table"
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        try:
            apply_condition(model, problem, condition)
            built = build_ode(model)
            outputs, notes = self._outputs(problem, model, built, condition)
            built.ode.outputs = outputs
            noise = lin.NoiseAssumption(
                q=params.get("process_noise", DEFAULT_Q),
                r=1.0,
                basis="R from the PEtab noise model; Q and the prior covariance declared "
                "(process_noise, prior_cov)",
                prior_cov=params.get("prior_cov", 1.0),
            )
            r_at = self._noise(problem, model, built, condition, notes)
            result = ode.linearize(
                built.ode,
                dt=float(params.get("dt", 1.0)),
                noise=noise,
                operating_point=str(params.get("operating_point", "initial")),
                x0=params.get("x0"),
                r_at=r_at,
            )
        except PetabError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        except SemanticsError as exc:
            if exc.unsupported:
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            return OperationResult.failed("import", self.id, f"SBML model: {exc}")
        except (ex.EvalError, ex.ExprError, ode.OdeError, lin.LinearizationError) as exc:
            return OperationResult.failed("import", self.id, f"cannot linearize: {exc}")
        loss.extend(built.loss)
        loss.extend(notes)
        others = sorted(set(problem.conditions) - {condition})
        if others:
            loss.add(
                LossItem(
                    "LOSS-PETAB-OTHER-CONDITIONS",
                    LossSeverity.INFO,
                    f"the model is linearized for condition {condition}; others are metadata",
                    scope=",".join(others),
                )
            )
        if any(m.preequilibration for m in problem.measurements if m.condition == condition):
            loss.add(
                LossItem(
                    "LOSS-PETAB-PREEQUILIBRATION",
                    LossSeverity.WARN,
                    "preequilibration is not simulated; linearize at operating_point "
                    "steady_state to approximate it",
                    scope=condition,
                )
            )
        estimated = sorted(p.id for p in problem.parameters.values() if p.estimate)
        if estimated:
            loss.add(
                LossItem(
                    "LOSS-PETAB-ESTIMATION-DECLARED",
                    LossSeverity.INFO,
                    "estimated parameters are fixed at their nominal values; bounds, scales "
                    "and priors are carried as declarations (metadata.petab, GNN section PEtab)",
                    scope=",".join(estimated),
                )
            )
        if problem.visualization:
            loss.add(
                LossItem(
                    "LOSS-PETAB-VISUALIZATION",
                    LossSeverity.INFO,
                    "visualization tables are not read",
                    scope=",".join(problem.visualization),
                )
            )
        source = {
            "problem": {
                "format_version": document["format_version"],
                "sbml_file": problem.sbml_name,
                "condition": condition,
                "conditions": sorted(problem.conditions),
                "measurements": len(problem.measurements),
            },
            "observables": [
                {
                    "id": o.id,
                    "formula": o.formula_text,
                    "transformation": o.transformation,
                    "noise_formula": o.noise_text,
                    "noise_distribution": o.distribution,
                }
                for o in problem.observables.values()
            ],
            "parameters": [p.record() for p in problem.parameters.values()],
            "sbml_network": built.network,
            "units": built.units,
        }
        graph = ode.to_cir(
            built.ode, result, Origin(self.id, src.hash), section="PEtab", source=source
        )
        loss.extend([i for i in graph.loss if i not in loss.items])
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "condition": condition,
                "observables": list(problem.observables),
                "states": [q.id for q in built.ode.states],
                "measurements": len(problem.measurements),
                "R": result.model.r,
                "model_kinds": ["continuous"],
            },
        ).settle()

    def _outputs(
        self, problem: Problem, model: SbmlModel, built: Any, condition: str
    ) -> tuple[
        list[tuple[ode.Quantity, Callable[[Sequence[float], Sequence[float]], float]]],
        list[LossItem],
    ]:
        environment = built.environment
        nominal = {p.id: p.nominal for p in problem.parameters.values() if p.nominal is not None}
        states = [q.id for q in built.ode.states]
        state_symbols = _state_symbols(model, states)
        derived = _derived(model)
        outputs = []
        notes: list[LossItem] = []
        for observable in problem.observables.values():
            mapping = {
                k: _value(v) for k, v in placeholders(problem, observable.id, condition).items()
            }
            formula = ex.substitute(observable.formula, mapping)
            output = _output(ex.compile_expr(formula), nominal, environment)
            outputs.append(
                (ode.Quantity(observable.id, 0.0, None, observable.name, "observable"), output)
            )
            symbols = ex.symbols(formula)
            linear: bool | None = None
            if not symbols & derived:
                linear = (
                    ex.affine(
                        formula, state_symbols, {**nominal, **environment(built.ode.x_init, [])}
                    )
                    is not None
                )
            else:
                linear = _numerically_linear(output, built.ode.x_init)
            if not linear:
                notes.append(
                    LossItem(
                        "LOSS-PETAB-OBSERVABLE-NONLINEAR",
                        LossSeverity.WARN,
                        f"{observable.id} = {observable.formula_text} is not linear in the states; "
                        "its H row is the tangent at the operating point",
                        scope=observable.id,
                    )
                )
            if overrides_vary(problem, observable.id, condition):
                notes.append(
                    LossItem(
                        "LOSS-PETAB-OVERRIDES-VARY",
                        LossSeverity.WARN,
                        "measurement rows give different observable or noise parameters; the "
                        "first row's are used",
                        scope=observable.id,
                    )
                )
        return outputs, notes

    def _noise(
        self, problem: Problem, model: SbmlModel, built: Any, condition: str, notes: list[LossItem]
    ) -> Callable[[list[float], list[float], list[float] | None], list[list[float]]]:
        environment = built.environment
        nominal = {p.id: p.nominal for p in problem.parameters.values() if p.nominal is not None}
        dependent = _state_symbols(model, [q.id for q in built.ode.states]) | _derived(model)
        observables = list(problem.observables.values())

        def r_at(x: list[float], u: list[float], y: list[float] | None) -> list[list[float]]:
            env = {**nominal, **environment(x, u)}
            variances = []
            for index, observable in enumerate(observables):
                mapping = {
                    k: _value(v) for k, v in placeholders(problem, observable.id, condition).items()
                }
                noise = ex.substitute(observable.noise, mapping)
                sigma = abs(ex.evaluate(noise, env))
                if ex.symbols(noise) & dependent:
                    notes.append(
                        self._note(
                            "NOISE-STATE-DEPENDENT",
                            observable.id,
                            "noise depends on the state; R is evaluated at the operating point",
                        )
                    )
                variance = sigma**2
                if observable.distribution == "laplace":
                    variance = 2.0 * sigma**2
                    notes.append(
                        self._note(
                            "LAPLACE-APPROXIMATED",
                            observable.id,
                            "Laplace noise replaced by a normal of the same variance (2 b^2)",
                        )
                    )
                if observable.transformation != "lin":
                    level = abs((y or [0.0] * len(observables))[index])
                    factor = level * (
                        math.log(10.0) if observable.transformation == "log10" else 1.0
                    )
                    variance *= factor**2
                    notes.append(
                        self._note(
                            "TRANSFORMATION-LINEARIZED",
                            observable.id,
                            f"{observable.transformation}-scale noise converted to linear "
                            "scale at the operating point (delta method)",
                        )
                    )
                variances.append(variance)
            return [
                [v if i == j else 0.0 for j in range(len(variances))]
                for i, v in enumerate(variances)
            ]

        return r_at

    @staticmethod
    def _note(code: str, scope: str, detail: str) -> LossItem:
        return LossItem(f"LOSS-PETAB-{code}", LossSeverity.WARN, detail, scope=scope)

    # ------------------------------------------------------------------ ingest
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "default"))
            measurements = self._measurements(src, params)
            seconds = self._seconds(params)
            start = datetime.fromisoformat(str(params.get("t0", EPOCH)).replace("Z", "+00:00"))
            if start.tzinfo is None:
                raise PetabError("t0 needs a UTC offset")
        except (TrustError, OSError, PetabError, ValueError, units.UnitError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        known = set(params.get("observables") or [])
        model_cir: CIRGraph | None = params.get("model_cir")
        if model_cir is not None:
            for key in ("petab", "sbml"):
                for item in (model_cir.metadata.get(key) or {}).get("outputs") or []:
                    known.add(str(item.get("id")))
        native = str(params.get("native_trust", "T0"))
        signed = bool(params.get("signed", False))
        stream = ObservationStream(Path(params["stream"])) if params.get("stream") else None
        diagnostics: list[Diagnostic] = []
        records: list[dict[str, Any]] = []
        written = 0
        for name, m in measurements:
            span = Span(file=name, line=m.row + 2)
            if not math.isfinite(m.time):
                diagnostics.append(
                    warning(
                        "GC-PETAB-020",
                        f"{m.observable}: steady-state (time inf) measurements are not "
                        "time-stamped; skipped",
                        span=span,
                    )
                )
                continue
            if known and m.observable not in known:
                diagnostics.append(
                    warning(
                        "GC-PETAB-021", f"{m.observable} is not an output of the model", span=span
                    )
                )
                continue
            time = (
                (start.astimezone(UTC) + timedelta(seconds=m.time * seconds))
                .strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                .replace(".000000Z", "Z")
            )
            raw_hash = sha256_bytes(canonical_json({"file": name, "row": m.row, **m.raw}))
            assignment = assign_tier(native, "generic", profile, signed=signed)
            record: dict[str, Any] = {
                "obs_version": "0.1",
                "record_id": record_id(raw_hash, time, m.condition),
                "time": time,
                "time_source": "declared",
                "factor": m.observable,
                "value": {"type": "continuous", "vector": [m.value]},
                "raw": {"hash": raw_hash, "magnitude": m.value},
                "trust": {
                    "tier": assignment.tier.value,
                    "signed": signed,
                    "basis": [],
                    **(
                        {"capped_from": assignment.capped_from.value}
                        if assignment.capped_from
                        else {}
                    ),
                },
                "source": m.condition,
                "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
                "connector": self.id,
            }
            problems = schema_errors("observation", record)
            if problems:
                diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
                continue
            records.append(record)
            if stream is not None and stream.append(record):
                written += 1
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        summary = {
            "records": len(records),
            "written": written,
            "observables": sorted({r["factor"] for r in records}),
            "conditions": sorted({str(r["source"]) for r in records}),
            "seconds_per_time_unit": seconds,
            "trust_profile": profile.name,
            "trust_profile_hash": profile.hash,
        }
        return OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=[
                Artifact("observations.jsonl", "application/x-ndjson", body),
                Artifact("summary.json", "application/json", pretty_json(summary)),
            ],
            data=summary,
        ).settle()

    def _measurements(self, src: Source, params: dict[str, Any]) -> list[tuple[str, Any]]:
        if src.name.lower().endswith((".yaml", ".yml")):
            files = Files(_files(params.get("files")), params.get("base_dir"))
            problem, document = read_problem(src.data, files, with_model=False)
            names = document["problems"][0]["measurement_files"]
            return [
                (str(names[0]) if len(names) == 1 else "measurements", m)
                for m in problem.measurements
            ]
        rows = read_tsv(src.data, src.name, _MEASUREMENT_COLUMNS)
        return [(src.name, m) for m in read_measurements(rows, src.name)]

    @staticmethod
    def _seconds(params: dict[str, Any]) -> float:
        unit = params.get("time_unit")
        model_cir: CIRGraph | None = params.get("model_cir")
        if unit is None and model_cir is not None:
            for key in ("petab", "sbml"):
                record = model_cir.metadata.get(key) or {}
                if record.get("seconds_per_time_unit"):
                    return float(record["seconds_per_time_unit"])
        return units.convert(1.0, str(unit or "s"), "s").value_out


def _output(
    fn: ex.Compiled,
    nominal: dict[str, float],
    environment: Callable[[Sequence[float], Sequence[float]], dict[str, float]],
) -> Callable[[Sequence[float], Sequence[float]], float]:
    """An observable as an output function of the state (parameters at their nominal values)."""
    return lambda x, u: fn({**nominal, **environment(x, u)})


def _numerically_linear(
    fn: Callable[[Sequence[float], Sequence[float]], float], x: list[float]
) -> bool:
    """No curvature along any state axis or the all-ones diagonal (second differences)."""
    base = fn(x, [])
    directions = [[1.0 if i == j else 0.0 for i in range(len(x))] for j in range(len(x))]
    directions.append([1.0] * len(x))
    for d in directions:
        step = [1e-3 * max(1.0, abs(v)) * di for v, di in zip(x, d, strict=True)]
        plus = fn([v + s for v, s in zip(x, step, strict=True)], [])
        minus = fn([v - s for v, s in zip(x, step, strict=True)], [])
        if abs(plus - 2 * base + minus) > 1e-8 * (1.0 + abs(base)):
            return False
    return True
