"""Trial tables as observation streams: the mapping ``bids.events`` and ``nwb.ingest`` share.

A *trial mapping* (``Options.params["observation_map"]``, the CLI's ``--map``)
says which columns are observations and which are actions::

    observations:
      o: {column: outcome, levels: [loss, win]}           # categorical column
      rt: {column: response_time, discretize: [0, 0.5, 1, 3], units: s}
    actions:
      u: {column: choice, levels: {left: 0, right: 1}}
    trials: {column: trial_type, values: [choice]}       # optional row selection

``levels`` is a list (index order) or a ``{value: index}`` mapping; without it a
categorical column takes the labels of the model variable with the factor's
name, then the column's declared levels (a BIDS sidecar's ``Levels``, in
order). ``discretize`` is a :mod:`gnn_connector.core.discretize` declaration
for a numeric column; a column with declared units is converted to the map's
``units`` through the unit registry, explicitly and on the record.

Every selected row is one time step. With a model (a single categorical factor
with ``A``, ``B`` and ``D``), each stream (one run) is filtered exactly from
the prior: the hidden state before the first trial is distributed as ``D``;
each trial applies its action through ``B``, then observes its outcome through
``A`` (tempered by the record's trust tier). A missing action mixes actions
uniformly; a missing outcome only propagates the belief. The stream's
log-likelihood is the sum of ``ln p(o_t | o_<t, a_<=t)``: the evidence of the
outcomes given the actions, not a likelihood of the choices themselves (that
needs a policy model, which runs in a GNN backend, not here).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Role
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.hashing import canonical_json, content_hash, sha256_bytes
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Instant
from gnn_connector.runtime.streams import record_id
from gnn_connector.trust.filter import CategoricalFilter, FilterState, SingleFactorModel
from gnn_connector.trust.tiers import TrustProfile, assign_tier

ROLES = ("observations", "actions")


class MappingError(ValueError):
    """A trial mapping that cannot be applied to a table."""


def cell_text(value: Any) -> str | None:
    """Canonical text of a cell: ``None`` stays missing, integral floats lose ``.0``."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return str(int(value)) if value.is_integer() else repr(value)
    return str(value)


@dataclass
class ColumnMap:
    factor: str
    role: str  # observations | actions
    column: str
    levels: dict[str, int] | None = None
    labels: list[str] | None = None
    strategy: Strategy | None = None
    units: str | None = None

    def declaration(self) -> dict[str, Any]:
        out: dict[str, Any] = {"column": self.column}
        if self.levels is not None:
            out["levels"] = dict(sorted(self.levels.items(), key=lambda kv: (kv[1], kv[0])))
        if self.strategy is not None:
            out["discretize"] = self.strategy.record()
        if self.units:
            out["units"] = self.units
        return out


@dataclass
class TrialMapping:
    columns: list[ColumnMap]
    selector: tuple[str, frozenset[str]] | None = None

    @property
    def hash(self) -> str:
        return content_hash(self.declaration())

    def declaration(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            role: {c.factor: c.declaration() for c in self.columns if c.role == role}
            for role in ROLES
        }
        if self.selector is not None:
            out["trials"] = {"column": self.selector[0], "values": sorted(self.selector[1])}
        return out

    def factor(self, name: str) -> ColumnMap | None:
        return next((c for c in self.columns if c.factor == name), None)


def model_labels(graph: CIRGraph | None) -> dict[str, list[str]]:
    """Variable name -> categorical labels, for observation and action variables."""
    if graph is None:
        return {}
    out: dict[str, list[str]] = {}
    for role in (Role.OBSERVATION, Role.ACTION):
        for node in graph.variables(role):
            labels = (node.get("domain") or {}).get("labels")
            if isinstance(labels, list) and labels:
                out[str(node.get("name"))] = [str(x) for x in labels]
    return out


def _levels(raw: Any, where: str) -> dict[str, int]:
    if isinstance(raw, list) and raw:
        texts = [cell_text(x) for x in raw]
        if any(t is None for t in texts) or len(set(texts)) != len(texts):
            raise MappingError(f"{where}: levels are distinct values")
        return {str(t): i for i, t in enumerate(texts)}
    if isinstance(raw, Mapping) and raw:
        out = {}
        for key, index in raw.items():
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise MappingError(f"{where}: level {key!r} needs a non-negative index")
            out[str(cell_text(key))] = index
        return out
    raise MappingError(f"{where}: levels are a non-empty list or {{value: index}} mapping")


def build_mapping(
    declaration: Any,
    columns: Sequence[str],
    *,
    labels: Mapping[str, list[str]] | None = None,
    declared_levels: Mapping[str, list[str]] | None = None,
) -> TrialMapping:
    """Resolve a mapping against a table's ``columns``; :class:`MappingError` when it cannot."""
    if not isinstance(declaration, Mapping):
        raise MappingError("observation_map: a mapping with observations and/or actions")
    unknown = sorted(set(declaration) - {*ROLES, "trials"})
    if unknown:
        raise MappingError(
            f"observation_map: unknown keys {unknown} (observations, actions, trials)"
        )
    labels = labels or {}
    declared_levels = declared_levels or {}
    out: list[ColumnMap] = []
    for role in ROLES:
        block = declaration.get(role) or {}
        if not isinstance(block, Mapping):
            raise MappingError(f"observation_map.{role}: a mapping factor -> column spec")
        for factor, spec in block.items():
            where = f"observation_map.{role}.{factor}"
            if not isinstance(spec, Mapping) or not isinstance(spec.get("column"), str):
                raise MappingError(f"{where}: needs a column")
            column = str(spec["column"])
            if column not in columns:
                raise MappingError(f"{where}: no column {column!r} (columns: {list(columns)})")
            item = ColumnMap(str(factor), role, column, units=spec.get("units"))
            if spec.get("discretize") is not None:
                if role == "actions":
                    raise MappingError(f"{where}: actions are categorical; use levels")
                try:
                    item.strategy = from_declaration(spec["discretize"])
                except DiscretizationError as exc:
                    raise MappingError(f"{where}: {exc}") from exc
            else:
                raw = spec.get("levels")
                if raw is None:
                    raw = labels.get(str(factor)) or declared_levels.get(column)
                if raw is None:
                    raise MappingError(
                        f"{where}: no levels: declare them, name a model variable "
                        f"{factor!r}, or describe the column's Levels"
                    )
                item.levels = _levels(raw, where)
                model = labels.get(str(factor))
                if model is not None:
                    item.labels = list(model)
                    high = max(item.levels.values())
                    if high >= len(model):
                        raise MappingError(
                            f"{where}: level index {high} outside the model's {len(model)} values"
                        )
            out.append(item)
    if not out:
        raise MappingError("observation_map: map at least one observation or action column")
    selector = None
    trials = declaration.get("trials")
    if trials is not None:
        if not isinstance(trials, Mapping) or not isinstance(trials.get("column"), str):
            raise MappingError("observation_map.trials: {column, values}")
        if trials["column"] not in columns:
            raise MappingError(f"observation_map.trials: no column {trials['column']!r}")
        values = trials.get("values")
        if not isinstance(values, list) or not values:
            raise MappingError("observation_map.trials.values: a non-empty list")
        selector = (str(trials["column"]), frozenset(str(cell_text(v)) for v in values))
    return TrialMapping(out, selector)


@dataclass
class Row:
    number: int  # position in the source (line or row index), for spans and hashes
    time: Instant
    values: Mapping[str, Any]


@dataclass
class Context:
    connector: str
    code: str  # diagnostic namespace, e.g. "GC-BIDS"
    profile: TrustProfile
    mapping_table: str
    native_trust: str
    signed: bool
    model: SingleFactorModel | None = None
    action_factor: str | None = None
    column_units: Mapping[str, str] = field(default_factory=dict)  # declared units per column
    registry: units.UnitRegistry = units.REGISTRY


@dataclass
class StreamResult:
    records: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    skipped: int = 0  # rows not selected as trials
    missing: dict[str, int] = field(default_factory=dict)  # n/a cells per mapped column
    conversions: list[dict[str, Any]] = field(default_factory=list)
    used: dict[str, Strategy] = field(default_factory=dict)


def _value(
    item: ColumnMap, cell: Any, ctx: Context, raw: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """(observation value, problem) for one mapped cell."""
    if item.strategy is not None:
        try:
            magnitude = float(cell)
        except (TypeError, ValueError):
            return None, f"{item.column}: {cell!r} is not a number"
        declared = ctx.column_units.get(item.column)
        raw.update(magnitude=magnitude, **({"units": declared} if declared else {}))
        if declared and item.units and declared != item.units:
            try:
                conversion = ctx.registry.convert(magnitude, declared, item.units)
            except units.UnitError as exc:
                return None, f"{item.column}: {exc}"
            magnitude = conversion.value_out
            raw["conversion"] = conversion.to_dict()
        binned = item.strategy.apply(magnitude)
        value: dict[str, Any] = {"type": "categorical", "index": binned.index}
        if binned.probabilities is not None:
            value["probabilities"] = list(binned.probabilities)
        return value, None
    text = cell_text(cell)
    levels = item.levels or {}
    if text not in levels:
        return None, f"{item.column}: value {text!r} is not one of {sorted(levels)}"
    return {"type": "categorical", "index": levels[str(text)]}, None


def ingest_stream(
    rows: Sequence[Row], stream: str, file: str, mapping: TrialMapping, ctx: Context
) -> StreamResult:
    """Records for one stream (a run), filtered exactly when ``ctx.model`` is set."""
    out = StreamResult()
    model = ctx.model
    filt = None
    if model is not None:
        filt = CategoricalFilter(model, ctx.profile.surprise_threshold_nats)
        filt.state = FilterState(0, list(model.d), 0.0)
    assignment = assign_tier(ctx.native_trust, ctx.mapping_table, ctx.profile, signed=ctx.signed)
    trust: dict[str, Any] = {"tier": assignment.tier.value, "signed": ctx.signed, "basis": []}
    if assignment.capped_from is not None:
        trust["capped_from"] = assignment.capped_from.value
    z = ctx.profile.z[assignment.tier]
    flagged: list[dict[str, Any]] = []
    unknown: list[str] = []
    step = 0
    for row in rows:
        if mapping.selector is not None:
            column, wanted = mapping.selector
            if cell_text(row.values.get(column)) not in wanted:
                out.skipped += 1
                continue
        span = Span(file=file, line=row.number)
        indices: dict[str, int] = {}
        made: dict[str, dict[str, Any]] = {}
        for item in mapping.columns:
            cell = row.values.get(item.column)
            if cell_text(cell) is None:
                out.missing[item.column] = out.missing.get(item.column, 0) + 1
                continue
            raw: dict[str, Any] = {"column": item.column}
            value, problem = _value(item, cell, ctx, raw)
            if value is None:
                unknown.append(str(cell_text(cell)))
                out.diagnostics.append(
                    warning(f"{ctx.code}-005", f"{stream} trial {step}: {problem}", span=span)
                )
                continue
            if item.strategy is not None:
                out.used[item.factor] = item.strategy
            if "conversion" in raw:
                out.conversions.append(raw["conversion"])
            indices[item.factor] = int(value["index"])
            raw_hash = sha256_bytes(
                canonical_json(
                    {"stream": stream, "row": row.number, "column": item.column, "cell": cell}
                )
            )
            raw["hash"] = raw_hash
            record: dict[str, Any] = {
                "obs_version": "0.1",
                "record_id": record_id(raw_hash, row.time.utc, stream),
                "time": row.time.utc,
                "time_source": row.time.source,
                "factor": item.factor,
                "value": value,
                "raw": raw,
                "trust": dict(trust),
                "source": stream,
                "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
                "connector": ctx.connector,
                "time_step": step,
            }
            made[item.factor] = record
        if filt is not None and model is not None:
            action = indices.get(ctx.action_factor) if ctx.action_factor else None
            if action is not None and action >= model.n_actions:
                out.diagnostics.append(
                    warning(
                        f"{ctx.code}-005",
                        f"{stream} trial {step}: action index {action} outside the model's "
                        f"{model.n_actions} actions",
                        span=span,
                    )
                )
                action = None
            if ctx.action_factor and action is None:
                out.diagnostics.append(
                    warning(
                        f"{ctx.code}-006",
                        f"{stream} trial {step}: no action; the filter mixes actions uniformly",
                        span=span,
                    )
                )
            observation = indices.get(model.observation_factor)
            if observation is not None and observation >= len(model.a):
                out.diagnostics.append(
                    warning(
                        f"{ctx.code}-005",
                        f"{stream} trial {step}: {model.observation_factor} index "
                        f"{observation} outside the model's {len(model.a)} values; not filtered",
                        span=span,
                    )
                )
                observation = None
            if observation is None:
                filt.state = FilterState(
                    filt.state.t + 1, filt.predicted(action), filt.state.log_evidence
                )
            else:
                result = filt.step(observation, z=z, action=action)
                record = made[model.observation_factor]
                record["surprise_nats"] = min(result.surprise_nats, 1e308)
                record["review_flag"] = result.review_flag
                if result.review_flag:
                    flagged.append(
                        {
                            "trial": step,
                            "value": model.observation_labels[observation],
                            "surprise_nats": round(min(result.surprise_nats, 1e308), 6),
                        }
                    )
        for record in made.values():
            problems = schema_errors("observation", record)
            if problems:
                raise MappingError("; ".join(problems))  # a bug, not an input problem
            out.records.append(record)
        step += 1
    out.summary = {"stream": stream, "file": file, "trials": step, "records": len(out.records)}
    if filt is not None:
        out.summary.update(
            log_likelihood=round(filt.state.log_evidence, 9),
            flagged=flagged,
            unknown=unknown,
            conforming=not flagged and not unknown,
        )
    return out


def model_for(
    graph: CIRGraph | None, factor: str | None, mapping_factors: Sequence[str]
) -> tuple[SingleFactorModel | None, str | None]:
    """The filter model and the action factor it uses (the mapped action variable)."""
    if graph is None:
        return None, None
    model = SingleFactorModel.from_cir(graph, factor)
    actions = {str(n.get("name")) for n in graph.variables(Role.ACTION)}
    action = next((a for a in mapping_factors if a in actions), None)
    return model, action
