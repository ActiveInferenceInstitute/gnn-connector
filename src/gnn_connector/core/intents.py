"""Intent algebra for laboratory and workflow targets (SPEC 24.1, issue #24).

A target-neutral plan language: eight operations with typed parameters and
declared effects. Plans are written once and lowered to each target by an
:class:`Adapter`, which declares the operations it cannot express; lowering an
undeclared or unsupported operation is a loss item, never a silent drop.

The operations were derived from the audited BPL catalog (the only audited lab
target): BPL's transfer-like intents (``transfer``, ``stamp``, ``cherrypick``,
``serial_dilute``) are ``transfer`` variants, ``read_*`` and ``weigh`` are
``measure`` modalities, and ``mix``, ``incubate`` and ``wait`` keep their names;
``branch``, ``loop`` and ``parallel`` are the control forms. Target intents
outside the algebra stay ``native`` steps bound to their target.

Adapters:

* ``bpl`` (:mod:`gnn_connector.connectors.bpl.intents`): BPL call text through
  the audited catalog; ``bpl.protocol`` export lowers every policy step through
  it, byte-identically to before;
* ``text``: a numbered, human-readable protocol (GNN-Connector's own rendering,
  not any upstream syntax), which expresses every operation.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.loss import LossItem, LossSeverity

ALGEBRA_VERSION = "1"
CONTROL = ("branch", "loop", "parallel")
NATIVE = "native"


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # location | locations | wells | quantity | integer | enum | text | plan | plans
    required: bool = False
    dimension: str | None = None  # quantity: a core.units dimension name
    values: tuple[str, ...] = ()  # enum


@dataclass(frozen=True)
class OpSpec:
    name: str
    params: tuple[ParamSpec, ...]
    effects: tuple[str, ...]
    summary: str

    def param(self, name: str) -> ParamSpec | None:
        return next((p for p in self.params if p.name == name), None)


def _p(name: str, kind: str, required: bool = False, **kw: Any) -> ParamSpec:
    return ParamSpec(name, kind, required, **kw)


ALGEBRA: dict[str, OpSpec] = {
    spec.name: spec
    for spec in (
        OpSpec(
            "transfer",
            (
                _p("source", "location", True),
                _p("destination", "locations", True),
                _p("volume", "quantity", True, dimension="volume"),
                _p("source_wells", "wells"),
                _p("destination_wells", "wells"),
                _p("steps", "integer"),
            ),
            ("volume_moved",),
            "move a volume of liquid; variants: plate (stamp), wells (cherry-pick), "
            "serial_dilution",
        ),
        OpSpec(
            "mix",
            (
                _p("target", "location", True),
                _p("volume", "quantity", dimension="volume"),
                _p("cycles", "integer"),
            ),
            ("mixed",),
            "homogenize a container's contents",
        ),
        OpSpec(
            "incubate",
            (
                _p("target", "location", True),
                _p("temperature", "quantity", dimension="temperature"),
                _p("duration", "quantity", dimension="time"),
            ),
            ("temperature_held", "time_passes"),
            "hold a container at a temperature for a duration",
        ),
        OpSpec(
            "measure",
            (
                _p("target", "location", True),
                _p("modality", "enum", True, values=("absorbance", "fluorescence", "mass")),
            ),
            ("observation",),
            "read a container; the reading is an observation",
        ),
        OpSpec(
            "wait",
            (_p("duration", "quantity", dimension="time"),),
            ("time_passes",),
            "let time pass",
        ),
        OpSpec(
            "branch",
            (_p("condition", "text", True), _p("then", "plan", True), _p("else", "plan")),
            ("control",),
            "run one of two plans on a condition",
        ),
        OpSpec(
            "loop",
            (_p("count", "integer", True), _p("body", "plan", True)),
            ("control",),
            "run a plan a number of times",
        ),
        OpSpec(
            "parallel",
            (_p("branches", "plans", True),),
            ("control",),
            "run plans concurrently",
        ),
    )
}
OPS = tuple(ALGEBRA)


class IntentError(ValueError):
    def __init__(self, diagnostic: Diagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


@dataclass(frozen=True)
class Arg:
    """One argument, in source order. ``typed`` arguments use algebra names; others keep
    the target's (``native``) name and travel only to the target they came from."""

    name: str
    value: Any
    typed: bool = True
    native_name: Any = None  # the name the source target used
    implied: bool = False  # implied by the target intent (BPL read_fluorescence: modality)


@dataclass
class Step:
    op: str
    args: list[Arg] = field(default_factory=list)
    variant: str | None = None
    origin: tuple[str, str] | None = None  # (target, intent) the step was read from

    def get(self, name: str, default: Any = None) -> Any:
        return next((a.value for a in self.args if a.typed and a.name == name), default)

    @property
    def native(self) -> bool:
        return self.op == NATIVE

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op}
        if self.variant:
            out["variant"] = self.variant
        if self.origin:
            out["origin"] = {"target": self.origin[0], "intent": self.origin[1]}
        for arg in self.args:
            if arg.implied:
                continue
            value = arg.value
            if isinstance(value, Plan):
                value = value.to_list()
            elif isinstance(value, list) and value and all(isinstance(v, Plan) for v in value):
                value = [v.to_list() for v in value]
            key = (
                arg.name
                if arg.typed
                else f"{self.origin[0] if self.origin else 'native'}:{arg.name}"
            )
            out[key] = value
        return out


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)

    @classmethod
    def from_list(cls, items: Iterable[Mapping[str, Any]]) -> Plan:
        """``[{op, variant?, <param>: value, ...}]``; ``plan``/``plans`` params nest."""
        steps = []
        for number, item in enumerate(items):
            if not isinstance(item, Mapping) or not isinstance(item.get("op"), str):
                raise IntentError(error("GC-INTENT-001", f"step {number}: needs an op name"))
            op = str(item["op"])
            spec = ALGEBRA.get(op)
            if spec is None:
                raise IntentError(
                    error(
                        "GC-INTENT-001",
                        f"step {number}: unknown op {op!r}",
                        repair_hint="use one of: " + ", ".join(OPS),
                    )
                )
            args = []
            for key, value in item.items():
                if key in ("op", "variant"):
                    continue
                param = spec.param(str(key))
                if param is None:
                    raise IntentError(
                        error("GC-INTENT-003", f"step {number}: {op} has no parameter {key!r}")
                    )
                if param.kind == "plan":
                    value = cls.from_list(value)
                elif param.kind == "plans":
                    value = [cls.from_list(v) for v in value]
                args.append(Arg(str(key), value))
            variant = item.get("variant")
            steps.append(Step(op, args, None if variant is None else str(variant)))
        return cls(steps)

    def to_list(self) -> list[dict[str, Any]]:
        return [step.to_dict() for step in self.steps]

    def walk(self) -> Iterable[Step]:
        for step in self.steps:
            yield step
            for arg in step.args:
                nested = arg.value if isinstance(arg.value, list) else [arg.value]
                for plan in nested:
                    if isinstance(plan, Plan):
                        yield from plan.walk()


# ------------------------------------------------------------------- checking
def _quantity_unit(value: Any) -> str | None:
    if isinstance(value, Mapping) and "value" in value and isinstance(value.get("unit"), str):
        return str(value["unit"])
    return None


def check(plan: Plan, registry: units.UnitRegistry | None = None) -> list[Diagnostic]:
    """Typed parameters: required ones present, quantities of the declared dimension."""
    out: list[Diagnostic] = []
    for number, step in enumerate(plan.walk()):
        spec = ALGEBRA.get(step.op)
        if spec is None:
            continue  # native steps are the target's business
        given = {a.name for a in step.args if a.typed}
        for param in spec.params:
            where = f"step {number} ({step.op}).{param.name}"
            if param.required and param.name not in given:
                out.append(error("GC-INTENT-002", f"{where}: required"))
                continue
            value = step.get(param.name)
            if value is None:
                continue
            if param.kind == "quantity":
                unit = _quantity_unit(value)
                if unit is None:
                    if not (isinstance(value, Mapping) and value.get("binding")):
                        out.append(error("GC-INTENT-003", f"{where}: a quantity {{value, unit}}"))
                    continue
                out.extend(
                    (registry or units.REGISTRY).check(
                        units.UnitRequirement(where, unit, param.dimension)
                    )
                )
            elif param.kind == "integer" and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                out.append(error("GC-INTENT-003", f"{where}: an integer"))
            elif param.kind == "enum" and value not in param.values:
                out.append(error("GC-INTENT-003", f"{where}: one of {list(param.values)}"))
    return out


def effects(plan: Plan) -> list[dict[str, Any]]:
    """The declared effects of every step, with the arguments they concern."""
    out: list[dict[str, Any]] = []
    for step in plan.walk():
        spec = ALGEBRA.get(step.op)
        for kind in spec.effects if spec else ("native",):
            record: dict[str, Any] = {"effect": kind, "op": step.op}
            if kind == "volume_moved":
                record |= {
                    "from": step.get("source"),
                    "to": step.get("destination"),
                    "volume": step.get("volume"),
                }
            elif kind in ("time_passes",):
                record["duration"] = step.get("duration")
            elif kind == "temperature_held":
                record["temperature"] = step.get("temperature")
            elif kind in ("observation", "mixed"):
                record["target"] = step.get("target")
                if step.get("modality"):
                    record["modality"] = step.get("modality")
            elif kind == "native" and step.origin:
                record["target"], record["intent"] = step.origin
            out.append(record)
    return out


# ------------------------------------------------------------------- lowering
@dataclass
class Lowering:
    target: str
    statements: list[str] = field(default_factory=list)
    loss: list[LossItem] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity is LossSeverity.ERROR for i in self.loss) and not any(
            d.severity.value == "error" for d in self.diagnostics
        )


def unsupported(target: str, op: str, where: str, why: str) -> LossItem:
    return LossItem(
        "LOSS-INTENT-UNSUPPORTED",
        LossSeverity.ERROR,
        f"{where}: {target} cannot express {op}: {why}",
        scope=where,
    )


class Adapter:
    """A lowering target. ``supported`` and ``unsupported`` partition :data:`OPS`."""

    target = ""
    supported: frozenset[str] = frozenset()
    unsupported: Mapping[str, str] = {}  # op -> why the target cannot express it

    def declared(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "algebra": ALGEBRA_VERSION,
            "supported": sorted(self.supported),
            "unsupported": dict(sorted(self.unsupported.items())),
        }

    def lower(self, plan: Plan) -> Lowering:
        lowering = Lowering(self.target)
        self.lower_into(plan, lowering, "")
        return lowering

    def lower_into(self, plan: Plan, lowering: Lowering, prefix: str) -> None:
        for number, step in enumerate(plan.steps):
            where = f"{prefix}{number}"
            if step.op in self.unsupported:
                lowering.loss.append(
                    unsupported(self.target, step.op, where, self.unsupported[step.op])
                )
            elif step.op not in self.supported and not step.native:
                lowering.loss.append(
                    unsupported(self.target, step.op, where, "not declared by the adapter")
                )
            else:
                self.lower_step(step, lowering, where)

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        raise NotImplementedError


def _quantity_text(value: Any) -> str:
    if isinstance(value, Mapping) and "value" in value:
        unit = value.get("unit") or f"<{value.get('binding')}>"
        return f"{value['value']} {unit}"
    return str(value)


def _location_text(value: Any) -> str:
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


class TextAdapter(Adapter):
    """A numbered, human-readable protocol; expresses every operation."""

    target = "text"
    supported = frozenset(OPS)
    unsupported: Mapping[str, str] = {}

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        indent = "  " * where.count(".")
        label = f"{indent}{where}."
        get = step.get
        if step.native:
            target, intent = step.origin or ("unknown", "?")
            args = ", ".join(f"{a.name}={_quantity_text(a.value)}" for a in step.args)
            lowering.statements.append(f"{label} [{target} {intent}] {args}".rstrip())
            lowering.loss.append(
                LossItem(
                    "LOSS-INTENT-NATIVE",
                    LossSeverity.WARN,
                    f"{where}: {target} intent {intent} is not in the algebra; written as a note",
                    scope=where,
                )
            )
            return
        if step.op == "transfer":
            text = (
                f"Transfer {_quantity_text(get('volume'))} from "
                f"{_location_text(get('source'))} to {_location_text(get('destination'))}"
            )
            if step.variant:
                text += f" ({step.variant.replace('_', ' ')})"
        elif step.op == "mix":
            text = f"Mix {_location_text(get('target'))}"
            if get("cycles") is not None:
                text += f", {get('cycles')} cycles"
        elif step.op == "incubate":
            text = f"Incubate {_location_text(get('target'))}"
            if get("temperature") is not None:
                text += f" at {_quantity_text(get('temperature'))}"
            if get("duration") is not None:
                text += f" for {_quantity_text(get('duration'))}"
        elif step.op == "measure":
            text = f"Measure {get('modality')} of {_location_text(get('target'))}"
        elif step.op == "wait":
            duration = get("duration")
            text = "Wait" if duration is None else f"Wait {_quantity_text(duration)}"
        elif step.op == "branch":
            lowering.statements.append(f"{label} If {get('condition')}:")
            self.lower_into(get("then"), lowering, f"{where}.")
            if get("else") is not None:
                lowering.statements.append(f"{label} Otherwise:")
                self.lower_into(get("else"), lowering, f"{where}.")
            return
        elif step.op == "loop":
            lowering.statements.append(f"{label} Repeat {get('count')} times:")
            self.lower_into(get("body"), lowering, f"{where}.")
            return
        else:  # parallel
            lowering.statements.append(f"{label} In parallel:")
            for branch_number, branch in enumerate(get("branches") or []):
                self.lower_into(branch, lowering, f"{where}.{branch_number}.")
            return
        dropped = [a.native_name for a in step.args if not a.typed]
        if dropped:
            lowering.loss.append(
                LossItem(
                    "LOSS-INTENT-NATIVE-PARAM",
                    LossSeverity.WARN,
                    f"{where}: target-specific argument(s) {dropped} not written",
                    scope=where,
                )
            )
        lowering.statements.append(f"{label} {text}")


AdapterFactory = Callable[[], Adapter]
ADAPTERS: dict[str, str | AdapterFactory] = {
    "text": TextAdapter,
    "bpl": "gnn_connector.connectors.bpl.intents:bpl_adapter",
    "autoprotocol": "gnn_connector.connectors.autoprotocol:autoprotocol_adapter",
    "labop": "gnn_connector.connectors.labop_protocol:labop_adapter",
    "opentrons": "gnn_connector.connectors.opentrons_sim:opentrons_adapter",
    "pylabrobot": "gnn_connector.connectors.pylabrobot_sim:pylabrobot_adapter",
}


def adapter(target: str) -> Adapter:
    factory = ADAPTERS.get(target)
    if factory is None:
        raise IntentError(
            error(
                "GC-INTENT-004",
                f"no intent adapter for target {target!r}; known: {sorted(ADAPTERS)}",
            )
        )
    if isinstance(factory, str):
        module, name = factory.split(":")
        factory = getattr(importlib.import_module(module), name)
        ADAPTERS[target] = factory
    built: Adapter = factory()
    return built


def lower(plan: Plan | Sequence[Mapping[str, Any]], target: str | Adapter) -> Lowering:
    """Check ``plan`` against the algebra, then lower it through ``target``'s adapter."""
    plan = plan if isinstance(plan, Plan) else Plan.from_list(plan)
    chosen = adapter(target) if isinstance(target, str) else target
    problems = check(plan)
    if any(d.severity.value == "error" for d in problems):
        return Lowering(chosen.target, diagnostics=problems)
    lowering = chosen.lower(plan)
    lowering.diagnostics[:0] = problems
    return lowering
