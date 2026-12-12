"""Emit BPL source from a ``BPLBinding`` and a policy plan (SPEC 21.4 export/lower).

Every intent, unit and grammar form comes from the audited catalog; nothing is
emitted that the catalog does not name. Facts the emitter relies on (audit,
``docs/bpl_audit.md``):

* ``bplc`` lowers only ``transfer``/``stamp``/``cherrypick``/``serial_dilute``
  (aspirate + dispense) and ``wait`` to simulated primitives; every other call
  intent becomes a ``human_step`` the simulator runs as a no-op;
* the lowering reads a transfer volume's number and ignores its unit, so a
  volume is always written in the unit the catalog lists as honoured (``uL``),
  converted explicitly and logged; ``wait`` honours only ``s``, ``min`` and ``h``;
* ``if``/``for``/``while`` are dropped by the lowering, so a plan is written as a
  straight-line protocol (policies are sequences of actions anyway).

Each policy step goes through the intent algebra (:mod:`gnn_connector.core.intents`,
BPL adapter :mod:`.intents`): a BPL call reads as an algebra step and lowers
back to the same call, so the algebra is the one path to BPL text.

Constraint violations (unit dimension mismatch, out-of-bounds values, overfill,
units BPL cannot express) are refusals; malformed bindings or plans are failures.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.connectors.bpl.binding import BPLBinding
from gnn_connector.connectors.bpl.catalog import BplCatalog
from gnn_connector.connectors.bpl.intents import BplAdapter, from_bpl
from gnn_connector.core.admission import Compliance
from gnn_connector.core.diagnostics import Diagnostic, Severity, error, info, warning

IDENT = re.compile(r"^[a-z_][a-zA-Z0-9_]*$")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
WELL = re.compile(r"^[A-Za-z]+[0-9]+$")
LOCATION = re.compile(r"^(?P<labware>[A-Za-z_][A-Za-z0-9_]*):(?P<well>[A-Za-z]+[0-9]+)$")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
REFUSAL_CODES = frozenset({"GC-BPL-011", "GC-BPL-012", "GC-BPL-014", "GC-BPL-015"})
CONTEXT_NAMES = {Compliance.RESEARCH: "Research", Compliance.GLP: "GLP", Compliance.GMP: "GMP"}
LABWARE_ORDER = ("footprint", "well_count", "well_volume", "category", "barcode", "set_identifier")
INDENT = "  "


class EmitError(Exception):
    def __init__(self, diagnostic: Diagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


def _fail(code: str, message: str, hint: str | None = None) -> EmitError:
    return EmitError(error(code, message, repair_hint=hint, origin="adapter"))


@dataclass
class Emission:
    text: str | None
    target: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    conversions: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return any(
            d.code in REFUSAL_CODES and d.severity is Severity.ERROR for d in self.diagnostics
        )

    @property
    def has_errors(self) -> bool:
        return any(d.severity is Severity.ERROR for d in self.diagnostics)


def number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail("GC-BPL-016", f"{value!r} is not a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise _fail("GC-BPL-016", f"{value!r} is not a finite number")
    if value < 0:
        return "-" + number(-value)
    if isinstance(value, int) or (value.is_integer() and value < 1e15):
        return str(int(value))
    return repr(float(value))


def string_literal(text: str) -> str:
    if CONTROL.search(text):
        raise _fail("GC-BPL-016", f"string {text!r} contains control characters")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def comment(text: str) -> str:
    return "// " + CONTROL.sub(" ", text).strip()


def protocol_name(model_name: str, reserved: frozenset[str]) -> str:
    words = re.findall(r"[A-Za-z0-9]+", model_name)
    name = "".join(w[:1].upper() + w[1:] for w in words) or "GnnPolicy"
    if not name[0].isalpha():
        name = "Protocol" + name
    return name + "Protocol" if name in reserved else name


class Emitter:
    def __init__(
        self,
        binding: BPLBinding,
        catalog: BplCatalog,
        *,
        model_name: str,
        header: list[str],
    ) -> None:
        self.binding = binding
        self.catalog = catalog
        self.model_name = model_name
        self.header = header
        self.target = catalog.target_for_backend(binding.target_backend) or "simulation"
        self.units = catalog.unit_registry  # core registry + the catalog's BPL aliases
        self.adapter = BplAdapter(catalog, self)  # policy steps lower through the intent algebra
        self.diagnostics: list[Diagnostic] = []
        self.conversions: list[dict[str, Any]] = []
        self.capacity_ul: dict[str, float] = {}
        self.dispensed_ul: dict[str, float] = {}
        self._warned_unsimulated: set[str] = set()

    # -------------------------------------------------------------- values
    def identifier_or_string(self, value: str) -> str:
        if IDENT.match(value) and value not in self.catalog.reserved_words:
            return value
        return string_literal(value)

    def name(self, value: Any, where: str) -> str:
        if not isinstance(value, str) or not NAME.match(value):
            raise _fail("GC-BPL-017", f"{where}: {value!r} is not a BPL name")
        if value in self.catalog.reserved_words:
            raise _fail("GC-BPL-017", f"{where}: {value!r} is a BPL reserved word")
        return value

    def value(self, raw: Any, where: str) -> str:
        if isinstance(raw, bool):
            return "true" if raw else "false"
        if isinstance(raw, (int, float)):
            return number(raw)
        if isinstance(raw, str):
            return self.identifier_or_string(raw)
        if isinstance(raw, list):
            return "[" + ", ".join(self.value(item, where) for item in raw) + "]"
        if isinstance(raw, dict) and "value" in raw:
            return self.quantity(raw, {}, where)[0]
        if isinstance(raw, dict) and set(raw) == {"text"} and isinstance(raw["text"], str):
            return string_literal(raw["text"])
        raise _fail("GC-BPL-016", f"{where}: cannot write {raw!r} as a BPL value")

    def quantity(
        self, raw: dict[str, Any], spec: dict[str, Any], where: str
    ) -> tuple[str, float, str]:
        """``(text, value, gnn-connector unit)`` for ``{value, unit | binding}``."""
        value = raw.get("value")
        unit = raw.get("unit")
        bounds = None
        if raw.get("binding") is not None:
            bound = self.binding.unit_bindings.get(str(raw["binding"]))
            if bound is None:
                raise _fail("GC-BPL-016", f"{where}: no unit binding {raw['binding']!r}")
            if unit is not None and unit != bound.get("unit"):
                raise _fail(
                    "GC-BPL-011",
                    f"{where}: unit {unit!r} differs from binding {raw['binding']} "
                    f"({bound.get('unit')!r})",
                )
            unit, bounds = bound.get("unit"), bound.get("bounds")
        if unit is None:
            raise _fail("GC-BPL-016", f"{where}: a quantity needs a unit or a unit binding")
        number(value)  # refuses non-numbers and non-finite values
        numeric = float(value) if isinstance(value, (int, float)) else math.nan
        if not self.units.is_known(str(unit)):
            raise _fail("GC-BPL-014", f"{where}: unknown unit {unit!r}")
        symbol = self.catalog.bpl_unit_for(str(unit))
        if symbol is None:
            raise _fail(
                "GC-BPL-014",
                f"{where}: unit {unit!r} has no BPL equivalent in catalog {self.catalog.version}",
                "use a unit listed under units in the audited catalog",
            )
        entry = self.catalog.unit(symbol) or {}
        expected = spec.get("dimension")
        if expected is not None and entry.get("dimension") != expected:
            raise _fail(
                "GC-BPL-011",
                f"{where}: unit {unit!r} measures {entry.get('dimension')}, BPL expects {expected}",
            )
        if bounds is not None and not float(bounds[0]) <= numeric <= float(bounds[1]):
            raise _fail(
                "GC-BPL-012",
                f"{where}: {numeric:g} {unit} outside bounds [{bounds[0]}, {bounds[1]}] "
                f"of unit binding {raw.get('binding')}",
            )
        honoured = list(spec.get("honoured_units") or [])
        if honoured and symbol not in honoured:
            target_symbol = honoured[0]
            target_unit = (self.catalog.unit(target_symbol) or {}).get("gc_unit")
            if target_unit is None:
                raise _fail("GC-BPL-014", f"{where}: catalog unit {target_symbol!r} is unmapped")
            conversion = self.units.convert(numeric, str(unit), str(target_unit))
            self.conversions.append({"where": where, **conversion.to_dict()})
            self.diagnostics.append(
                info(
                    "GC-BPL-022",
                    f"{where}: {numeric:g} {unit} written as {conversion.value_out:g} "
                    f"{target_symbol}; bplc honours only {honoured} here",
                    origin="adapter",
                )
            )
            # 12 significant digits drop float noise (0.02 mL -> 20 uL, not 20.000000000000004)
            # far inside the GC-FID-011 tolerance; the record above keeps the exact value.
            numeric = float(f"{conversion.value_out:.12g}")
            unit, symbol = str(target_unit), target_symbol
        return f"{number(numeric)} {symbol}", numeric, str(unit)

    def location(self, raw: Any, where: str) -> str:
        if isinstance(raw, list) and raw:
            return "[" + ", ".join(self.location(item, where) for item in raw) + "]"
        if not isinstance(raw, str) or not raw.strip():
            raise _fail("GC-BPL-016", f"{where}: a location is a name or 'labware:well'")
        if LOCATION.match(raw):
            return string_literal(raw)
        return self.identifier_or_string(raw)

    # ---------------------------------------------------------- statements
    def call(self, intent: str, params: dict[str, Any], where: str) -> str:
        entry = self.catalog.intent(intent)
        if entry is None:
            raise _fail(
                "GC-BPL-010",
                f"{where}: {intent!r} is not an intent of the audited catalog "
                f"{self.catalog.version}",
                "use one of: " + ", ".join(self.catalog.intent_names),
            )
        specs: dict[str, Any] = entry.get("params") or {}
        missing = [p for p, s in specs.items() if s.get("required") and p not in params]
        if missing:
            raise _fail("GC-BPL-016", f"{where}: {intent} needs {', '.join(missing)}")
        unsimulated = self.target == "simulation" and not entry.get("simulated")
        if unsimulated and intent not in self._warned_unsimulated:
            self._warned_unsimulated.add(intent)
            self.diagnostics.append(
                warning(
                    "GC-BPL-021",
                    f"bplc lowers {intent} to {', '.join(entry.get('lowers_to') or [])}; "
                    "the simulation target runs it as a no-op",
                    origin="adapter",
                )
            )
        if entry.get("form") == "statement":
            return self.statement(intent, params, specs, where)
        args = []
        volume_ul = None
        for key, raw in params.items():
            if not isinstance(key, str) or not IDENT.match(key):
                raise _fail("GC-BPL-016", f"{where}: argument name {key!r} is not a BPL identifier")
            spec = specs.get(key) or {}
            kind = spec.get("kind")
            if kind == "location":
                text = self.location(raw, f"{where}.{key}")
            elif kind == "quantity" or (isinstance(raw, dict) and "value" in raw):
                if not isinstance(raw, dict):
                    raise _fail("GC-BPL-016", f"{where}.{key}: expected {{value, unit|binding}}")
                text, amount, unit = self.quantity(raw, spec, f"{where}.{key}")
                if key == "volume" and self.units.compatible(unit, "uL"):
                    volume_ul = self.units.convert(amount, unit, "uL").value_out
            else:
                text = self.value(raw, f"{where}.{key}")
            args.append(f"{key}: {text}")
        if entry.get("lowers_to") and "dispense" in entry["lowers_to"] and volume_ul is not None:
            self.track_fill(params.get("to"), volume_ul, where)
        return f"{intent}({', '.join(args)})"

    def statement(
        self, intent: str, params: dict[str, Any], specs: dict[str, Any], where: str
    ) -> str:
        volume, _, _ = self.quantity(
            _as_quantity(params.get("volume"), where), specs["volume"], f"{where}.volume"
        )
        if intent == "stamp":
            src = self.name(params.get("from"), f"{where}.from")
            dst = self.name(params.get("to"), f"{where}.to")
            return f"stamp(from: {src}, to: {dst}, volume: {volume})"
        if intent == "cherrypick":
            src = self.name(params.get("from"), f"{where}.from")
            dst = self.name(params.get("to"), f"{where}.to")
            sw = self.wells(params.get("from_wells"), f"{where}.from_wells")
            dw = self.wells(params.get("to_wells"), f"{where}.to_wells")
            return f"cherrypick(from: {src}[{sw}], to: {dst}[{dw}], volume: {volume})"
        source = self.name(params.get("source"), f"{where}.source")
        dests = params.get("destinations")
        if not isinstance(dests, list) or not dests:
            raise _fail("GC-BPL-016", f"{where}.destinations: a non-empty list of labware")
        names = ", ".join(self.name(d, f"{where}.destinations") for d in dests)
        steps = params.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise _fail("GC-BPL-016", f"{where}.steps: an integer")
        return (
            f"serial_dilute(source: {source}, destinations: [{names}], volume: {volume}, "
            f"steps: {steps})"
        )

    def wells(self, raw: Any, where: str) -> str:
        if (
            not isinstance(raw, list)
            or not raw
            or not all(isinstance(w, str) and WELL.match(w) for w in raw)
        ):
            raise _fail("GC-BPL-016", f"{where}: a non-empty list of wells such as A1")
        return ", ".join(raw)

    def track_fill(self, destination: Any, volume_ul: float, where: str) -> None:
        targets = destination if isinstance(destination, list) else [destination]
        for target in targets:
            match = LOCATION.match(target) if isinstance(target, str) else None
            if match is None or match["labware"] not in self.capacity_ul:
                continue
            key = f"{match['labware']}:{match['well']}"
            self.dispensed_ul[key] = self.dispensed_ul.get(key, 0.0) + volume_ul
            capacity = self.capacity_ul[match["labware"]]
            if self.dispensed_ul[key] > capacity:
                raise _fail(
                    "GC-BPL-015",
                    f"{where}: overfill: {self.dispensed_ul[key]:g} uL dispensed into {key}, "
                    f"declared well_volume {capacity:g} uL",
                    "shorten the plan or lower the volumes",
                )

    # -------------------------------------------------------- declarations
    def declarations(self) -> list[str]:
        lines: list[str] = []
        decls = self.binding.declarations
        for number_, item in enumerate(decls.get("labware", [])):
            where = f"declarations.labware[{number_}]"
            name = self.name(item.get("name"), where)
            lines.append(f"labware {name} {{")
            keys = [k for k in LABWARE_ORDER if k in item]
            keys += [k for k in item if k not in LABWARE_ORDER and k != "name"]
            for key in keys:
                lines.append(INDENT + f"{key}: {self.labware_field(name, key, item[key], where)}")
            lines += ["}", ""]
        for number_, item in enumerate(decls.get("reagents", [])):
            where = f"declarations.reagents[{number_}]"
            name = self.name(item.get("name"), where)
            lines.append(f"reagent {name} {{")
            for key, raw in item.items():
                if key == "name":
                    continue
                if key == "physical_form":
                    text = self.enum("PHYSICAL_FORM", raw, f"{where}.{key}")
                elif key == "MW":
                    text = self.quantity(_as_quantity(raw, where), {}, f"{where}.MW")[0]
                else:
                    text = self.field_value(key, raw, where)
                lines.append(INDENT + f"{key}: {text}")
            lines += ["}", ""]
        return lines

    def labware_field(self, name: str, key: str, raw: Any, where: str) -> str:
        if key == "footprint":
            return self.enum("FOOTPRINT", raw, f"{where}.{key}")
        if key == "category":
            return self.enum("LABWARE_CATEGORY", raw, f"{where}.{key}")
        if key == "well_count":
            if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
                raise _fail("GC-BPL-017", f"{where}.well_count: a positive integer")
            return str(raw)
        if key == "well_volume":
            spec = {"dimension": "VOLUME"}
            text, amount, unit = self.quantity(_as_quantity(raw, where), spec, f"{where}.{key}")
            self.capacity_ul[name] = self.units.convert(amount, unit, "uL").value_out
            return text
        if key in ("barcode", "set_identifier"):
            if not isinstance(raw, str):
                raise _fail("GC-BPL-017", f"{where}.{key}: a string")
            return string_literal(raw)
        return self.field_value(key, raw, where)

    def field_value(self, key: str, raw: Any, where: str) -> str:
        if not IDENT.match(key):
            raise _fail("GC-BPL-017", f"{where}: field {key!r} is not a BPL identifier")
        return self.value(raw, f"{where}.{key}")

    def enum(self, name: str, raw: Any, where: str) -> str:
        allowed = self.catalog.enum(name)
        if raw not in allowed:
            raise _fail("GC-BPL-017", f"{where}: {raw!r} is not one of {allowed}")
        return str(raw)

    # ------------------------------------------------------------- program
    def emit(self, plan: list[int] | None) -> Emission:
        emission = Emission(None, self.target)
        try:
            declarations = self.declarations()  # first: well volumes bound the fill checks
            body, steps = self.body(plan)
        except EmitError as exc:
            emission.diagnostics = [*self.diagnostics, exc.diagnostic]
            emission.conversions = self.conversions
            return emission
        context = CONTEXT_NAMES[Compliance.parse(self.binding.compliance)]
        name = protocol_name(self.model_name, self.catalog.reserved_words)
        lines = [comment(h) for h in self.header] + [""] + declarations
        lines += [f"@context({context})", f"protocol {name} {{", *body, "}"]
        if plan is None:
            self.diagnostics.append(
                warning(
                    "GC-BPL-020",
                    "no policy plan: wrote the declaration skeleton with an empty protocol; "
                    "it passes the parse and semantic gates, and the plan gate reports PLAN_EMPTY",
                    repair_hint='pass params {"plan": [action indices]}',
                    origin="adapter",
                )
            )
        emission.text = "\n".join(lines) + "\n"
        emission.diagnostics = self.diagnostics
        emission.conversions = self.conversions
        emission.steps = steps
        return emission

    def body(self, plan: list[int] | None) -> tuple[list[str], list[dict[str, Any]]]:
        if plan is None:
            return [], []
        mapping = self.binding.action_steps()
        lines: list[str] = []
        steps: list[dict[str, Any]] = []
        for t, action in enumerate(plan):
            if action not in mapping:
                raise _fail(
                    "GC-BPL-013",
                    f"plan step {t}: action {action} has no entry in action_intent_map",
                    "map every action the policy can choose",
                )
            label = self.binding.action_label(action)
            lines.append(
                INDENT + comment(f"gnn t={t} action={action}" + (f" ({label})" if label else ""))
            )
            for k, call in enumerate(mapping[action]):
                where = f"t={t} action={action} step={k}"
                step = from_bpl(call)
                statement = self.call(*self.adapter.call_for(step, where), where)
                lines.append(INDENT + statement)
                steps.append(
                    {
                        "t": t,
                        "action": action,
                        "intent": call["intent"],
                        "op": step.op,
                        "bpl": statement,
                    }
                )
        return lines, steps


def _as_quantity(raw: Any, where: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or "value" not in raw:
        raise _fail("GC-BPL-016", f"{where}: expected a quantity {{value, unit|binding}}")
    return raw


def parse_plan(raw: Any) -> list[int]:
    """A policy plan is a list of action indices (ints >= 0)."""
    if not isinstance(raw, list) or not all(
        isinstance(a, int) and not isinstance(a, bool) and a >= 0 for a in raw
    ):
        raise _fail("GC-BPL-018", f"plan must be a list of action indices, got {raw!r}")
    return list(raw)
