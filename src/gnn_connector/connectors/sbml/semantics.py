"""SBML Level 3 core semantics -> :class:`..sysbio.ode.OdeModel`.

States are what changes in time: species changed by reactions (their
*amounts*, so ``d amount / dt = sum(stoichiometry * rate * conversion factor)``
holds even when a compartment size changes), and species, compartments and
parameters with a rate rule (the value the rule's variable denotes). A
species symbol in math denotes its concentration (amount / compartment size)
unless ``hasOnlySubstanceUnits`` is true or its compartment has zero spatial
dimensions. Assignment rules and reaction ids (a reaction id in math denotes
its rate) are derived values, evaluated in dependency order. Initial
assignments and assignment rules fix the initial state.

Units map to UCUM through :mod:`gnn_connector.core.units`; an unmappable unit
is recorded as ``None`` with ``LOSS-SBML-UNIT-UNMAPPED``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.connectors.sbml.parse import SbmlModel, UnitPart
from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import mathml
from gnn_connector.connectors.sysbio.ode import OdeModel, Quantity
from gnn_connector.core import units
from gnn_connector.core.loss import LossItem, LossSeverity

UCUM_ATOMS = {
    "ampere": "A",
    "becquerel": "Bq",
    "candela": "cd",
    "coulomb": "C",
    "dimensionless": "1",
    "farad": "F",
    "gram": "g",
    "gray": "Gy",
    "henry": "H",
    "hertz": "Hz",
    "item": "{item}",
    "joule": "J",
    "katal": "kat",
    "kelvin": "K",
    "kilogram": "kg",
    "litre": "L",
    "lumen": "lm",
    "lux": "lx",
    "metre": "m",
    "mole": "mol",
    "newton": "N",
    "ohm": "Ohm",
    "pascal": "Pa",
    "radian": "rad",
    "second": "s",
    "siemens": "S",
    "sievert": "Sv",
    "steradian": "sr",
    "tesla": "T",
    "volt": "V",
    "watt": "W",
    "weber": "Wb",
}


class SemanticsError(ValueError):
    """The model is outside the supported subset (``unsupported``) or inconsistent."""

    def __init__(self, message: str, *, unsupported: bool = False) -> None:
        super().__init__(message)
        self.unsupported = unsupported


def _side(parts: Sequence[tuple[str, int, int, float]]) -> tuple[list[str], list[str]] | None:
    """``(atom, positive exponent, scale, multiplier)`` terms: (numeric factors, atoms)."""
    power = 0
    factor = Fraction(1)
    terms: list[str] = []
    for atom, exponent, scale, multiplier in parts:
        exact = Fraction(multiplier).limit_denominator(10**9)
        if abs(float(exact) - multiplier) > 1e-12 * abs(multiplier) or exact <= 0:
            return None
        power += scale * exponent
        factor *= exact**exponent
        if atom != "1":
            terms.append(atom if exponent == 1 else f"{atom}{exponent}")
    while factor != 1 and factor.denominator == 1 and str(factor.numerator).strip("0") == "1":
        factor /= 10  # an exact power of ten joins the scale
        power += 1
    while factor != 1 and factor.numerator == 1 and str(factor.denominator).strip("0") == "1":
        factor *= 10
        power -= 1
    if factor.denominator != 1:
        return None
    lead = ([f"10^{power}"] if power else []) + ([str(factor.numerator)] if factor != 1 else [])
    return lead, terms


def ucum(parts: Sequence[UnitPart]) -> str | None:
    """An SBML unit definition as a UCUM code; None when it has no exact UCUM spelling.

    ``(multiplier * 10^scale * kind)^exponent`` per part. Parts with negative
    exponents take negative UCUM exponents (``mol.L-1``), or form a denominator
    when they carry a factor (``second^-1`` with multiplier 60 is ``/(60.s)``).
    """
    above: list[tuple[str, int, int, float]] = []
    below: list[tuple[str, int, int, float]] = []
    for part in parts:
        atom = UCUM_ATOMS.get(part.kind)
        if atom is None or part.exponent != int(part.exponent) or part.exponent == 0:
            return None
        e = int(part.exponent)
        (above if e > 0 else below).append((atom, abs(e), part.scale, part.multiplier))
    top, bottom = _side(above), _side(below)
    if top is None or bottom is None:
        return None
    if bottom[0]:
        code = ".".join(top[0] + top[1]) or "1"
        code = f"{code}/({'.'.join(bottom[0] + bottom[1])})"
    else:
        inverse = [t[:-1] + str(-int(t[-1])) if t[-1].isdigit() else f"{t}-1" for t in bottom[1]]
        code = ".".join(top[0] + top[1] + inverse) or "1"
    try:
        units.resolve(code)
    except units.UnitError:
        return None
    return code


Environment = Callable[[Sequence[float], Sequence[float]], dict[str, float]]


@dataclass
class Built:
    ode: OdeModel
    loss: list[LossItem] = field(default_factory=list)
    units: dict[str, str | None] = field(default_factory=dict)  # unit references -> UCUM
    network: dict[str, Any] = field(default_factory=dict)
    environment: Environment | None = None  # every model symbol's value at (x, u)


class _Builder:
    def __init__(self, model: SbmlModel) -> None:
        self.m = model
        self.loss: list[LossItem] = []
        self.unit_codes: dict[str, str | None] = {}

    # ------------------------------------------------------------- units
    def unit(self, ref: str | None) -> str | None:
        if not ref:
            return None
        if ref not in self.unit_codes:
            if ref in self.m.unit_definitions:
                code = ucum(self.m.unit_definitions[ref])
            elif ref in UCUM_ATOMS:
                code = UCUM_ATOMS[ref]
            else:
                code = None
            self.unit_codes[ref] = code
            if code is None:
                self.loss.append(
                    LossItem(
                        "LOSS-SBML-UNIT-UNMAPPED",
                        LossSeverity.INFO,
                        f"unit {ref!r} has no exact UCUM code in registry {units.REGISTRY_VERSION}",
                        scope=ref,
                    )
                )
        return self.unit_codes[ref]

    def substance_unit(self, species_id: str) -> str | None:
        sp = self.m.species[species_id]
        return self.unit(sp.substance_units or self.m.units.get("substanceUnits"))

    def compartment_unit(self, compartment_id: str) -> str | None:
        c = self.m.compartments[compartment_id]
        if c.units:
            return self.unit(c.units)
        dims = c.spatial_dimensions
        key = {3.0: "volumeUnits", 2.0: "areaUnits", 1.0: "lengthUnits"}.get(dims or -1.0)
        return self.unit(self.m.units.get(key)) if key else None

    def species_unit(self, species_id: str) -> str | None:
        """The unit the species symbol denotes (concentration or amount)."""
        substance = self.substance_unit(species_id)
        sp = self.m.species[species_id]
        if not self.concentration(species_id) or substance is None:
            return substance
        size = self.compartment_unit(sp.compartment)
        return f"{substance}/({size})" if size else None

    def concentration(self, species_id: str) -> bool:
        sp = self.m.species[species_id]
        dims = self.m.compartments[sp.compartment].spatial_dimensions
        return not sp.has_only_substance_units and dims != 0.0

    # ---------------------------------------------------------------- math
    def prepare(self, expression: ex.Expr, owner: str) -> ex.Expr:
        try:
            expression = mathml.inline(expression, self.m.functions)
        except ex.ExprError as exc:
            raise SemanticsError(f"{owner}: {exc}") from None
        if "delay" in ex.operators(expression):
            self.loss.append(
                LossItem(
                    "LOSS-SBML-DELAY",
                    LossSeverity.WARN,
                    "delay(x, tau) is read as x: the linearization has no memory of past states",
                    scope=owner,
                )
            )
            expression = _undelay(expression)
        if ex.TIME in ex.symbols(expression):
            self.loss.append(
                LossItem(
                    "LOSS-SBML-TIME-DEPENDENT",
                    LossSeverity.WARN,
                    "math depends on time; the linearization freezes it at time 0",
                    scope=owner,
                )
            )
        return ex.check_bounds(expression)

    def build(self, inputs: Sequence[str], outputs: Sequence[str]) -> Built:
        m = self.m
        for prefix, uri, required in m.packages:
            if required:
                raise SemanticsError(
                    f"package {prefix} ({uri}) is required and changes the meaning of core math",
                    unsupported=True,
                )
            self.loss.append(
                LossItem(
                    "LOSS-SBML-PACKAGE",
                    LossSeverity.INFO,
                    f"package {prefix} is not read",
                    scope=uri,
                )
            )
        if any(rule.kind == "algebraic" for rule in m.rules):
            raise SemanticsError(
                "algebraic rules make the model a DAE; only explicit ODEs are linearized",
                unsupported=True,
            )
        if m.events:
            self.loss.append(
                LossItem(
                    "LOSS-SBML-EVENT",
                    LossSeverity.WARN,
                    f"{len(m.events)} event(s) are discontinuities a linearization cannot carry",
                    scope=",".join(m.events),
                )
            )
        if m.constraints:
            self.loss.append(
                LossItem(
                    "LOSS-SBML-CONSTRAINT",
                    LossSeverity.INFO,
                    f"{m.constraints} constraint(s) are validity checks, not dynamics",
                )
            )
        if m.annotated:
            self.loss.append(
                LossItem(
                    "LOSS-SBML-ANNOTATION",
                    LossSeverity.INFO,
                    "annotations and notes are not carried into the GNN model",
                    scope=",".join(sorted(set(m.annotated))),
                )
            )
        if m.unknown:
            self.loss.append(
                LossItem(
                    "LOSS-SBML-UNMAPPED-ELEMENT",
                    LossSeverity.INFO,
                    "core elements not read: " + ", ".join(sorted(set(m.unknown))),
                )
            )
        fast = [r.id for r in m.reactions if r.fast]
        if fast:
            self.loss.append(
                LossItem(
                    "LOSS-SBML-FAST-REACTION",
                    LossSeverity.WARN,
                    "fast reactions are integrated as ordinary reactions",
                    scope=",".join(fast),
                )
            )
        for definition in m.unit_definitions:  # every definition, used or not, is kept
            self.unit(definition)
        for sp in m.species.values():
            if sp.compartment not in m.compartments:
                raise SemanticsError(f"species {sp.id}: unknown compartment {sp.compartment}")

        rules = {r.variable: r for r in m.rules if r.variable}
        rate_rules = {
            v: self.prepare(r.math, f"rateRule {v}") for v, r in rules.items() if r.kind == "rate"
        }
        assigned = {
            v: self.prepare(r.math, f"assignmentRule {v}")
            for v, r in rules.items()
            if r.kind == "assignment"
        }
        laws: dict[str, ex.Expr] = {}
        for reaction in m.reactions:
            if reaction.law is None:
                raise SemanticsError(f"reaction {reaction.id} has no kinetic law", unsupported=True)
            law = ex.substitute(
                reaction.law, {k: ex.Num(v) for k, v in reaction.local_parameters.items()}
            )
            laws[reaction.id] = self.prepare(law, f"kineticLaw {reaction.id}")

        driven: list[str] = []  # species changed by reactions (state: amount)
        for reaction in m.reactions:
            for ref in reaction.reactants + reaction.products:
                found = m.species.get(ref.species)
                if found is None:
                    raise SemanticsError(f"reaction {reaction.id}: unknown species {ref.species}")
                if (
                    not found.boundary_condition
                    and not found.constant
                    and found.id not in rules
                    and found.id not in driven
                ):
                    driven.append(found.id)
        driven = [s for s in m.species if s in driven]  # document order
        ruled = [v for v in rules if rules[v].kind == "rate"]
        for variable in ruled + list(assigned):
            if not (
                variable in m.species or variable in m.compartments or variable in m.parameters
            ):
                if any(variable == ref.id for r in m.reactions for ref in r.reactants + r.products):
                    raise SemanticsError(
                        f"rule on stoichiometry {variable!r}: variable stoichiometry is not "
                        "supported",
                        unsupported=True,
                    )
                raise SemanticsError(f"rule on unknown symbol {variable!r}")

        # ordering: compartment states first (species symbols depend on sizes)
        state_ids = [v for v in ruled if v in m.compartments]
        state_ids += [v for v in ruled if v not in m.compartments] + driven
        unknown_inputs = [
            p for p in inputs if p not in m.parameters or p in rules or p in m.initial_assignments
        ]
        if unknown_inputs:
            raise SemanticsError(
                "inputs must be parameters without rules or initial assignments: "
                + ", ".join(unknown_inputs)
            )

        # --------------------------------------------------- initial values
        stoich: dict[str, float] = {}
        for reaction in m.reactions:
            for ref in reaction.reactants + reaction.products:
                if ref.stoichiometry is None and not (ref.id and ref.id in m.initial_assignments):
                    self.loss.append(
                        LossItem(
                            "LOSS-SBML-STOICHIOMETRY-DEFAULTED",
                            LossSeverity.WARN,
                            "speciesReference without stoichiometry is read as 1",
                            scope=f"{reaction.id}:{ref.species}",
                        )
                    )
                if ref.id:
                    stoich[ref.id] = 1.0 if ref.stoichiometry is None else ref.stoichiometry
        declared: dict[str, float] = dict(stoich)
        pending: dict[str, ex.Expr] = {}
        for c in m.compartments.values():
            if c.size is not None:
                declared[c.id] = c.size
            elif c.id not in m.initial_assignments and c.id not in rules:
                if c.spatial_dimensions == 0.0:
                    declared[c.id] = 1.0
                else:
                    raise SemanticsError(f"compartment {c.id} has no size", unsupported=True)
        for p in m.parameters.values():
            if p.value is not None:
                declared[p.id] = p.value
        for sp in m.species.values():
            conc = self.concentration(sp.id)
            if sp.initial_amount is not None:
                pending[sp.id] = (
                    ex.op("/", ex.Num(sp.initial_amount), ex.Sym(sp.compartment))
                    if conc
                    else ex.Num(sp.initial_amount)
                )
            elif sp.initial_concentration is not None:
                pending[sp.id] = (
                    ex.Num(sp.initial_concentration)
                    if conc
                    else ex.op("*", ex.Num(sp.initial_concentration), ex.Sym(sp.compartment))
                )
        for symbol, expression in m.initial_assignments.items():
            pending[symbol] = self.prepare(expression, f"initialAssignment {symbol}")
        pending.update(assigned)
        start = _resolve(declared, pending, laws)
        missing = [
            q
            for q in [*m.compartments, *m.species, *m.parameters]
            if q not in start and q not in laws
        ]
        if missing:
            raise SemanticsError("no initial value for " + ", ".join(missing), unsupported=True)

        # ------------------------------------------------------------- rhs
        constant_env = {
            k: v
            for k, v in start.items()
            if k not in assigned and k not in state_ids and k not in laws
        }
        order = _order(assigned, laws, set(state_ids) | set(inputs) | set(constant_env))
        compiled = {k: ex.compile_expr(v) for k, v in {**assigned, **laws}.items()}
        ordered = [(k, compiled[k]) for k in order]
        rate_fns = {k: ex.compile_expr(v) for k, v in rate_rules.items()}
        conversion = m.conversion_factor
        # species -> [(reaction id, sign, speciesReference id, stoichiometry, conversion factor)]
        terms: dict[str, list[tuple[str, float, str | None, float, str | None]]] = {
            s: [] for s in driven
        }
        for reaction in m.reactions:
            for sign, refs in ((-1.0, reaction.reactants), (1.0, reaction.products)):
                for ref in refs:
                    if ref.species in terms:
                        factor = m.species[ref.species].conversion_factor or conversion
                        terms[ref.species].append(
                            (reaction.id, sign, ref.id, _stoich(ref.stoichiometry), factor)
                        )
        input_list = list(inputs)
        driven_set = set(driven)
        compartment_of = {s: m.species[s].compartment for s in driven}
        concentration = {s: self.concentration(s) for s in driven}

        def environment(x: Sequence[float], u: Sequence[float]) -> dict[str, float]:
            env = dict(constant_env)
            env[ex.TIME] = 0.0
            for name, value in zip(input_list, u, strict=True):
                env[name] = value
            for name, value in zip(state_ids, x, strict=True):
                if name in driven_set and concentration[name]:
                    continue
                env[name] = value
            for name, value in zip(state_ids, x, strict=True):
                if name in driven_set and concentration[name]:
                    size = env[compartment_of[name]]
                    if size == 0.0:
                        raise ex.EvalError(f"compartment {compartment_of[name]} has size 0")
                    env[name] = value / size
            for name, fn in ordered:
                env[name] = fn(env)
            return env

        def rhs(x: Sequence[float], u: Sequence[float]) -> list[float]:
            env = environment(x, u)
            out = []
            for name in state_ids:
                if name in rate_fns:
                    out.append(rate_fns[name](env))
                    continue
                total = 0.0
                for reaction_id, sign, ref_id, stoichiometry, factor in terms[name]:
                    weight = sign * (env[ref_id] if ref_id else stoichiometry)
                    total += weight * env[reaction_id] * (env[factor] if factor else 1.0)
                out.append(total)
            return out

        start_x = []
        for name in state_ids:
            value = start[name]
            if name in driven_set and concentration[name]:
                value *= start[compartment_of[name]]
            start_x.append(value)

        states = []
        for name in state_ids:
            if name in driven_set:
                kind, code = "species amount", self.substance_unit(name)
            elif name in m.species:
                kind, code = "species (rate rule)", self.species_unit(name)
            elif name in m.compartments:
                kind, code = "compartment size (rate rule)", self.compartment_unit(name)
            else:
                kind, code = "parameter (rate rule)", self.unit(m.parameters[name].units)
            states.append(Quantity(name, 0.0, code, _name(m, name), kind))
        states = [
            Quantity(q.id, v, q.units, q.name, q.kind) for q, v in zip(states, start_x, strict=True)
        ]
        input_q = [
            Quantity(
                p, start[p], self.unit(m.parameters[p].units), m.parameters[p].name, "parameter"
            )
            for p in inputs
        ]
        out_q: list[tuple[Quantity, Callable[[Sequence[float], Sequence[float]], float]]] = []
        for name in outputs:
            if name not in start and name not in laws:
                raise SemanticsError(f"output {name!r} is not a model quantity")
            if name in m.species:
                kind, code = "species", self.species_unit(name)
            elif name in laws:
                kind, code = "reaction rate", None
            elif name in m.compartments:
                kind, code = "compartment size", self.compartment_unit(name)
            else:
                kind, code = "parameter", self.unit(m.parameters[name].units)
            out_q.append(
                (Quantity(name, 0.0, code, _name(m, name), kind), _reader(environment, name))
            )
        time_units = self.unit(m.units.get("timeUnits"))
        ode = OdeModel(m.label, states, rhs, input_q, out_q, time_units, self.loss)
        network = {
            "level": m.level,
            "version": m.version,
            "model_id": m.id,
            "compartments": sorted(m.compartments),
            "species": sorted(m.species),
            "reactions": [
                {
                    "id": r.id,
                    "reactants": {ref.species: _stoich(ref.stoichiometry) for ref in r.reactants},
                    "products": {ref.species: _stoich(ref.stoichiometry) for ref in r.products},
                    "modifiers": sorted(r.modifiers),
                    "rate": ex.to_infix(laws[r.id]),
                }
                for r in m.reactions
            ],
            "rate_rules": {k: ex.to_infix(v) for k, v in sorted(rate_rules.items())},
            "assignment_rules": {k: ex.to_infix(v) for k, v in sorted(assigned.items())},
        }
        return Built(ode, self.loss, dict(sorted(self.unit_codes.items())), network, environment)


def _stoich(value: float | None) -> float:
    return 1.0 if value is None else value


def _name(model: SbmlModel, ident: str) -> str | None:
    if ident in model.species:
        return model.species[ident].name
    if ident in model.compartments:
        return model.compartments[ident].name
    if ident in model.parameters:
        return model.parameters[ident].name
    return None


def _reader(
    environment: Callable[[Sequence[float], Sequence[float]], dict[str, float]], name: str
) -> Callable[[Sequence[float], Sequence[float]], float]:
    return lambda x, u: environment(x, u)[name]


def _undelay(expression: ex.Expr) -> ex.Expr:
    if isinstance(expression, ex.Op):
        args = tuple(_undelay(a) for a in expression.args)
        return args[0] if expression.op == "delay" else ex.Op(expression.op, args)
    return expression


def _resolve(
    declared: dict[str, float], pending: dict[str, ex.Expr], laws: dict[str, ex.Expr]
) -> dict[str, float]:
    """Evaluate pending symbols in dependency order (initial assignments win over values)."""
    values = {k: v for k, v in declared.items() if k not in pending}
    waiting = dict(pending)
    rates = {k: v for k, v in laws.items()}
    while waiting or rates:
        progressed = False
        for name, expression in list(waiting.items()):
            needs = ex.symbols(expression) - {ex.TIME}
            if needs <= values.keys():
                values[name] = ex.evaluate(expression, {**values, ex.TIME: 0.0})
                del waiting[name]
                progressed = True
        for name, expression in list(rates.items()):
            if (ex.symbols(expression) - {ex.TIME}) <= values.keys():
                try:
                    values[name] = ex.evaluate(expression, {**values, ex.TIME: 0.0})
                except ex.EvalError:
                    values[name] = 0.0
                del rates[name]
                progressed = True
        if not progressed:
            if waiting:
                blocked = sorted(waiting)
                raise SemanticsError(
                    "initial values depend on each other or on unknown symbols: "
                    + ", ".join(blocked)
                )
            break
    return values


def _order(assigned: dict[str, ex.Expr], laws: dict[str, ex.Expr], known: set[str]) -> list[str]:
    """Assignment-rule variables and reaction ids in evaluation order (a cycle is an error)."""
    exprs = {**assigned, **laws}
    done: list[str] = []
    ready = set(known) | {ex.TIME}
    waiting = dict(exprs)
    while waiting:
        step = [n for n, e in waiting.items() if ex.symbols(e) <= ready]
        if not step:
            unresolved = sorted(
                s
                for e in waiting.values()
                for s in ex.symbols(e)
                if s not in ready and s not in waiting
            )
            if unresolved:
                raise SemanticsError(
                    "math refers to unknown symbols: " + ", ".join(sorted(set(unresolved)))
                )
            raise SemanticsError("assignment rules form a cycle: " + ", ".join(sorted(waiting)))
        for name in sorted(step, key=list(exprs).index):
            done.append(name)
            ready.add(name)
            del waiting[name]
    return done


def build_ode(model: SbmlModel, inputs: Sequence[str] = (), outputs: Sequence[str] = ()) -> Built:
    return _Builder(model).build(inputs, outputs)
