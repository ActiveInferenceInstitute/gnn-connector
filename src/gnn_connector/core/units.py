"""Unit registry with UCUM-compatible codes and dimensional analysis (SPEC 24.2, GC-CIR-013).

One service for every connector that carries units. Codes follow the UCUM
case-sensitive syntax for the subset in use: SI base and derived atoms, the
twenty metric prefixes (on metric atoms only), multiplication ``.``, division
``/`` (left to right, as UCUM), integer exponents (``m2``, ``s-1``), parentheses,
factors (``10*3``, ``10^-6``, plain integers) and annotations (``{RFU}``).

Deliberate choices, recorded in ``docs/services/units.md``:

* A standalone annotation (``{RFU}``, ``{OD}``, ``{count}``) is its own arbitrary
  dimension, not UCUM's dimensionless unity: relative fluorescence and optical
  density are not interchangeable, so converting one into the other is refused.
* Offset units (``Cel``, ``[degF]``) convert absolute temperatures and cannot be
  prefixed, raised to a power or combined (``Cel/min`` is refused): a rate in
  degrees is a rate in ``K``.
* Factors are exact (:class:`fractions.Fraction`) and rounded once to ``float``,
  so a parsed code gets the same float as the decimal literal; ``factor`` is
  relative to the reference unit of the unit's named dimension (``L`` for
  volume, ``g`` for mass, ``mol/L`` for concentration), as the 0.1 registry
  defined it, so recorded conversions do not change.

Connectors register aliases in their own scope (:meth:`UnitRegistry.with_aliases`):
BPL's ``degC`` and ``mM`` come from the audited catalog, SBML unit definitions
from the model. A scoped alias never changes what a code means elsewhere, and
an alias that would redefine a known code is refused (``GC-UNIT-004``).
Conversion is always explicit and returns a :class:`Conversion` record for
attestations; unknown or dimension-mismatched units are refused, never guessed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Any

from gnn_connector.core.diagnostics import Diagnostic, error

REGISTRY_VERSION = "0.2"
BASE = ("length", "mass", "time", "current", "temperature", "amount", "luminosity", "angle")
_SYMBOLS = {
    "length": "L",
    "mass": "M",
    "time": "T",
    "current": "I",
    "temperature": "Theta",
    "amount": "N",
    "luminosity": "J",
    "angle": "A",
}


class UnitError(ValueError):
    """A unit code is unknown, malformed or used against its dimension."""

    def __init__(self, message: str, code: str = "GC-UNIT-001") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, order=True)
class Dimension:
    """Exponents over the base dimensions plus arbitrary ``{annotation}`` dimensions."""

    exponents: tuple[tuple[str, int], ...] = ()

    @classmethod
    def of(cls, mapping: Mapping[str, int]) -> Dimension:
        return cls(tuple(sorted(((k, v) for k, v in mapping.items() if v), key=_base_order)))

    def as_dict(self) -> dict[str, int]:
        return dict(self.exponents)

    def __mul__(self, other: Dimension) -> Dimension:
        out = self.as_dict()
        for key, power in other.exponents:
            out[key] = out.get(key, 0) + power
        return Dimension.of(out)

    def __pow__(self, power: int) -> Dimension:
        return Dimension.of({k: v * power for k, v in self.exponents})

    def __truediv__(self, other: Dimension) -> Dimension:
        return self * other**-1

    @property
    def symbol(self) -> str:
        """``L3.T-1`` style; ``1`` when dimensionless."""
        if not self.exponents:
            return "1"
        parts = []
        for key, power in self.exponents:
            name = _SYMBOLS.get(key, key)
            parts.append(name if power == 1 else f"{name}{power}")
        return ".".join(parts)

    @property
    def name(self) -> str:
        named = _DIMENSION_NAMES.get(self)
        if named is not None:
            return named
        if len(self.exponents) == 1 and self.exponents[0][1] == 1:
            key = self.exponents[0][0]
            if key == "{count}":
                return "count"
            if key.startswith("{"):
                return f"arbitrary:{key[1:-1]}"
        return self.symbol


def _base_order(item: tuple[str, int]) -> tuple[int, str]:
    key = item[0]
    return (BASE.index(key) if key in BASE else len(BASE), key)


def _dim(**exponents: int) -> Dimension:
    return Dimension.of(exponents)


# Named dimensions and their reference units: ``Unit.factor`` is relative to the
# reference, so a volume in ``mL`` has factor 0.001 (of ``L``), as registry 0.1 had it.
NAMED_DIMENSIONS: dict[str, tuple[Dimension, str]] = {
    "dimensionless": (_dim(), "1"),
    "length": (_dim(length=1), "m"),
    "area": (_dim(length=2), "m2"),
    "volume": (_dim(length=3), "L"),
    "mass": (_dim(mass=1), "g"),
    "time": (_dim(time=1), "s"),
    "current": (_dim(current=1), "A"),
    "temperature": (_dim(temperature=1), "K"),
    "amount": (_dim(amount=1), "mol"),
    "luminosity": (_dim(luminosity=1), "cd"),
    "angle": (_dim(angle=1), "rad"),
    "frequency": (_dim(time=-1), "Hz"),
    "velocity": (_dim(length=1, time=-1), "m/s"),
    "acceleration": (_dim(length=1, time=-2), "m/s2"),
    "force": (_dim(mass=1, length=1, time=-2), "N"),
    "pressure": (_dim(mass=1, length=-1, time=-2), "Pa"),
    "energy": (_dim(mass=1, length=2, time=-2), "J"),
    "power": (_dim(mass=1, length=2, time=-3), "W"),
    "charge": (_dim(current=1, time=1), "C"),
    "voltage": (_dim(mass=1, length=2, time=-3, current=-1), "V"),
    "resistance": (_dim(mass=1, length=2, time=-3, current=-2), "Ohm"),
    "concentration": (_dim(amount=1, length=-3), "mol/L"),
    "mass_concentration": (_dim(mass=1, length=-3), "g/L"),
    "volumetric_flow": (_dim(length=3, time=-1), "L/s"),
    "molar_mass": (_dim(mass=1, amount=-1), "g/mol"),
    "catalytic_activity": (_dim(amount=1, time=-1), "mol/s"),
}
_DIMENSION_NAMES = {dim: name for name, (dim, _) in NAMED_DIMENSIONS.items()}

PREFIXES: dict[str, Fraction] = {
    "Y": Fraction(10) ** 24,
    "Z": Fraction(10) ** 21,
    "E": Fraction(10) ** 18,
    "P": Fraction(10) ** 15,
    "T": Fraction(10) ** 12,
    "G": Fraction(10) ** 9,
    "M": Fraction(10) ** 6,
    "k": Fraction(10) ** 3,
    "h": Fraction(10) ** 2,
    "da": Fraction(10),
    "d": Fraction(1, 10),
    "c": Fraction(1, 100),
    "m": Fraction(1, 10**3),
    "u": Fraction(1, 10**6),
    "n": Fraction(1, 10**9),
    "p": Fraction(1, 10**12),
    "f": Fraction(1, 10**15),
    "a": Fraction(1, 10**18),
    "z": Fraction(1, 10**21),
    "y": Fraction(1, 10**24),
}


@dataclass(frozen=True)
class Atom:
    """A UCUM atom: dimension, exact scale to coherent SI, optional offset (to ``K``)."""

    code: str
    dims: Dimension
    scale: Fraction
    metric: bool = False
    offset: Fraction = Fraction(0)
    ucum: bool = True  # False: kept from registry 0.1, not a UCUM atom


_POUND_FORCE = Fraction("0.45359237") * Fraction("9.80665")
_INCH = Fraction("0.0254")


def _atoms() -> dict[str, Atom]:
    rows: list[Atom] = [
        Atom("m", _dim(length=1), Fraction(1), True),
        Atom("g", _dim(mass=1), Fraction(1, 1000), True),
        Atom("s", _dim(time=1), Fraction(1), True),
        Atom("A", _dim(current=1), Fraction(1), True),
        Atom("K", _dim(temperature=1), Fraction(1), True),
        Atom("mol", _dim(amount=1), Fraction(1), True),
        Atom("cd", _dim(luminosity=1), Fraction(1), True),
        Atom("rad", _dim(angle=1), Fraction(1), True),
        Atom("L", _dim(length=3), Fraction(1, 1000), True),
        Atom("l", _dim(length=3), Fraction(1, 1000), True),
        Atom("t", _dim(mass=1), Fraction(1000), True),
        Atom("Hz", _dim(time=-1), Fraction(1), True),
        Atom("Bq", _dim(time=-1), Fraction(1), True),
        Atom("N", _dim(mass=1, length=1, time=-2), Fraction(1), True),
        Atom("Pa", _dim(mass=1, length=-1, time=-2), Fraction(1), True),
        Atom("bar", _dim(mass=1, length=-1, time=-2), Fraction(100000), True),
        Atom("J", _dim(mass=1, length=2, time=-2), Fraction(1), True),
        Atom("W", _dim(mass=1, length=2, time=-3), Fraction(1), True),
        Atom("C", _dim(current=1, time=1), Fraction(1), True),
        Atom("V", _dim(mass=1, length=2, time=-3, current=-1), Fraction(1), True),
        Atom("Ohm", _dim(mass=1, length=2, time=-3, current=-2), Fraction(1), True),
        Atom("S", _dim(mass=-1, length=-2, time=3, current=2), Fraction(1), True),
        Atom("F", _dim(mass=-1, length=-2, time=4, current=2), Fraction(1), True),
        Atom("kat", _dim(amount=1, time=-1), Fraction(1), True),
        Atom("U", _dim(amount=1, time=-1), Fraction(1, 60 * 10**6), True),
        Atom("eq", _dim(amount=1), Fraction(1), True),
        Atom("min", _dim(time=1), Fraction(60)),
        Atom("h", _dim(time=1), Fraction(3600)),
        Atom("d", _dim(time=1), Fraction(86400)),
        Atom("wk", _dim(time=1), Fraction(7 * 86400)),
        Atom("a", _dim(time=1), Fraction(36525 * 864, 1)),  # Julian year, 365.25 d
        Atom("deg", _dim(angle=1), Fraction("3.141592653589793238462643383279502884") / 180),
        Atom("atm", _dim(mass=1, length=-1, time=-2), Fraction(101325)),
        Atom("[psi]", _dim(mass=1, length=-1, time=-2), _POUND_FORCE / _INCH**2),
        Atom("[in_i]", _dim(length=1), _INCH),
        Atom("[ft_i]", _dim(length=1), _INCH * 12),
        Atom("[lb_av]", _dim(mass=1), Fraction("0.45359237")),
        Atom("%", _dim(), Fraction(1, 100)),
        Atom("[ppm]", _dim(), Fraction(1, 10**6)),
        Atom("[ppb]", _dim(), Fraction(1, 10**9)),
        Atom("Cel", _dim(temperature=1), Fraction(1), offset=Fraction("273.15")),
        Atom(
            "[degF]",
            _dim(temperature=1),
            Fraction(5, 9),
            offset=Fraction("459.67") * Fraction(5, 9),
        ),
        Atom("[rpm]", _dim(time=-1), Fraction(1, 60), ucum=False),
    ]
    return {atom.code: atom for atom in rows}


ATOMS: dict[str, Atom] = _atoms()

# Registry 0.1's named units: the vocabulary the audited BPL catalog (format 1)
# maps through. Every code here parses to the same dimension, factor and offset.
NAMED_CODES: tuple[str, ...] = (
    "1",
    "%",
    "s",
    "ms",
    "min",
    "h",
    "d",
    "m",
    "km",
    "cm",
    "mm",
    "um",
    "nm",
    "L",
    "mL",
    "uL",
    "nL",
    "g",
    "kg",
    "mg",
    "ug",
    "mol",
    "mmol",
    "umol",
    "nmol",
    "mol/L",
    "mmol/L",
    "umol/L",
    "nmol/L",
    "g/L",
    "mg/mL",
    "ug/mL",
    "K",
    "Cel",
    "Hz",
    "Pa",
    "kPa",
    "V",
    "A",
    "W",
    "J",
    "[rpm]",
    "{count}",
    "{RFU}",
    "{OD}",
)

# Core aliases (registry 0.1): common lab spellings. Connectors add their own in scope.
ALIASES: dict[str, str] = {
    "C": "Cel",
    "°C": "Cel",
    "degC": "Cel",
    "µL": "uL",
    "μL": "uL",
    "ul": "uL",
    "ml": "mL",
    "l": "L",
    "M": "mol/L",
    "mM": "mmol/L",
    "uM": "umol/L",
    "µM": "umol/L",
    "nM": "nmol/L",
    "rpm": "[rpm]",
    "RFU": "{RFU}",
    "OD": "{OD}",
    "count": "{count}",
    "sec": "s",
    "degF": "[degF]",
    "°F": "[degF]",
}


@dataclass(frozen=True)
class Unit:
    """A resolved unit. ``factor`` (then ``offset``) reaches the dimension's reference unit."""

    code: str
    dimension: str
    factor: float
    offset: float = 0.0
    dims: Dimension = field(default=Dimension(), compare=False)
    scale: Fraction = field(default=Fraction(1), compare=False)  # exact, to coherent SI

    @property
    def reference(self) -> str:
        named = NAMED_DIMENSIONS.get(self.dimension)
        return named[1] if named else self.dims.symbol + " (coherent SI)"


@dataclass(frozen=True)
class Conversion:
    value_in: float
    value_out: float
    from_unit: str
    to_unit: str
    factor: float
    offset: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "from": self.from_unit,
            "to": self.to_unit,
            "factor": self.factor,
            "offset": self.offset,
            "value_in": self.value_in,
            "value_out": self.value_out,
        }


@dataclass(frozen=True)
class UnitRequirement:
    """``unit`` at ``where`` must measure ``dimension`` (a dimension name or a unit code)."""

    where: str
    unit: str
    dimension: str | None = None


# ------------------------------------------------------------------ parsing
_FACTOR = re.compile(r"10[*^](?P<exp>[+-]?\d+)|(?P<int>\d+)")
_SYMBOL = re.compile(r"\[[^\]]*\]|[^.\/(){}\[\]0-9+\-]+")
_EXPONENT = re.compile(r"[+-]?\d+")
_ANNOTATION = re.compile(r"\{[^{}]*\}")


@dataclass(frozen=True)
class _Term:
    dims: Dimension
    scale: Fraction
    offset: Fraction = Fraction(0)
    offset_atom: str | None = None
    parts: int = 1  # components combined; an offset atom must stand alone


def _combine(left: _Term, right: _Term, divide: bool) -> _Term:
    for term in (left, right):
        if term.offset_atom is not None:
            raise UnitError(
                f"{term.offset_atom} has an offset and cannot be combined with other units",
                "GC-UNIT-003",
            )
    if divide:
        return _Term(left.dims / right.dims, left.scale / right.scale, parts=2)
    return _Term(left.dims * right.dims, left.scale * right.scale, parts=2)


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def fail(self, why: str) -> UnitError:
        return UnitError(f"cannot parse unit {self.text!r} at {self.pos}: {why}", "GC-UNIT-003")

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def parse(self) -> _Term:
        if not self.text:
            raise self.fail("empty code")
        if self.peek() == "/":
            self.pos += 1
            term = _combine(_Term(Dimension(), Fraction(1)), self.term(), divide=True)
        else:
            term = self.term()
        if self.pos != len(self.text):
            raise self.fail("unexpected character")
        return term

    def term(self) -> _Term:
        term = self.component()
        while self.peek() in (".", "/"):
            divide = self.peek() == "/"
            self.pos += 1
            term = _combine(term, self.component(), divide)
        return term

    def exponent(self) -> int:
        match = _EXPONENT.match(self.text, self.pos)
        if match is None:
            return 1
        self.pos = match.end()
        return int(match.group())

    def annotation(self) -> str | None:
        match = _ANNOTATION.match(self.text, self.pos)
        if match is None:
            return None
        self.pos = match.end()
        return match.group()

    def component(self) -> _Term:
        char = self.peek()
        if char == "(":
            self.pos += 1
            inner = self.term()
            if self.peek() != ")":
                raise self.fail("missing ')'")
            self.pos += 1
            return self.power(inner, self.exponent())
        if char == "{":
            note = self.annotation()
            if note is None:
                raise self.fail("unterminated annotation")
            return _Term(Dimension.of({note: 1}), Fraction(1))
        factor = _FACTOR.match(self.text, self.pos)
        if factor is not None and (
            factor.group("exp") is not None or not _SYMBOL.match(self.text, factor.end())
        ):
            self.pos = factor.end()
            if factor.group("exp") is not None:
                value = Fraction(10) ** int(factor.group("exp"))
            else:
                value = Fraction(int(factor.group("int")))
            self.annotation()
            return _Term(Dimension(), value)
        symbol = _SYMBOL.match(self.text, self.pos)
        if symbol is None:
            raise self.fail("expected a unit symbol")
        self.pos = symbol.end()
        atom, prefix = _atom(symbol.group(), self.text)
        power = self.exponent()
        self.annotation()  # a trailing annotation labels the unit; it does not change it
        if atom.offset:
            if prefix != 1 or power != 1:
                raise UnitError(
                    f"{atom.code} has an offset and cannot take a prefix or exponent",
                    "GC-UNIT-003",
                )
            return _Term(atom.dims, atom.scale, atom.offset, atom.code)
        return self.power(_Term(atom.dims, atom.scale * prefix), power)

    def power(self, term: _Term, power: int) -> _Term:
        if power == 1:
            return term
        if term.offset_atom is not None:
            raise UnitError(f"{term.offset_atom} cannot take an exponent", "GC-UNIT-003")
        return _Term(term.dims**power, term.scale**power, parts=2)


def _atom(symbol: str, code: str) -> tuple[Atom, Fraction]:
    if symbol in ATOMS:
        return ATOMS[symbol], Fraction(1)
    if symbol in PREFIXES:
        # A prefix alone is not a unit; in particular "da" must not be parsed
        # as a prefixed atom by the fallback below.
        raise UnitError(f"unknown unit {code!r} (registry {REGISTRY_VERSION})", "GC-UNIT-001")
    for size in (2, 1):
        prefix, rest = symbol[:size], symbol[size:]
        if prefix in PREFIXES and rest in ATOMS and ATOMS[rest].metric:
            return ATOMS[rest], PREFIXES[prefix]
    raise UnitError(f"unknown unit {code!r} (registry {REGISTRY_VERSION})", "GC-UNIT-001")


def _reference_scale(dims: Dimension) -> Fraction:
    name = _DIMENSION_NAMES.get(dims)
    if name is None or name == "dimensionless":
        return Fraction(1)
    return _parse(NAMED_DIMENSIONS[name][1]).scale


def _parse(code: str) -> _Term:
    text = code.replace("µ", "u").replace("μ", "u")
    return _Parser(text).parse()


def parse(code: str) -> Unit:
    """Parse a UCUM code (no aliases) into a :class:`Unit`; raise :class:`UnitError`."""
    term = _parse(code)
    dims = term.dims
    if term.offset_atom is not None:
        # offset units are temperatures; their reference is K
        return Unit(code, dims.name, float(term.scale), float(term.offset), dims, term.scale)
    factor = term.scale / _reference_scale(dims)
    return Unit(code, dims.name, float(factor), 0.0, dims, term.scale)


# ----------------------------------------------------------------- registry
class UnitRegistry:
    """Codes plus scoped aliases. :data:`REGISTRY` is the core scope."""

    def __init__(
        self,
        aliases: Mapping[str, str] | None = None,
        *,
        scope: str = "core",
        parent: UnitRegistry | None = None,
    ) -> None:
        self.scope = scope
        self.parent = parent
        self.own_aliases: dict[str, str] = dict(aliases or {})
        self._cache: dict[str, Unit] = {}

    @cached_property
    def aliases(self) -> dict[str, str]:
        inherited = dict(self.parent.aliases) if self.parent is not None else {}
        return {**inherited, **self.own_aliases}

    @property
    def scopes(self) -> list[str]:
        chain = self.parent.scopes if self.parent is not None else []
        return [*chain, self.scope]

    def with_aliases(self, scope: str, aliases: Mapping[str, str]) -> UnitRegistry:
        """A child registry with ``aliases`` added; refuses aliases that redefine a code."""
        child = UnitRegistry(scope=scope, parent=self)
        for alias, target in sorted(aliases.items()):
            if alias == target:
                self.resolve(target)  # must exist
                continue
            meaning = self.resolve(target)
            existing = self._lookup(alias)
            if existing is not None and not _same(existing, meaning):
                raise UnitError(
                    f"{scope}: alias {alias!r} -> {target!r} would redefine {alias!r} "
                    f"({existing.code}, {existing.dimension})",
                    "GC-UNIT-004",
                )
            child.own_aliases[alias] = target
        return child

    def _lookup(self, code: str) -> Unit | None:
        try:
            return self.resolve(code)
        except UnitError:
            return None

    def resolve(self, code: str) -> Unit:
        """The unit for a code or alias; :class:`UnitError` when unknown or malformed."""
        cached = self._cache.get(code)
        if cached is not None:
            return cached
        canonical = self.aliases.get(code, code)
        try:
            unit = parse(canonical)
        except UnitError as exc:
            if exc.code == "GC-UNIT-001":
                raise UnitError(
                    f"unknown unit {code!r} (registry {REGISTRY_VERSION})", exc.code
                ) from None
            raise
        self._cache[code] = unit
        return unit

    def named(self, code: str) -> Unit | None:
        """Registry 0.1's vocabulary only: a named code or a core alias of one, unparsed."""
        canonical = ALIASES.get(code, code)
        return self.resolve(canonical) if canonical in NAMED_CODES else None

    def is_known(self, code: str) -> bool:
        return self._lookup(code) is not None

    def compatible(self, a: str, b: str) -> bool:
        return self.resolve(a).dims == self.resolve(b).dims

    def dimension(self, spec: str) -> Dimension:
        """The dimension named by ``spec`` (``volume``) or measured by a unit code (``uL``)."""
        if spec in NAMED_DIMENSIONS:
            return NAMED_DIMENSIONS[spec][0]
        if spec == "count":
            return Dimension.of({"{count}": 1})
        if spec.startswith("arbitrary:"):
            return Dimension.of({"{" + spec.split(":", 1)[1] + "}": 1})
        return self.resolve(spec).dims

    def convert(self, value: float, from_code: str, to_code: str) -> Conversion:
        """Convert explicitly; refuse dimension mismatches."""
        source = self.resolve(from_code)
        target = self.resolve(to_code)
        if source.dims != target.dims:
            raise UnitError(
                f"cannot convert {source.code} ({source.dimension}) to {target.code} "
                f"({target.dimension})",
                "GC-UNIT-002",
            )
        reference = value * source.factor + source.offset
        out = (reference - target.offset) / target.factor
        factor = source.factor / target.factor
        offset = (source.offset - target.offset) / target.factor
        return Conversion(value, out, source.code, target.code, factor, offset)

    def check(self, requirement: UnitRequirement) -> list[Diagnostic]:
        """``GC-UNIT-001`` unknown, ``GC-UNIT-003`` malformed, ``GC-UNIT-002`` mismatch."""
        try:
            unit = self.resolve(requirement.unit)
        except UnitError as exc:
            return [error(exc.code, f"{requirement.where}: {exc}", origin="units")]
        if requirement.dimension is None:
            return []
        try:
            expected = self.dimension(requirement.dimension)
        except UnitError as exc:
            return [
                error(
                    exc.code,
                    f"{requirement.where}: expected dimension {requirement.dimension!r}: {exc}",
                    origin="units",
                )
            ]
        if unit.dims != expected:
            return [
                error(
                    "GC-UNIT-002",
                    f"{requirement.where}: unit {requirement.unit!r} measures {unit.dimension}, "
                    f"expected {expected.name}",
                    repair_hint=f"use a unit of {expected.name} ({expected.symbol})",
                    origin="units",
                )
            ]
        return []

    def check_all(self, requirements: Iterable[UnitRequirement]) -> list[Diagnostic]:
        return [d for requirement in requirements for d in self.check(requirement)]


def _same(a: Unit, b: Unit) -> bool:
    return (a.dims, a.scale, a.offset) == (b.dims, b.scale, b.offset)


REGISTRY = UnitRegistry(ALIASES)
UNITS: dict[str, Unit] = {code: REGISTRY.resolve(code) for code in NAMED_CODES}


def resolve(code: str) -> Unit:
    """Return the unit for a code or core alias; raise :class:`UnitError` otherwise."""
    return REGISTRY.resolve(code)


def is_known(code: str) -> bool:
    return REGISTRY.is_known(code)


def compatible(a: str, b: str) -> bool:
    return REGISTRY.compatible(a, b)


def convert(value: float, from_code: str, to_code: str) -> Conversion:
    """Convert explicitly with the core registry; refuse dimension mismatches."""
    return REGISTRY.convert(value, from_code, to_code)


def check_requirements(
    requirements: Iterable[UnitRequirement], registry: UnitRegistry | None = None
) -> list[Diagnostic]:
    return (registry or REGISTRY).check_all(requirements)


def requirements_from_cir(cir: Any) -> tuple[UnitRequirement, ...]:
    """Every CIR node with a ``units`` code; ``quantity`` names the dimension it must have."""
    out = []
    for node_id in sorted(cir.nodes):
        node = cir.nodes[node_id]
        unit = node.get("units")
        if isinstance(unit, str):
            quantity = node.get("quantity")
            out.append(UnitRequirement(node_id, unit, str(quantity) if quantity else None))
    return tuple(out)
