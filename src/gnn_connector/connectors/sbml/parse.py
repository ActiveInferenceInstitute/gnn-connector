"""SBML Level 3 core (Version 1 and 2) XML -> :class:`SbmlModel` (no third-party code).

Read: function definitions, unit definitions, compartments, species,
parameters, initial assignments, assignment/rate/algebraic rules, reactions
(species references, modifiers, kinetic laws with local parameters), plus the
model-level unit attributes and conversion factor. Events, constraints,
annotations, notes and package content are recorded for the loss report, not
mapped. Math is read by :mod:`..sysbio.mathml` into expression trees; nothing
is evaluated here. XML goes through :mod:`..sysbio.xml` (defusedxml, caps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from xml.etree.ElementTree import Element

from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import mathml
from gnn_connector.connectors.sysbio.xml import (
    XmlError,
    child,
    flag,
    listed,
    local,
    namespace,
    number,
    parse,
)

CORE_NS = {
    "http://www.sbml.org/sbml/level3/version1/core": (3, 1),
    "http://www.sbml.org/sbml/level3/version2/core": (3, 2),
}
SBML_NS_PREFIX = "http://www.sbml.org/sbml/level"
MAX_COMPONENTS = 20_000


class SbmlError(ValueError):
    """Unsafe, malformed or structurally invalid SBML (``unsupported``: valid but not read)."""

    def __init__(self, message: str, *, unsupported: bool = False) -> None:
        super().__init__(message)
        self.unsupported = unsupported


class NotLevel3(SbmlError):
    """A well-formed SBML document of another level or version (convertible with libSBML)."""

    def __init__(self, level: str | None, version: str | None) -> None:
        super().__init__(f"SBML Level {level} Version {version} (this reader takes Level 3)")
        self.level, self.version = level, version


@dataclass(frozen=True)
class UnitPart:
    kind: str
    exponent: float
    scale: int
    multiplier: float


@dataclass
class Compartment:
    id: str
    name: str | None
    size: float | None
    units: str | None
    constant: bool
    spatial_dimensions: float | None


@dataclass
class Species:
    id: str
    name: str | None
    compartment: str
    initial_amount: float | None
    initial_concentration: float | None
    substance_units: str | None
    has_only_substance_units: bool
    boundary_condition: bool
    constant: bool
    conversion_factor: str | None


@dataclass
class Parameter:
    id: str
    name: str | None
    value: float | None
    units: str | None
    constant: bool


@dataclass
class SpeciesRef:
    species: str
    stoichiometry: float | None
    id: str | None = None


@dataclass
class Reaction:
    id: str
    name: str | None
    reversible: bool
    fast: bool
    reactants: list[SpeciesRef]
    products: list[SpeciesRef]
    modifiers: list[str]
    law: ex.Expr | None
    local_parameters: dict[str, float]


@dataclass
class Rule:
    kind: str  # assignment | rate | algebraic
    variable: str | None
    math: ex.Expr


@dataclass
class SbmlModel:
    level: int
    version: int
    id: str | None
    name: str | None
    units: dict[str, str]  # model attributes: substanceUnits, timeUnits, ...
    conversion_factor: str | None
    functions: dict[str, mathml.Lambda] = field(default_factory=dict)
    unit_definitions: dict[str, list[UnitPart]] = field(default_factory=dict)
    compartments: dict[str, Compartment] = field(default_factory=dict)
    species: dict[str, Species] = field(default_factory=dict)
    parameters: dict[str, Parameter] = field(default_factory=dict)
    initial_assignments: dict[str, ex.Expr] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)
    reactions: list[Reaction] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    constraints: int = 0
    packages: list[tuple[str, str, bool]] = field(default_factory=list)  # prefix, uri, required
    annotated: list[str] = field(default_factory=list)  # ids carrying annotation or notes
    unknown: list[str] = field(default_factory=list)  # unmapped core elements

    @property
    def label(self) -> str:
        return self.name or self.id or "SBML model"


def _float(element: Element, attr: str) -> float | None:
    try:
        value = number(element.get(attr))
    except XmlError as exc:
        raise SbmlError(f"<{local(element.tag)} id={element.get('id')!r}> {attr}: {exc}") from None
    if value is not None and not math.isfinite(value):
        raise SbmlError(f"<{local(element.tag)} id={element.get('id')!r}> {attr} is not finite")
    return value


def _bool(element: Element, attr: str, default: bool) -> bool:
    try:
        value = flag(element.get(attr), default)
    except XmlError as exc:
        raise SbmlError(f"<{local(element.tag)} id={element.get('id')!r}> {attr}: {exc}") from None
    return bool(value)


def _id(element: Element, what: str) -> str:
    ident = element.get("id")
    if not ident:
        raise SbmlError(f"<{what}> without an id")
    return ident


def _math(element: Element, owner: str) -> ex.Expr | None:
    holder = child(element, "math")
    if holder is None:
        return None
    try:
        return mathml.read_math(holder)
    except ex.ExprError as exc:
        raise SbmlError(f"{owner}: {exc}", unsupported=isinstance(exc, ex.Unsupported)) from None


class _Reader:
    def __init__(self, root: Element) -> None:
        self.root = root
        ns = namespace(root.tag)
        if local(root.tag) != "sbml" or not ns.startswith(SBML_NS_PREFIX):
            raise SbmlError("root element is not <sbml>")
        if ns not in CORE_NS:
            raise NotLevel3(root.get("level"), root.get("version"))
        self.ns = ns
        level, version = CORE_NS[ns]
        model = child(root, "model")
        if model is None:
            raise SbmlError("<sbml> has no <model>")
        self.model_el = model
        units = {
            key: str(model.get(key))
            for key in (
                "substanceUnits",
                "timeUnits",
                "volumeUnits",
                "areaUnits",
                "lengthUnits",
                "extentUnits",
            )
            if model.get(key)
        }
        self.out = SbmlModel(
            level,
            version,
            model.get("id"),
            model.get("name"),
            units,
            model.get("conversionFactor"),
        )
        self.ids: set[str] = set()
        self.count = 0

    def claim(self, ident: str) -> str:
        if ident in self.ids:
            raise SbmlError(f"duplicate id {ident!r}")
        self.ids.add(ident)
        self.count += 1
        if self.count > MAX_COMPONENTS:
            raise SbmlError(f"more than {MAX_COMPONENTS} components (GC-PRF-001)")
        return ident

    def note(self, element: Element) -> None:
        if child(element, "annotation") is not None or child(element, "notes") is not None:
            self.out.annotated.append(element.get("id") or local(element.tag))

    def read(self) -> SbmlModel:
        self.packages()
        self.note(self.model_el)
        known = {
            "notes",
            "annotation",
            "listOfFunctionDefinitions",
            "listOfUnitDefinitions",
            "listOfCompartments",
            "listOfSpecies",
            "listOfParameters",
            "listOfInitialAssignments",
            "listOfRules",
            "listOfConstraints",
            "listOfReactions",
            "listOfEvents",
        }
        for element in self.model_el:
            if namespace(element.tag) == self.ns and local(element.tag) not in known:
                self.out.unknown.append(local(element.tag))
        self.functions()
        self.unit_definitions()
        self.compartments()
        self.species()
        self.parameters()
        self.initial_assignments()
        self.rules()
        self.reactions()
        for event in listed(self.model_el, "listOfEvents", "event"):
            self.out.events.append(event.get("id") or f"event_{len(self.out.events)}")
        self.out.constraints = len(listed(self.model_el, "listOfConstraints", "constraint"))
        return self.out

    def packages(self) -> None:
        for key, value in sorted(self.root.attrib.items()):
            if not key.startswith("{") or local(key) != "required":
                continue
            uri = namespace(key)
            self.out.packages.append((uri.rstrip("/").rsplit("/", 2)[-2], uri, value == "true"))

    def functions(self) -> None:
        for element in listed(self.model_el, "listOfFunctionDefinitions", "functionDefinition"):
            ident = self.claim(_id(element, "functionDefinition"))
            holder = child(element, "math")
            if holder is None:
                raise SbmlError(f"function {ident} has no math")
            try:
                self.out.functions[ident] = mathml.read_lambda(holder)
            except ex.ExprError as exc:
                unsupported = isinstance(exc, ex.Unsupported)
                raise SbmlError(f"function {ident}: {exc}", unsupported=unsupported) from None

    def unit_definitions(self) -> None:
        for element in listed(self.model_el, "listOfUnitDefinitions", "unitDefinition"):
            ident = _id(element, "unitDefinition")  # a separate id space
            parts = []
            for unit in listed(element, "listOfUnits", "unit"):
                parts.append(
                    UnitPart(
                        str(unit.get("kind")),
                        _float(unit, "exponent") or 1.0,
                        int(_float(unit, "scale") or 0),
                        _float(unit, "multiplier") or 1.0,
                    )
                )
            self.out.unit_definitions[ident] = parts

    def compartments(self) -> None:
        for element in listed(self.model_el, "listOfCompartments", "compartment"):
            ident = self.claim(_id(element, "compartment"))
            self.note(element)
            self.out.compartments[ident] = Compartment(
                ident,
                element.get("name"),
                _float(element, "size"),
                element.get("units"),
                _bool(element, "constant", True),
                _float(element, "spatialDimensions"),
            )

    def species(self) -> None:
        for element in listed(self.model_el, "listOfSpecies", "species"):
            ident = self.claim(_id(element, "species"))
            self.note(element)
            compartment = element.get("compartment")
            if not compartment:
                raise SbmlError(f"species {ident} has no compartment")
            self.out.species[ident] = Species(
                ident,
                element.get("name"),
                compartment,
                _float(element, "initialAmount"),
                _float(element, "initialConcentration"),
                element.get("substanceUnits"),
                _bool(element, "hasOnlySubstanceUnits", False),
                _bool(element, "boundaryCondition", False),
                _bool(element, "constant", False),
                element.get("conversionFactor"),
            )

    def parameters(self) -> None:
        for element in listed(self.model_el, "listOfParameters", "parameter"):
            ident = self.claim(_id(element, "parameter"))
            self.note(element)
            self.out.parameters[ident] = Parameter(
                ident,
                element.get("name"),
                _float(element, "value"),
                element.get("units"),
                _bool(element, "constant", True),
            )

    def initial_assignments(self) -> None:
        for element in listed(self.model_el, "listOfInitialAssignments", "initialAssignment"):
            symbol = element.get("symbol")
            value = _math(element, f"initialAssignment {symbol}")
            if not symbol or value is None:
                raise SbmlError("initialAssignment needs a symbol and math")
            self.out.initial_assignments[symbol] = value

    def rules(self) -> None:
        holder = child(self.model_el, "listOfRules")
        for element in holder if holder is not None else []:
            kind = local(element.tag)
            if kind not in ("assignmentRule", "rateRule", "algebraicRule"):
                continue
            variable = element.get("variable")
            value = _math(element, f"{kind} {variable or ''}".strip())
            if value is None:
                raise SbmlError(f"{kind} {variable or ''} has no math")
            if kind != "algebraicRule" and not variable:
                raise SbmlError(f"{kind} without a variable")
            self.out.rules.append(Rule(kind.removesuffix("Rule"), variable, value))

    def _refs(self, element: Element, wrapper: str) -> list[SpeciesRef]:
        refs = []
        for ref in listed(element, wrapper, "speciesReference"):
            species = ref.get("species")
            if not species:
                raise SbmlError(f"speciesReference without species in {element.get('id')}")
            ident = ref.get("id")
            if ident:
                self.claim(ident)
            refs.append(SpeciesRef(species, _float(ref, "stoichiometry"), ident))
        return refs

    def reactions(self) -> None:
        for element in listed(self.model_el, "listOfReactions", "reaction"):
            ident = self.claim(_id(element, "reaction"))
            self.note(element)
            law_el = child(element, "kineticLaw")
            law = None
            local_parameters: dict[str, float] = {}
            if law_el is not None:
                law = _math(law_el, f"kineticLaw of {ident}")
                for wrapper, tag in (
                    ("listOfLocalParameters", "localParameter"),
                    ("listOfParameters", "parameter"),  # Level 2 spelling, tolerated
                ):
                    for parameter in listed(law_el, wrapper, tag):
                        pid = _id(parameter, tag)
                        value = _float(parameter, "value")
                        if value is None:
                            raise SbmlError(f"local parameter {pid} of {ident} has no value")
                        local_parameters[pid] = value
            self.out.reactions.append(
                Reaction(
                    ident,
                    element.get("name"),
                    _bool(element, "reversible", True),
                    _bool(element, "fast", False),
                    self._refs(element, "listOfReactants"),
                    self._refs(element, "listOfProducts"),
                    [
                        str(m.get("species"))
                        for m in listed(element, "listOfModifiers", "modifierSpeciesReference")
                    ],
                    law,
                    local_parameters,
                )
            )


def parse_sbml(data: bytes) -> SbmlModel:
    """Read an SBML Level 3 document; raises :class:`SbmlError` (or :class:`NotLevel3`)."""
    try:
        root = parse(data)
    except XmlError as exc:
        raise SbmlError(str(exc)) from None
    return _Reader(root).read()


def sbml_level(data: bytes) -> tuple[str | None, str | None]:
    """The declared level and version of a (safe, well-formed) SBML document."""
    try:
        root = parse(data)
    except XmlError as exc:
        raise SbmlError(str(exc)) from None
    if local(root.tag) != "sbml":
        raise SbmlError("root element is not <sbml>")
    return root.get("level"), root.get("version")


__all__ = [
    "Compartment",
    "NotLevel3",
    "Parameter",
    "Reaction",
    "Rule",
    "SbmlError",
    "SbmlModel",
    "Species",
    "SpeciesRef",
    "UnitPart",
    "parse_sbml",
    "sbml_level",
]
