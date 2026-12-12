"""``modelDescription.xml`` of an FMU (FMI 2.0 and 3.0), read in the parent process.

Pure data (``defusedxml`` through :mod:`connectors.xmlsafe`, the FMU archive
through :mod:`connectors.zipsafe`): the interfaces an FMU offers, its variables
with causality, variability, type, unit and start value, the states (from the
derivative declarations), inputs and outputs. Nothing in the FMU is executed
here; :mod:`connectors.fmi.child` runs it in a lease.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gnn_connector.connectors import xmlsafe, zipsafe
from gnn_connector.connectors.xmlsafe import child, children, local

FMI2_TYPES = ("Real", "Integer", "Boolean", "String", "Enumeration")
FMI3_TYPES = (
    "Float32", "Float64", "Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Int64",
    "UInt64", "Boolean", "String", "Binary", "Enumeration", "Clock",
)  # fmt: skip
REAL = ("Real", "Float64", "Float32")
MAX_DESCRIPTION = 16 * 1024 * 1024


class DescriptionError(ValueError):
    """Not an FMU this reader accepts (code, message)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Variable:
    name: str
    value_reference: int
    type: str
    causality: str
    variability: str
    unit: str | None = None
    start: str | None = None
    derivative_of: int | None = None  # value reference (FMI 3) or 1-based index (FMI 2)
    dimensions: int = 0
    description: str | None = None


@dataclass
class Description:
    fmi_version: str
    model_name: str
    interfaces: list[str]
    variables: list[Variable] = field(default_factory=list)
    derivatives: list[Variable] = field(default_factory=list)
    outputs: list[Variable] = field(default_factory=list)
    event_indicators: int = 0
    default_experiment: dict[str, float] = field(default_factory=dict)
    units: dict[str, Any] = field(default_factory=dict)

    @property
    def fmi3(self) -> bool:
        return self.fmi_version.startswith("3")

    def by_name(self, name: str) -> Variable | None:
        return next((v for v in self.variables if v.name == name), None)

    def states(self) -> list[Variable]:
        out = []
        for derivative in self.derivatives:
            ref = derivative.derivative_of
            if ref is None:
                continue
            if self.fmi3:
                state = next((v for v in self.variables if v.value_reference == ref), None)
            else:
                state = self.variables[ref - 1] if 0 < ref <= len(self.variables) else None
            if state is not None:
                out.append(state)
        return out

    def inputs(self) -> list[Variable]:
        return [v for v in self.variables if v.causality == "input"]

    def summary(self) -> dict[str, Any]:
        return {
            "fmi_version": self.fmi_version,
            "model_name": self.model_name,
            "interfaces": self.interfaces,
            "states": [v.name for v in self.states()],
            "inputs": [v.name for v in self.inputs()],
            "outputs": [v.name for v in self.outputs],
            "parameters": [v.name for v in self.variables if v.causality == "parameter"],
            "event_indicators": self.event_indicators,
            **({"default_experiment": self.default_experiment} if self.default_experiment else {}),
        }


def _int(text: str | None, what: str) -> int:
    try:
        return int(str(text))
    except ValueError:
        raise DescriptionError("GC-FMI-002", f"{what}: {text!r} is not an integer") from None


def _variables2(root: Any) -> list[Variable]:
    out = []
    block = child(root, "ModelVariables")
    for scalar in children(block, "ScalarVariable") if block is not None else []:
        typed = next((c for c in scalar if local(c.tag) in FMI2_TYPES), None)
        if typed is None or not scalar.get("name"):
            raise DescriptionError("GC-FMI-002", "a ScalarVariable without name or type")
        out.append(
            Variable(
                name=str(scalar.get("name")),
                value_reference=_int(scalar.get("valueReference"), "valueReference"),
                type=local(typed.tag),
                causality=str(scalar.get("causality") or "local"),
                variability=str(scalar.get("variability") or "continuous"),
                unit=typed.get("unit"),
                start=typed.get("start"),
                derivative_of=_int(typed.get("derivative"), "derivative")
                if typed.get("derivative")
                else None,
                description=scalar.get("description"),
            )
        )
    return out


def _variables3(root: Any) -> list[Variable]:
    out = []
    block = child(root, "ModelVariables")
    for element in list(block) if block is not None else []:
        kind = local(element.tag)
        if kind not in FMI3_TYPES or not element.get("name"):
            raise DescriptionError("GC-FMI-002", f"model variable {kind!r} without name or type")
        out.append(
            Variable(
                name=str(element.get("name")),
                value_reference=_int(element.get("valueReference"), "valueReference"),
                type=kind,
                causality=str(element.get("causality") or "local"),
                variability=str(
                    element.get("variability")
                    or ("continuous" if kind.startswith("Float") else "discrete")
                ),
                unit=element.get("unit"),
                start=element.get("start"),
                derivative_of=_int(element.get("derivative"), "derivative")
                if element.get("derivative")
                else None,
                dimensions=len(children(element, "Dimension")),
                description=element.get("description"),
            )
        )
    return out


def read_description(data: bytes) -> Description:
    """The model description of an FMU archive (or of a bare ``modelDescription.xml``)."""
    if zipsafe.is_zip(data):
        package = zipsafe.open_package(data, max_member=MAX_DESCRIPTION)
        data = package.read("modelDescription.xml")
    root = xmlsafe.parse(data)
    if local(root.tag) != "fmiModelDescription":
        raise xmlsafe.XmlError("root element is not fmiModelDescription")
    version = str(root.get("fmiVersion") or "")
    if not (version.startswith("2.") or version.startswith("3.")):
        raise DescriptionError("UNSUPPORTED", f"FMI version {version!r}: only 2.0 and 3.0 are read")
    fmi3 = version.startswith("3")
    interfaces = [
        name
        for name in ("ModelExchange", "CoSimulation", "ScheduledExecution")
        if child(root, name) is not None
    ]
    variables = _variables3(root) if fmi3 else _variables2(root)
    by_vr = {v.value_reference: v for v in variables}
    structure = child(root, "ModelStructure")
    derivatives: list[Variable] = []
    outputs: list[Variable] = []
    indicators = _int(root.get("numberOfEventIndicators") or "0", "numberOfEventIndicators")
    if structure is not None:
        if fmi3:
            for element in structure:
                ref = _int(element.get("valueReference"), "valueReference")
                if ref not in by_vr:
                    raise DescriptionError("GC-FMI-002", f"ModelStructure names unknown {ref}")
                if local(element.tag) == "ContinuousStateDerivative":
                    derivatives.append(by_vr[ref])
                elif local(element.tag) == "Output":
                    outputs.append(by_vr[ref])
                elif local(element.tag) == "EventIndicator":
                    indicators += 1
        else:
            for tag, target in (("Derivatives", derivatives), ("Outputs", outputs)):
                block = child(structure, tag)
                for unknown in children(block, "Unknown") if block is not None else []:
                    index = _int(unknown.get("index"), "index")
                    if not 0 < index <= len(variables):
                        raise DescriptionError("GC-FMI-002", f"ModelStructure index {index}")
                    target.append(variables[index - 1])
    experiment = child(root, "DefaultExperiment")
    default = {}
    if experiment is not None:
        for key in ("startTime", "stopTime", "stepSize", "tolerance"):
            if experiment.get(key):
                try:
                    default[key] = float(str(experiment.get(key)))
                except ValueError:
                    raise DescriptionError("GC-FMI-002", f"DefaultExperiment {key}") from None
    return Description(
        fmi_version=version,
        model_name=str(root.get("modelName") or "FMU"),
        interfaces=interfaces,
        variables=variables,
        derivatives=derivatives,
        outputs=outputs,
        event_indicators=indicators,
        default_experiment=default,
    )
