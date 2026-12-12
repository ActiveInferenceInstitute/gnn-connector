"""PEtab 1 problem files: the YAML file (checked against the vendored schema) and TSV tables.

Only the standard library, ``pyyaml`` and ``jsonschema`` are used. The YAML file
is composed first and refused when alias expansion would visit more than
:data:`MAX_YAML_NODES` nodes; files it names are resolved only from the
``files`` the caller passes or below ``base_dir`` (no URLs, no absolute paths,
no ``..``), each under :data:`MAX_FILE_BYTES`.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from jsonschema import Draft6Validator

from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio.formula import FormulaError, parse_formula

SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "vendor" / "petab" / "petab_schema_v1.yaml"
)
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_ROWS = 1_000_000
MAX_YAML_NODES = 100_000
PETAB_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PLACEHOLDER = re.compile(r"^(observable|noise)Parameter(\d+)_(\w+)$")
PRIORS = {
    "uniform",
    "normal",
    "laplace",
    "logNormal",
    "logLaplace",
    "parameterScaleUniform",
    "parameterScaleNormal",
    "parameterScaleLaplace",
}


class PetabError(ValueError):
    """A PEtab problem that cannot be read (``unsupported``: valid but not handled)."""

    def __init__(self, message: str, *, unsupported: bool = False) -> None:
        super().__init__(message)
        self.unsupported = unsupported


def _schema() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(SCHEMA_PATH.read_text(encoding="utf-8"))
    return data


def load_yaml(data: bytes) -> Any:
    """``yaml.safe_load`` after checking that alias expansion stays small."""
    try:
        text = data.decode("utf-8")
        node = yaml.compose(text, Loader=yaml.SafeLoader)
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PetabError(f"not a YAML document: {exc}") from None
    seen, stack = 0, [node] if node is not None else []
    while stack:
        current = stack.pop()
        seen += 1
        if seen > MAX_YAML_NODES:
            raise PetabError(f"YAML expands to more than {MAX_YAML_NODES} nodes (GC-PRF-001)")
        if isinstance(current, yaml.SequenceNode):
            stack.extend(current.value)
        elif isinstance(current, yaml.MappingNode):
            for key, value in current.value:
                stack.extend((key, value))
    return yaml.safe_load(text)


def check_problem(document: Any) -> list[str]:
    """Problems of a PEtab 1 YAML document against the vendored schema."""
    if not isinstance(document, dict):
        return ["the problem file is not a YAML mapping"]
    validator = Draft6Validator(_schema())
    return sorted(
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message}"
        for error in validator.iter_errors(document)
    )


class Files:
    """Files a problem names: from ``files`` (name -> bytes), else below ``base_dir``."""

    def __init__(self, files: Mapping[str, bytes] | None, base_dir: Path | None) -> None:
        self.files = dict(files or {})
        self.base = Path(base_dir).resolve() if base_dir is not None else None

    def read(self, name: str) -> bytes:
        if re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*://", name):
            raise PetabError(f"{name}: remote files are not fetched (network: none)")
        pure = PurePosixPath(name)
        if pure.is_absolute() or ".." in pure.parts or "\\" in name:
            raise PetabError(f"{name}: file names must stay below the problem directory")
        if name in self.files:
            data = self.files[name]
        elif self.base is not None:
            path = (self.base / pure).resolve()
            if not path.is_relative_to(self.base) or not path.is_file():
                raise PetabError(f"{name}: not a file below {self.base}")
            if path.stat().st_size > MAX_FILE_BYTES:
                raise PetabError(f"{name}: larger than {MAX_FILE_BYTES} bytes (GC-PRF-001)")
            data = path.read_bytes()
        else:
            raise PetabError(f"{name}: not provided (pass files or base_dir)")
        if len(data) > MAX_FILE_BYTES:
            raise PetabError(f"{name}: larger than {MAX_FILE_BYTES} bytes (GC-PRF-001)")
        return data


def read_tsv(data: bytes, name: str, required: tuple[str, ...]) -> list[dict[str, str]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PetabError(f"{name}: not UTF-8: {exc}") from None
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    header = [h.strip() for h in reader.fieldnames or []]
    missing = [c for c in required if c not in header]
    if missing:
        raise PetabError(f"{name}: missing column(s) {', '.join(missing)}")
    if len(set(header)) != len(header):
        raise PetabError(f"{name}: duplicate columns")
    rows: list[dict[str, str]] = []
    for row in reader:
        if None in row:
            raise PetabError(f"{name} line {reader.line_num}: more fields than columns")
        rows.append({k.strip(): (v or "").strip() for k, v in row.items() if k is not None})
        if len(rows) > MAX_ROWS:
            raise PetabError(f"{name}: more than {MAX_ROWS} rows (GC-PRF-001)")
    return rows


def number(value: str, what: str) -> float:
    text = value.strip()
    if text.lower() in ("inf", "+inf"):
        return math.inf
    if text.lower() == "-inf":
        return -math.inf
    try:
        return float(text)
    except ValueError:
        raise PetabError(f"{what}: {value!r} is not a number") from None


def _formula(text: str, what: str) -> ex.Expr:
    try:
        return parse_formula(text)
    except (FormulaError, ex.ExprError) as exc:
        raise PetabError(f"{what}: {exc}") from None


@dataclass
class Observable:
    id: str
    name: str | None
    formula_text: str
    formula: ex.Expr
    transformation: str
    noise_text: str
    noise: ex.Expr
    distribution: str


@dataclass
class Parameter:
    id: str
    name: str | None
    scale: str
    lower: float | None
    upper: float | None
    nominal: float | None
    estimate: bool
    prior: dict[str, Any] | None
    initialization_prior: dict[str, Any] | None

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "scale": self.scale,
            "estimate": self.estimate,
            "nominal": self.nominal,
            "bounds": [self.lower, self.upper],
        }
        if self.name:
            out["name"] = self.name
        if self.prior:
            out["objective_prior"] = self.prior
        if self.initialization_prior:
            out["initialization_prior"] = self.initialization_prior
        return out


@dataclass
class Measurement:
    row: int
    observable: str
    condition: str
    preequilibration: str | None
    value: float
    time: float
    observable_parameters: list[str]
    noise_parameters: list[str]
    raw: dict[str, str]


@dataclass
class Problem:
    observables: dict[str, Observable] = field(default_factory=dict)
    parameters: dict[str, Parameter] = field(default_factory=dict)
    conditions: dict[str, dict[str, str]] = field(default_factory=dict)
    measurements: list[Measurement] = field(default_factory=list)
    sbml_name: str | None = None
    sbml: bytes | None = None
    visualization: list[str] = field(default_factory=list)
    extra_columns: dict[str, list[str]] = field(default_factory=dict)


def read_observables(rows: list[dict[str, str]], name: str) -> dict[str, Observable]:
    out: dict[str, Observable] = {}
    for row in rows:
        ident = row["observableId"]
        if not PETAB_ID.match(ident) or ident in out:
            raise PetabError(f"{name}: bad or duplicate observableId {ident!r}")
        transformation = row.get("observableTransformation") or "lin"
        distribution = row.get("noiseDistribution") or "normal"
        if transformation not in ("lin", "log", "log10"):
            raise PetabError(f"{ident}: observableTransformation {transformation!r}")
        if distribution not in ("normal", "laplace"):
            raise PetabError(f"{ident}: noiseDistribution {distribution!r}")
        out[ident] = Observable(
            ident,
            row.get("observableName") or None,
            row["observableFormula"],
            _formula(row["observableFormula"], f"{ident} observableFormula"),
            transformation,
            row["noiseFormula"],
            _formula(row["noiseFormula"], f"{ident} noiseFormula"),
            distribution,
        )
    return out


def _prior(row: dict[str, str], kind: str, ident: str) -> dict[str, Any] | None:
    prior_type = row.get(f"{kind}PriorType") or ""
    params = row.get(f"{kind}PriorParameters") or ""
    if not prior_type:
        return None
    if prior_type not in PRIORS:
        raise PetabError(f"{ident}: {kind}PriorType {prior_type!r} is not a PEtab prior")
    values = (
        [number(v, f"{ident} {kind}PriorParameters") for v in params.split(";")] if params else []
    )
    if params and len(values) != 2:
        raise PetabError(f"{ident}: {kind}PriorParameters needs two values")
    return {"type": prior_type, "parameters": values}


def read_parameters(rows: list[dict[str, str]], name: str) -> dict[str, Parameter]:
    out: dict[str, Parameter] = {}
    for row in rows:
        ident = row["parameterId"]
        if not PETAB_ID.match(ident) or ident in out:
            raise PetabError(f"{name}: bad or duplicate parameterId {ident!r}")
        scale = row["parameterScale"]
        if scale not in ("lin", "log", "log10"):
            raise PetabError(f"{ident}: parameterScale {scale!r}")
        estimate = row["estimate"]
        if estimate not in ("0", "1"):
            raise PetabError(f"{ident}: estimate must be 0 or 1")

        def optional(column: str, row: dict[str, str] = row, ident: str = ident) -> float | None:
            value = row.get(column) or ""
            return number(value, f"{ident} {column}") if value else None

        nominal = optional("nominalValue")
        if estimate == "0" and nominal is None:
            raise PetabError(f"{ident}: nominalValue is required when estimate is 0")
        out[ident] = Parameter(
            ident,
            row.get("parameterName") or None,
            scale,
            optional("lowerBound"),
            optional("upperBound"),
            nominal,
            estimate == "1",
            _prior(row, "objective", ident),
            _prior(row, "initialization", ident),
        )
    return out


def read_measurements(rows: list[dict[str, str]], name: str) -> list[Measurement]:
    out = []
    for index, row in enumerate(rows):
        where = f"{name} row {index + 1}"
        params = row.get("observableParameters") or ""
        noise = row.get("noiseParameters") or ""
        out.append(
            Measurement(
                index,
                row["observableId"],
                row["simulationConditionId"],
                row.get("preequilibrationConditionId") or None,
                number(row["measurement"], f"{where} measurement"),
                number(row["time"], f"{where} time"),
                params.split(";") if params else [],
                noise.split(";") if noise else [],
                row,
            )
        )
    return out


def read_problem(data: bytes, files: Files, *, with_model: bool = True) -> tuple[Problem, Any]:
    document = load_yaml(data)
    problems = check_problem(document)
    if problems:
        raise PetabError("not a PEtab 1 problem file: " + "; ".join(problems))
    if int(document["format_version"]) != 1:
        raise PetabError(f"PEtab format_version {document['format_version']}", unsupported=True)
    if len(document["problems"]) != 1:
        raise PetabError("only problems with one model are read", unsupported=True)
    part = document["problems"][0]
    out = Problem()
    parameter_files = document["parameter_file"]
    for parameter_file in (
        [parameter_files] if isinstance(parameter_files, str) else parameter_files
    ):
        rows = read_tsv(files.read(str(parameter_file)), str(parameter_file), _PARAMETER_COLUMNS)
        out.parameters.update(read_parameters(rows, str(parameter_file)))
    for observable_file in part["observable_files"]:
        rows = read_tsv(files.read(observable_file), observable_file, _OBSERVABLE_COLUMNS)
        out.observables.update(read_observables(rows, observable_file))
    for condition_file in part["condition_files"]:
        for row in read_tsv(files.read(condition_file), condition_file, ("conditionId",)):
            out.conditions[row["conditionId"]] = row
    for measurement_file in part["measurement_files"]:
        rows = read_tsv(files.read(measurement_file), measurement_file, _MEASUREMENT_COLUMNS)
        out.measurements.extend(read_measurements(rows, measurement_file))
        extra = sorted(set(rows[0]) - set(_MEASUREMENT_ALL)) if rows else []
        if extra:
            out.extra_columns[measurement_file] = extra
    out.visualization = list(part.get("visualization_files") or [])
    sbml_files = part["sbml_files"]
    if len(sbml_files) != 1:
        raise PetabError("a problem must name exactly one SBML model", unsupported=True)
    out.sbml_name = sbml_files[0]
    if with_model:
        out.sbml = files.read(sbml_files[0])
    for measurement in out.measurements:
        if measurement.observable not in out.observables:
            raise PetabError(f"measurement of unknown observable {measurement.observable!r}")
        for condition in (measurement.condition, measurement.preequilibration):
            if condition is not None and condition not in out.conditions:
                raise PetabError(f"measurement under unknown condition {condition!r}")
    return out, document


_PARAMETER_COLUMNS = ("parameterId", "parameterScale", "estimate")
_OBSERVABLE_COLUMNS = ("observableId", "observableFormula", "noiseFormula")
_MEASUREMENT_COLUMNS = ("observableId", "simulationConditionId", "measurement", "time")
_MEASUREMENT_ALL = (
    *_MEASUREMENT_COLUMNS,
    "preequilibrationConditionId",
    "observableParameters",
    "noiseParameters",
    "datasetId",
    "replicateId",
)


def placeholders(problem: Problem, observable: str, condition: str) -> dict[str, str]:
    """``observableParameter<n>_<id>`` and ``noiseParameter<n>_<id>`` -> the value text
    the measurement table gives them (the first row of ``observable`` under ``condition``)."""
    for m in problem.measurements:
        if m.observable == observable and m.condition == condition:
            out = {
                f"observableParameter{i}_{observable}": v
                for i, v in enumerate(m.observable_parameters, start=1)
            }
            out |= {
                f"noiseParameter{i}_{observable}": v
                for i, v in enumerate(m.noise_parameters, start=1)
            }
            return out
    return {}


def overrides_vary(problem: Problem, observable: str, condition: str) -> bool:
    rows = [
        (tuple(m.observable_parameters), tuple(m.noise_parameters))
        for m in problem.measurements
        if m.observable == observable and m.condition == condition
    ]
    return len(set(rows)) > 1
