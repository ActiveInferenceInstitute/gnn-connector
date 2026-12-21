"""``modelica.linearize``: Modelica models as linear state-space models, via OpenModelica (import).

Two inputs, one result (the continuous GNN family of :mod:`cir.linearize`):

* **OpenModelica's linear model** (``linearized_model.mo``, the Modelica dump
  of OMC's ``linearize``, frame ``linear_model_frame`` of
  ``OMCompiler/Compiler/Template/CodegenC.tpl``): ``parameter Integer n, m, p``,
  ``x0``, ``u0``, ``A``, ``B``, ``C``, ``D`` (row-major ``[a, b; c, d]`` or
  ``zeros(r, c)``), the ``'x_<name>'``/``'u_<name>'``/``'y_<name>'`` aliases and
  the equations ``der(x) = A * x + B * u; y = C * x + D * u;``. It is read as
  pure data: no OpenModelica is needed, names are kept. The dump supplies
  no absolute output offset. The zero reference for output deviations is
  marked as assumed in the operating point provenance and loss report.
* **A Modelica model** (``.mo``): OpenModelica (``omc``, the ``modelica`` tool,
  found on ``PATH`` or through ``GNN_CONNECTOR_MODELICA``) linearizes it in a
  lease (``linearize(Model, stopTime=...)``) and its dump is read as above.
  Without ``omc`` the import is ``unavailable``; the structural scan of the
  model's top-level declarations (parameters, inputs, outputs, states named by
  ``der(...)``, units) is returned in ``data.structure``, and with
  ``options.structure_only`` as a schema CIR without dynamics.

The structural scan reads only declarations of the form
``[parameter|constant|input|output] Real name(modifiers) = value "comment";``
in the first ``model`` class and ``der(name)`` occurrences; it does not parse
Modelica (equations, inheritance, connectors, nested classes are not read and
are reported). Nothing in a model is evaluated by this process.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir import linearize as lin
from gnn_connector.cir.graph import Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.schemabuild import SchemaBuilder, continuous, import_result
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.runtime import tools

ID = "modelica.linearize"
MAX_BYTES = 4 * 1024 * 1024
MAX_STATES = 2_000
DEFAULT_NOISE = {
    "q": 1e-6,
    "r": 1e-4,
    "q_kind": "discrete",
    "prior_cov": 1.0,
    "basis": "modelica.linearize default: a Modelica model declares no noise",
}
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_IDENT = r"[A-Za-z_]\w*"

MODELICA = tools.MODELICA


class ModelicaError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def strip_comments(text: str) -> str:
    """Modelica ``//`` and ``/* */`` comments removed; string literals kept."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i : j + 1])
            i = j + 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise ModelicaError("GC-MODELICA-001", "unterminated block comment")
            i = j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


# --------------------------------------------------------- OpenModelica's dump
@dataclass
class LinearDump:
    name: str
    dump_hash: str
    x0: list[float]
    u0: list[float]
    a: list[list[float]]
    b: list[list[float]]
    c: list[list[float]]
    d: list[list[float]]
    states: list[str]
    inputs: list[str]
    outputs: list[str]
    recovery: int = 0


def _matrix(text: str, rows: int, cols: int, name: str) -> list[list[float]]:
    text = text.strip()
    if re.fullmatch(r"zeros\(\s*\w+\s*,\s*\w+\s*\)", text):
        return [[0.0] * cols for _ in range(rows)]
    if not (text.startswith("[") and text.endswith("]")):
        raise ModelicaError("GC-MODELICA-002", f"{name}: not a matrix literal")
    body = text[1:-1].strip()
    out = []
    for row in body.split(";") if body else []:
        values = [v.strip() for v in row.split(",")]
        if not all(re.fullmatch(_NUMBER, v) for v in values):
            raise ModelicaError("GC-MODELICA-002", f"{name}: non-numeric entry in {row.strip()!r}")
        out.append([float(v) for v in values])
    if len(out) != rows or any(len(r) != cols for r in out):
        raise ModelicaError("GC-MODELICA-002", f"{name}: expected {rows} x {cols}")
    return out


def _vector(text: str, size: int, name: str) -> list[float]:
    text = text.strip()
    if re.fullmatch(r"zeros\(\s*\w+\s*\)", text):
        return [0.0] * size
    if not (text.startswith("{") and text.endswith("}")):
        raise ModelicaError("GC-MODELICA-002", f"{name}: not a vector literal")
    values = [v.strip() for v in text[1:-1].split(",") if v.strip()]
    if len(values) != size or not all(re.fullmatch(_NUMBER, v) for v in values):
        raise ModelicaError("GC-MODELICA-002", f"{name}: expected {size} numbers")
    return [float(v) for v in values]


def read_dump(text: str) -> LinearDump:
    """OpenModelica's ``linearized_model.mo`` (with or without data recovery)."""
    dump_hash = sha256_bytes(text.encode("utf-8"))
    text = strip_comments(text)
    head = re.match(r'\s*model\s+linearized_model\s*(?:"(?P<name>[^"]*)")?', text)
    if head is None:
        raise ModelicaError("GC-MODELICA-002", "not an OpenModelica linearized_model")
    sizes = {
        k: int(v) for k, v in re.findall(r"parameter\s+Integer\s+(n|m|p|nz)\s*=\s*(\d+)", text)
    }
    if any(k not in sizes or sizes[k] > MAX_STATES for k in ("n", "m", "p")):
        raise ModelicaError("GC-MODELICA-002", "missing or oversized n, m, p")
    n, m, p = sizes["n"], sizes["m"], sizes["p"]

    def value(name: str, *dimensions: str) -> str:
        dims = r"\s*,\s*".join(dimensions)
        found = re.search(
            rf"parameter\s+Real\s+{name}\s*\[\s*{dims}\s*\]\s*=\s*"
            r"(?P<v>\[[^\]]*\]|\{[^}]*\}|zeros\([^)]*\))\s*;",
            text,
        )
        if found is None:
            raise ModelicaError("GC-MODELICA-002", f"no parameter {name}")
        literal = found.group("v")
        if literal.startswith("zeros("):
            args = [part.strip() for part in literal[6:-1].split(",")]
            actual = [int(arg) if arg.isdecimal() else sizes.get(arg) for arg in args]
            expected = [sizes[key] for key in dimensions]
            if actual != expected:
                raise ModelicaError("GC-MODELICA-002", f"{name}: {literal} must match {expected}")
        return literal

    eqs = " ".join(text.split("equation", 1)[1].split()) if "equation" in text else ""
    if "der(x) = A * x + B * u;" not in eqs or "y = C * x + D * u;" not in eqs:
        raise ModelicaError("GC-MODELICA-002", "the linear equations are not OpenModelica's")
    aliases: dict[str, dict[int, str]] = {"x": {}, "u": {}, "y": {}, "z": {}}
    for kind, name, index in re.findall(
        r"Real\s+'([xuyz])_((?:[^'\\]|\\.)*)'\s*=\s*[xuyz]\[(\d+)\]\s*;", text
    ):
        aliases[kind][int(index)] = name

    def names(kind: str, size: int) -> list[str]:
        return [aliases[kind].get(i, f"{kind}[{i}]") for i in range(1, size + 1)]

    return LinearDump(
        name=head.group("name") or "linearized_model",
        dump_hash=dump_hash,
        x0=_vector(value("x0", "n"), n, "x0"),
        u0=_vector(value("u0", "m"), m, "u0"),
        a=_matrix(value("A", "n", "n"), n, n, "A"),
        b=_matrix(value("B", "n", "m"), n, m, "B"),
        c=_matrix(value("C", "p", "n"), p, n, "C"),
        d=_matrix(value("D", "p", "m"), p, m, "D"),
        states=names("x", n),
        inputs=names("u", m),
        outputs=names("y", p),
        recovery=sizes.get("nz", 0),
    )


# ------------------------------------------------------------- structural scan
@dataclass
class Declaration:
    name: str
    prefix: str
    unit: str | None = None
    start: float | None = None
    value: float | None = None
    description: str | None = None


@dataclass
class Structure:
    model: str
    declarations: list[Declaration] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    unread: int = 0

    def to_dict(self) -> dict[str, Any]:
        def pick(prefix: str) -> list[str]:
            return [d.name for d in self.declarations if d.prefix == prefix]

        return {
            "model": self.model,
            "parameters": pick("parameter") + pick("constant"),
            "inputs": pick("input"),
            "outputs": pick("output"),
            "states": self.states,
            "unread_statements": self.unread,
        }


_DECL = re.compile(
    rf"^(?P<prefix>(?:parameter|constant|input|output)\s+)?Real\s+(?P<name>{_IDENT})\s*"
    rf'(?:\((?P<mods>[^()]*)\))?\s*(?:=\s*(?P<value>{_NUMBER}))?\s*(?:"(?P<doc>[^"]*)")?\s*$'
)


def _modifier(mods: str, key: str) -> str | None:
    found = re.search(rf"\b{key}\s*=\s*(\"[^\"]*\"|{_NUMBER})", mods)
    return found.group(1).strip('"') if found else None


def scan(text: str) -> Structure:
    text = strip_comments(text)
    head = re.search(rf"\bmodel\s+(?P<name>{_IDENT})\b", text)
    if head is None:
        raise ModelicaError("UNSUPPORTED", "no model class in the document")
    name = head.group("name")
    end = re.search(rf"\bend\s+{name}\s*;", text[head.end() :])
    if end is None:
        raise ModelicaError("GC-MODELICA-001", f"model {name} has no end {name};")
    body = text[head.end() : head.end() + end.start()]
    body = re.sub(r'^\s*"[^"]*"', "", body)  # the class comment
    sections = re.split(r"\b(?:initial\s+)?(?:equation|algorithm)\b", body)
    structure = Structure(name)
    for statement in sections[0].split(";"):
        statement = " ".join(statement.split())
        if not statement or statement in ("public", "protected"):
            continue
        statement = re.sub(r"^(?:public|protected)\s+", "", statement)
        found = _DECL.match(statement)
        if found is None:
            structure.unread += 1
            continue
        mods = found.group("mods") or ""
        start = _modifier(mods, "start")
        structure.declarations.append(
            Declaration(
                name=found.group("name"),
                prefix=(found.group("prefix") or "").strip() or "variable",
                unit=_modifier(mods, "unit"),
                start=float(start) if start is not None else None,
                value=float(found.group("value")) if found.group("value") else None,
                description=found.group("doc"),
            )
        )
    equations = " ".join(sections[1:])
    structure.states = list(dict.fromkeys(re.findall(rf"\bder\(\s*({_IDENT})\s*\)", equations)))
    return structure


# ---------------------------------------------------------------- the connector
class ModelicaLinearizeConnector(Connector):
    """Import of OpenModelica linearizations (``modelica.linearize.yaml``)."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Admission precedes reading the file. Only source linearization needs omc.
        return evaluate(self.manifest, request, missing_tools=[])

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            if len(src.data) > MAX_BYTES:
                raise ModelicaError("GC-MODELICA-001", f"over {MAX_BYTES} bytes (GC-PRF-001)")
            text = src.data.decode("utf-8")
        except UnicodeDecodeError:
            return self._failed(ModelicaError("GC-MODELICA-001", "not UTF-8 text"), src)
        except ModelicaError as exc:
            return self._failed(exc, src)
        try:
            if re.match(r"\s*model\s+linearized_model\b", strip_comments(text)):
                return self._linear(read_dump(text), None, src, params, {})
            structure = scan(text)
            if params.get("structure_only"):
                return self._structural(structure, src)
            dump, record = self._run_omc(text, structure, params)
            if dump is None:
                return OperationResult(
                    "import",
                    self.id,
                    Outcome.UNAVAILABLE,
                    reasons=[
                        "OpenModelica's omc not found: set GNN_CONNECTOR_MODELICA or put omc on "
                        "PATH, or pass structure_only for a declaration scan"
                    ],
                    inputs=[src.ref()],
                    data={"structure": structure.to_dict()},
                )
            return self._linear(dump, structure, src, params, record)
        except ModelicaError as exc:
            if exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("import", self.id, str(exc))
            return self._failed(exc, src)
        except lin.LinearizationError as exc:
            return self._failed(ModelicaError("GC-MODELICA-003", str(exc)), src)

    def _failed(self, exc: ModelicaError, src: Source) -> OperationResult:
        return OperationResult.failed(
            "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
        )

    def _run_omc(
        self, text: str, structure: Structure, params: Mapping[str, Any]
    ) -> tuple[LinearDump | None, dict[str, Any]]:
        stop = float(params.get("stop_time", 0.0))
        # An unconditional linearize after a failed load can trigger package lookup.
        script = (
            'if setCommandLineOptions("--loadMissingLibraries=false") then\n'
            '  if loadFile("model.mo", uses=false) then\n'
            f"    linearize({structure.model}, stopTime={stop!r});\n"
            "  end if;\n"
            "end if;\n"
            "getErrorString();\n"
        )
        run = tools.run(
            MODELICA,
            ["linearize.mos"],
            inputs={"model.mo": text.encode("utf-8"), "linearize.mos": script.encode("utf-8")},
            outputs=["linearized_model.mo"],
        )
        if run.outcome is Outcome.UNAVAILABLE:
            return None, {}
        produced = run.files.get("linearized_model.mo")
        if run.outcome is not Outcome.OK or run.exit_code != 0 or produced is None:
            detail = run.problem() or f"exit {run.exit_code}: {(run.stdout + run.stderr)[-400:]}"
            raise ModelicaError("GC-MODELICA-004", f"OpenModelica did not linearize: {detail}")
        try:
            dump = read_dump(produced.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ModelicaError("GC-MODELICA-004", "OpenModelica dump is not UTF-8") from exc
        record = tools.tool_record(MODELICA, run.location) if run.location else {}
        return dump, record

    def _linear(
        self,
        dump: LinearDump,
        structure: Structure | None,
        src: Source,
        params: Mapping[str, Any],
        record: dict[str, Any],
    ) -> OperationResult:
        noise_raw = {**DEFAULT_NOISE, **(params.get("noise") or {})}
        noise = lin.NoiseAssumption(
            q=noise_raw["q"],
            r=noise_raw["r"],
            basis=str(noise_raw["basis"]),
            q_kind=str(noise_raw["q_kind"]),
            prior_cov=noise_raw["prior_cov"],
        )
        if not dump.states:
            raise ModelicaError("UNSUPPORTED", "the linear model has no states")
        model = lin.linearize(
            dump.a,
            dump.b if dump.inputs else None,
            dump.c if dump.outputs else None,
            dump.d if dump.inputs and dump.outputs else None,
            x0=dump.x0,
            u0=dump.u0,
            dt=float(params.get("dt", 0.1)),
            noise=noise,
        )
        graph = lin.to_cir(model, Origin(self.id, src.hash), dump.name)
        units = {d.name: d.unit for d in structure.declarations if d.unit} if structure else {}

        def named(names: list[str]) -> list[dict[str, Any]]:
            return [{"name": n, **({"unit": units[n]} if n in units else {})} for n in names]

        graph.metadata["linearization"]["names"] = {
            "x": named(dump.states),
            "u": named(dump.inputs),
            "y": named(dump.outputs or dump.states),
        }
        graph.metadata["linearization"]["jacobian"] = "OpenModelica linearize (symbolic Jacobians)"
        graph.metadata["modelica"] = {
            "model": dump.name,
            "continuous_matrices": {"A": dump.a, "B": dump.b, "C": dump.c, "D": dump.d},
            **({"structure": structure.to_dict()} if structure else {}),
        }
        for var, names in (("x", dump.states), ("u", dump.inputs), ("y", dump.outputs)):
            if f"v:{var}" in graph.nodes and names:
                graph.nodes[f"v:{var}"].attrs["components"] = list(names)
        graph.loss.append(
            LossItem(
                "LOSS-MODELICA-DRIFT",
                LossSeverity.INFO,
                "OpenModelica's dump carries no f(x0, u0): the point is taken as an equilibrium "
                "(no drift column)",
            )
        )
        if dump.recovery:
            graph.loss.append(
                LossItem(
                    "LOSS-MODELICA-RECOVERY",
                    LossSeverity.INFO,
                    f"{dump.recovery} data-recovery variable(s) (Cz, Dz) not modeled",
                )
            )
        if dump.outputs:
            # C and D describe deviations. Distinct absolute outputs can share the same dump.
            provenance = {
                "x0": "openmodelica-dump",
                "u0": "openmodelica-dump",
                "y0": "assumed-zero",
            }
            graph.metadata["linearization"]["operating_point_provenance"] = provenance
            graph.metadata["sections"][lin.SECTION] += (
                "\n- operating_point_provenance: " + json.dumps(provenance, sort_keys=True)
            )
            graph.loss.append(
                LossItem(
                    "LOSS-MODELICA-OUTPUT-OFFSET-ASSUMED",
                    LossSeverity.WARN,
                    "OpenModelica's dump omits the absolute output offset y0. "
                    "Zero is a placeholder for output deviations.",
                    scope="v:y",
                )
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(graph.loss))
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            tools=[record] if record else [],
            data={
                "source": "openmodelica-dump" if structure is None else "openmodelica-run",
                "dump_hash": dump.dump_hash,
                **({"tool": record} if record else {}),
                "states": dump.states,
                "inputs": dump.inputs,
                "outputs": dump.outputs,
            },
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _structural(self, structure: Structure, src: Source) -> OperationResult:
        builder = SchemaBuilder(Origin(self.id, src.hash))
        roles = {"parameter": Role.PARAMETER, "constant": Role.PARAMETER, "input": Role.ACTION,
                 "output": Role.OBSERVATION}  # fmt: skip
        for decl in structure.declarations:
            role = roles.get(
                decl.prefix, Role.HIDDEN_STATE if decl.name in structure.states else None
            )
            if role is None:
                builder.lose(
                    "LOSS-MODELICA-ALGEBRAIC", LossSeverity.INFO, "algebraic variable", decl.name
                )
                continue
            attrs: dict[str, Any] = {"modelica_prefix": decl.prefix}
            for key in ("start", "value", "description"):
                if getattr(decl, key) is not None:
                    attrs[key] = getattr(decl, key)
            builder.variable(decl.name, role, continuous(), attrs, unit=decl.unit)
        missing = [s for s in structure.states if s not in {d.name for d in structure.declarations}]
        if missing:
            builder.lose(
                "LOSS-MODELICA-UNREAD",
                LossSeverity.WARN,
                "states without a scanned declaration",
                missing,
            )
        builder.lose(
            "LOSS-MODELICA-EQUATIONS",
            LossSeverity.WARN,
            "equations not imported: the dynamics need OpenModelica's linearization",
            structure.model,
        )
        if structure.unread:
            builder.lose(
                "LOSS-MODELICA-UNREAD",
                LossSeverity.WARN,
                f"{structure.unread} declaration(s) outside the scanned form not read",
            )
        builder.finish(
            {"model_name": structure.model, "model_kind": "continuous",
             "modelica": {"structure": structure.to_dict()}},
            ["dynamics: F, G, H from OpenModelica's linearization (omc not run)"],
        )  # fmt: skip
        return import_result(
            self.id, self.claimed_level("import"), src, builder, {"structure": structure.to_dict()}
        )
