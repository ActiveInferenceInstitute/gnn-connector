"""``fmi.fmu``: FMUs (FMI 2.0/3.0) as linearized continuous models and as co-simulation plants.

* **import** (P1): an FMU with a model-exchange interface is linearized around
  an operating point. The pinned FMPy (``tools.FMI``) runs the FMU in a lease
  (:mod:`connectors.fmi.child`): central finite differences of the state
  derivatives and outputs give ``A``, ``B``, ``C``, ``D``; RK4 trajectories of
  the FMU's own derivatives from perturbed states measure the validity of the
  linear prediction. The linearization service (:mod:`cir.linearize`)
  discretizes them (zero-order hold, ``options.dt``) into the continuous GNN
  family with a declared noise assumption; state, input and output names and
  units are kept in ``metadata.linearization.names``.
* **step** (P6): one co-simulation step of ``session["step_size"]`` with the
  given input values; the session carries the input history and every call
  replays it from the start in a fresh lease, so a step is deterministic and
  needs no FMU state between processes. Values are exchanged, nothing else.

FMUs contain native binaries from third parties: they run only in leases (no
network, CPU, memory and wall-clock limits), and only when their sha256 is
listed in ``trusted_sha256`` (``Options.params`` for import, the session for
step); any other FMU is ``refused``. The model description is read in the
parent with ``defusedxml`` from a size-capped, path-checked archive.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from gnn_connector.cir import linearize as lin
from gnn_connector.cir.graph import Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe, zipsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.fmi.description import (
    REAL,
    Description,
    DescriptionError,
    read_description,
)
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.sources import DEFAULT_MAX_BYTES, InputError
from gnn_connector.runtime import tools

ID = "fmi.fmu"
CHILD = Path(__file__).with_name("child.py")
SCHEMA = "gnn-connector/fmi-tool/v1"
DEFAULT_NOISE = {
    "q": 1e-6,
    "r": 1e-4,
    "q_kind": "discrete",
    "prior_cov": 1.0,
    "basis": "fmi.fmu default: an FMU declares no noise model",
}
MAX_HISTORY = 100_000


class FmiError(ValueError):
    def __init__(self, code: str, message: str, outcome: Outcome = Outcome.FAILED) -> None:
        super().__init__(message)
        self.code, self.outcome = code, outcome


def _digest(data: bytes) -> str:
    return sha256_bytes(data).split(":", 1)[1]


def check_trusted(data: bytes, trusted: Any) -> str:
    """The FMU's sha256 when it is listed in ``trusted`` (refused otherwise)."""
    digest = _digest(data)
    listed = [trusted] if isinstance(trusted, str) else list(trusted or [])
    if digest not in [str(t).removeprefix("sha256:") for t in listed]:
        raise FmiError(
            "GC-FMI-003",
            f"FMU sha256 {digest} is not trusted: FMUs carry native code and run only when "
            "their hash is listed in trusted_sha256",
            Outcome.REFUSED,
        )
    return digest


def describe_fmu(data: bytes) -> Description:
    try:
        return read_description(data)
    except zipsafe.ZipError as exc:
        raise FmiError("GC-FMI-001", str(exc), Outcome.REFUSED) from None
    except xmlsafe.XmlError as exc:
        raise FmiError("GC-FMI-001", str(exc)) from None
    except DescriptionError as exc:
        if exc.code == "UNSUPPORTED":
            raise FmiError("GC-FMI-002", str(exc), Outcome.UNSUPPORTED) from None
        raise FmiError(exc.code, str(exc)) from None


def run_child(request: dict[str, Any], fmu: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the FMPy probe in a lease; (its JSON body, the tool record)."""
    run = tools.run(
        tools.FMI,
        ["-I", "fmi_child.py", "request.json"],
        inputs={
            "fmi_child.py": CHILD.read_bytes(),
            "request.json": json.dumps({**request, "fmu": "model.fmu"}, sort_keys=True).encode(),
            "model.fmu": fmu,
        },
    )
    if run.outcome is Outcome.UNAVAILABLE:
        raise FmiError("GC-FMI-004", str(run.problem()), Outcome.UNAVAILABLE)
    if run.outcome is not Outcome.OK or run.exit_code != 0:
        raise FmiError("GC-FMI-005", f"FMPy did not run: {run.problem() or run.stderr[-400:]}")
    try:
        body = json.loads(run.stdout)
    except ValueError:
        raise FmiError("GC-FMI-005", "FMPy printed no JSON document") from None
    if not isinstance(body, dict) or body.get("schema") != SCHEMA:
        raise FmiError("GC-FMI-005", "unexpected FMPy probe output")
    if body.get("error"):
        raise FmiError("GC-FMI-005", f"the FMU failed: {body['error']}")
    if run.location is None:  # pragma: no cover - a run that produced output has a location
        raise FmiError("GC-FMI-005", "FMPy location unknown")
    return body, tools.tool_record(tools.FMI, run.location)


def _validity(model: lin.LinearModel, probe: Mapping[str, Any]) -> dict[str, Any]:
    """The service's validity metric over the FMU's own RK4 trajectories."""
    radius = float(probe["radius"])
    worst = 0.0
    for path in probe["trajectories"]:
        axis, sign = int(path["axis"]), float(path["sign"])
        linear = [sign * radius if i == axis else 0.0 for i in range(model.n)]
        for state in path["states"]:
            linear = model.predict(linear)
            truth = [a - b for a, b in zip(state, model.x0, strict=True)]
            gap = math.dist(truth, linear)
            worst = max(worst, gap / max(math.hypot(*truth), radius))
    return {
        "radius": radius,
        "horizon_steps": int(probe["horizon"]),
        "horizon_s": int(probe["horizon"]) * model.dt,
        "samples": len(probe["trajectories"]),
        "reference": f"RK4 of the FMU's derivatives, {probe['substeps']} substeps per interval",
        "max_relative_error": worst,
    }


class FmiFmuConnector(Connector):
    """Import (linearization) and step (co-simulation) of FMUs (``fmi.fmu.yaml``)."""

    # -- import -----------------------------------------------------------------
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            description = describe_fmu(src.data)
            if "ModelExchange" not in description.interfaces:
                raise FmiError(
                    "GC-FMI-002",
                    "linearization needs the model-exchange interface",
                    Outcome.UNSUPPORTED,
                )
            if not description.derivatives:
                raise FmiError(
                    "GC-FMI-002", "the FMU has no continuous states", Outcome.UNSUPPORTED
                )
            self._known(description, params)
            check_trusted(src.data, params.get("trusted_sha256"))
            dt = float(params.get("dt", 0.1))
            validity = params.get("validity") or {}
            request = {
                "mode": "linearize",
                "start_time": float(params.get("start_time", 0.0)),
                "parameters": params.get("parameters") or {},
                "x0": params.get("x0") or {},
                "u0": params.get("u0") or {},
                "fd_step": float(params.get("fd_step", 1e-6)),
                "validity": {
                    "radius": float(validity.get("radius", 0.01)),
                    "horizon": int(validity.get("horizon", 10)),
                    "dt": dt,
                    "substeps": int(validity.get("substeps", 32)),
                },
            }
            body, record = run_child(request, src.data)
            noise_raw = {**DEFAULT_NOISE, **(params.get("noise") or {})}
            noise = lin.NoiseAssumption(
                q=noise_raw["q"],
                r=noise_raw["r"],
                basis=str(noise_raw["basis"]),
                q_kind=str(noise_raw["q_kind"]),
                prior_cov=noise_raw["prior_cov"],
            )
            inputs = body["inputs"]
            model = lin.linearize(
                body["A"],
                body["B"] if inputs else None,
                body["C"] if body["outputs"] else None,
                body["D"] if inputs and body["outputs"] else None,
                x0=body["x0"],
                u0=body["u0"],
                dt=dt,
                noise=noise,
                y0=body["y0"] if body["outputs"] else None,
                f0=body["f0"],
            )
            model.validity = {"measured": True, **_validity(model, body["validity"])}
            model.loss = [i for i in model.loss if i.code != "LOSS-LIN-VALIDITY-UNMEASURED"]
        except FmiError as exc:
            return self._fail("import", exc, src)
        except (lin.LinearizationError, KeyError, TypeError, ValueError) as exc:
            return self._fail("import", FmiError("GC-FMI-005", f"linearization: {exc}"), src)
        graph = lin.to_cir(model, Origin(self.id, src.hash), body["model_name"])
        units = {v.name: v.unit for v in description.variables if v.unit}

        def named(names: Sequence[str]) -> list[dict[str, Any]]:
            return [
                {
                    "name": n,
                    **({"unit": units[n.split("[")[0]]} if n.split("[")[0] in units else {}),
                }
                for n in names
            ]

        graph.metadata["linearization"]["names"] = {
            "x": named(body["states"]),
            "u": named(inputs),
            "y": named(body["outputs"] or body["states"]),
        }
        graph.metadata["linearization"]["jacobian"] = (
            f"central finite differences (relative step {body['fd_step']}) of the FMU's "
            "model-exchange derivatives and outputs"
        )
        graph.metadata["fmi"] = {**description.summary(), "sha256": _digest(src.data)}
        for var, names in (("x", body["states"]), ("u", inputs), ("y", body["outputs"])):
            if f"v:{var}" in graph.nodes and names:
                graph.nodes[f"v:{var}"].attrs["components"] = list(names)
        extra = self._import_loss(description)
        graph.loss.extend(extra)
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(graph.loss))
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={"fmi": description.summary(), "tool": record, "validity": model.validity},
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _known(self, description: Description, params: Mapping[str, Any]) -> None:
        names = {v.name for v in description.variables}
        for key in ("parameters",):
            unknown = sorted(set(params.get(key) or {}) - names)
            if unknown:
                raise FmiError("GC-FMI-002", f"{key} name unknown variables {unknown}")

    def _import_loss(self, description: Description) -> list[LossItem]:
        out = []
        if description.event_indicators:
            out.append(
                LossItem(
                    "LOSS-FMI-EVENTS",
                    LossSeverity.WARN,
                    f"{description.event_indicators} event indicator(s): the linear model holds "
                    "only between events",
                )
            )
        other = [
            v.name
            for v in [*description.inputs(), *description.outputs]
            if v.type not in REAL or v.variability not in ("continuous",)
        ]
        if other:
            out.append(
                LossItem(
                    "LOSS-FMI-NONREAL",
                    LossSeverity.INFO,
                    "discrete, integer, boolean or string inputs and outputs are not linearized",
                    scope=",".join(sorted(other)),
                )
            )
        return out

    # -- step ------------------------------------------------------------------------
    def step(self, session: dict[str, Any], inp: dict[str, Any]) -> OperationResult:
        try:
            if not session.get("fmu"):
                raise FmiError(
                    "GC-FMI-006", "the session names no FMU (session['fmu'])", Outcome.FAILED
                )
            data = Source.from_path(str(session["fmu"]), max_bytes=DEFAULT_MAX_BYTES).data
            description = describe_fmu(data)
            if "CoSimulation" not in description.interfaces:
                raise FmiError(
                    "GC-FMI-002", "stepping needs the co-simulation interface", Outcome.UNSUPPORTED
                )
            digest = check_trusted(data, session.get("trusted_sha256"))
            step = float(session.get("step_size") or 0.0)
            if not (math.isfinite(step) and step > 0):
                raise FmiError("GC-FMI-006", "session['step_size'] must be a positive number")
            if session.get("fmu_sha256") not in (None, digest):
                raise FmiError(
                    "GC-FMI-006", "the FMU changed since this session started", Outcome.REFUSED
                )
            inputs = dict(inp.get("inputs") or {})
            known = {v.name for v in description.inputs()}
            unknown = sorted(set(inputs) - known)
            if unknown:
                raise FmiError("GC-FMI-006", f"not inputs of the FMU: {unknown}")
            history = [*list(session.get("history") or []), inputs]
            if len(history) > MAX_HISTORY:
                raise FmiError("GC-FMI-006", f"more than {MAX_HISTORY} steps in one session")
            outputs = session.get("outputs") or [v.name for v in description.outputs]
            missing = sorted(set(outputs) - {v.name for v in description.variables})
            if missing:
                raise FmiError("GC-FMI-006", f"unknown output variables {missing}")
            start = float(session.get("start_time", 0.0))
            request = {
                "mode": "cosim",
                "start_time": start,
                "step_size": step,
                "parameters": session.get("parameters") or {},
                "history": history,
                "outputs": outputs,
            }
            body, record = run_child(request, data)
        except FmiError as exc:
            return self._fail("step", exc, None)
        except (InputError, OSError) as exc:
            return self._fail("step", FmiError("GC-FMI-006", f"session FMU: {exc}"), None)
        last = body["steps"][-1]
        new_session = {
            **session,
            "fmu_sha256": digest,
            "history": history,
            "time": last["time"],
            "step": len(history),
        }
        return OperationResult(
            "step",
            self.id,
            Outcome.OK,
            data={
                "time": last["time"],
                "step": len(history),
                "outputs": last["outputs"],
                "session": new_session,
                "tool": record,
            },
        )

    def _fail(self, operation: str, exc: FmiError, src: Source | None) -> OperationResult:
        if exc.outcome is Outcome.UNSUPPORTED:
            return OperationResult.unsupported(operation, self.id, str(exc))
        if exc.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable(operation, self.id, str(exc))
        if exc.outcome is Outcome.REFUSED:
            return OperationResult.refused(operation, self.id, [f"{exc.code}: {exc}"])
        span = Span(src.name) if src is not None else None
        return OperationResult.failed(
            operation, self.id, str(exc), [error(exc.code, str(exc), span=span)]
        )
