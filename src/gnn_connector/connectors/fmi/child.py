"""FMPy probe. Runs INSIDE the pinned ``fmi`` tool environment only.

Contract: the standard library plus ``fmpy`` and ``numpy`` from the pinned
environment (``.tools/fmi``); this file never imports ``gnn_connector`` and the
connector process never imports it. It is written into a lease's scratch
directory and run as ``python -I fmi_child.py request.json`` next to the FMU;
it prints one JSON document (``gnn-connector/fmi-tool/v1``) on stdout.

Requests (``mode``):

* ``linearize``: instantiate the FMU for model exchange at ``start_time`` with
  ``parameters`` and the operating point (``x0``/``u0`` by name, defaults: the
  FMU's initial state and input start values), then central finite
  differences of the state derivatives and outputs with respect to states and
  inputs (relative step ``fd_step``): ``A``, ``B``, ``C``, ``D``, ``f0``,
  ``y0``. With ``validity``, RK4 trajectories of the FMU's own derivatives from
  ``x0 +/- radius * e_i`` with the inputs held at ``u0``.
* ``cosim``: instantiate for co-simulation, then one ``doStep`` of
  ``step_size`` per entry of ``history`` (input values by name), returning the
  outputs after every step.

Array variables (FMI 3) are expanded element by element (``x[1]``, ``x[2]``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gnn-connector/fmi-tool/v1"
REAL = ("Real", "Float64", "Float32")


def _size(variable: Any, by_vr: dict[int, Any]) -> int:
    size = 1
    for dim in getattr(variable, "dimensions", None) or []:
        if getattr(dim, "start", None) not in (None, ""):
            size *= int(dim.start)
        else:
            ref = by_vr[int(dim.valueReference)]
            size *= int(ref.start)
    return size


def _names(variable: Any, size: int) -> list[str]:
    if not getattr(variable, "dimensions", None):
        return [variable.name]
    return [f"{variable.name}[{i + 1}]" for i in range(size)]


class Model:
    def __init__(self, request: dict[str, Any], interface: str) -> None:
        from fmpy import extract, read_model_description

        self.request = request
        self.md = read_model_description(request["fmu"])
        self.fmi3 = self.md.fmiVersion.startswith("3")
        self.by_vr = {int(v.valueReference): v for v in self.md.modelVariables}
        self.by_name = {v.name: v for v in self.md.modelVariables}
        unzip = extract(request["fmu"], unzipdir=str(Path("fmu").resolve()))
        kind = self.md.modelExchange if interface == "me" else self.md.coSimulation
        if kind is None:
            wanted = "model exchange" if interface == "me" else "co-simulation"
            raise ValueError(f"the FMU does not support {wanted}")
        if self.fmi3:
            from fmpy.fmi3 import FMU3Model, FMU3Slave

            cls = FMU3Model if interface == "me" else FMU3Slave
        else:
            from fmpy.fmi2 import FMU2Model, FMU2Slave

            cls = FMU2Model if interface == "me" else FMU2Slave
        self.fmu = cls(
            guid=self.md.guid,
            unzipDirectory=unzip,
            modelIdentifier=kind.modelIdentifier,
            instanceName="gnn_connector",
        )
        self.fmu.instantiate()
        t0 = float(request.get("start_time", 0.0))
        if self.fmi3:
            self.fmu.enterInitializationMode(startTime=t0)
        else:
            self.fmu.setupExperiment(startTime=t0)
            self.fmu.enterInitializationMode()
        for name, value in (request.get("parameters") or {}).items():
            self.set(name, value)
        self.fmu.exitInitializationMode()
        if interface == "me":
            more = True
            while more:
                result = (
                    self.fmu.updateDiscreteStates() if self.fmi3 else self.fmu.newDiscreteStates()
                )
                more, terminate = bool(result[0]), bool(result[1])
                if terminate:
                    raise ValueError("the FMU terminated during initialization")
            self.fmu.enterContinuousTimeMode()
        self.t0 = t0

    def variables(self, names: list[str]) -> list[Any]:
        return [self.by_name[n] for n in names]

    def set(self, name: str, value: Any) -> None:
        variable = self.by_name[name]
        values = value if isinstance(value, list) else [value]
        vr = [int(variable.valueReference)]
        if variable.type in REAL:
            (self.fmu.setFloat64 if self.fmi3 else self.fmu.setReal)(vr, [float(v) for v in values])
        elif variable.type == "Boolean":
            self.fmu.setBoolean(vr, [bool(v) for v in values])
        else:
            (self.fmu.setInt32 if self.fmi3 else self.fmu.setInteger)(vr, [int(v) for v in values])

    def get(self, variable: Any) -> list[float]:
        size = _size(variable, self.by_vr)
        vr = [int(variable.valueReference)]
        if self.fmi3:
            return [float(v) for v in self.fmu.getFloat64(vr, size)]
        return [float(v) for v in self.fmu.getReal(vr)]

    def put(self, variable: Any, values: list[float]) -> None:
        vr = [int(variable.valueReference)]
        (self.fmu.setFloat64 if self.fmi3 else self.fmu.setReal)(vr, [float(v) for v in values])


def _blocks(variables: list[Any], vector: list[float], by_vr: dict[int, Any]) -> list[list[float]]:
    out, start = [], 0
    for variable in variables:
        size = _size(variable, by_vr)
        out.append(vector[start : start + size])
        start += size
    return out


def linearize(request: dict[str, Any]) -> dict[str, Any]:
    from ctypes import POINTER, c_double

    import numpy as np

    model = Model(request, "me")
    fmu, md = model.fmu, model.md
    states = [d.variable.derivative for d in md.derivatives]
    derivatives = [d.variable for d in md.derivatives]
    inputs = [
        v
        for v in md.modelVariables
        if v.causality == "input" and v.type in REAL and v.variability == "continuous"
    ]
    outputs = [u.variable for u in md.outputs if u.variable.type in REAL]
    nx = int(fmu.getNumberOfContinuousStates()) if model.fmi3 else len(derivatives)
    x = np.zeros(nx)
    fmu.getContinuousStates(x.ctypes.data_as(POINTER(c_double)), nx)
    state_names = [n for v in states for n in _names(v, _size(v, model.by_vr))]
    for name, value in (request.get("x0") or {}).items():
        x[state_names.index(name)] = float(value)
    u_parts = [model.get(v) for v in inputs]
    input_names = [n for v in inputs for n in _names(v, _size(v, model.by_vr))]
    u = np.array([value for part in u_parts for value in part], dtype=float)
    for name, value in (request.get("u0") or {}).items():
        u[input_names.index(name)] = float(value)
    output_names = [n for v in outputs for n in _names(v, _size(v, model.by_vr))]

    def evaluate(xs: Any, us: Any) -> tuple[Any, Any]:
        fmu.setTime(model.t0)
        for variable, block in zip(inputs, _blocks(inputs, list(us), model.by_vr), strict=True):
            model.put(variable, block)
        xs = np.array(xs, dtype=float)
        fmu.setContinuousStates(xs.ctypes.data_as(POINTER(c_double)), nx)
        dx = np.zeros(nx)
        get_dx = fmu.getContinuousStateDerivatives if model.fmi3 else fmu.getDerivatives
        get_dx(dx.ctypes.data_as(POINTER(c_double)), nx)
        y = [value for v in outputs for value in model.get(v)]
        return dx, np.array(y, dtype=float)

    step = float(request.get("fd_step", 1e-6))
    f0, y0 = evaluate(x, u)
    a, c = np.zeros((nx, nx)), np.zeros((len(y0), nx))
    for j in range(nx):
        h = step * max(1.0, abs(x[j]))
        plus, minus = x.copy(), x.copy()
        plus[j] += h
        minus[j] -= h
        (fp, yp), (fm, ym) = evaluate(plus, u), evaluate(minus, u)
        a[:, j], c[:, j] = (fp - fm) / (2 * h), (yp - ym) / (2 * h)
    b, d = np.zeros((nx, len(u))), np.zeros((len(y0), len(u)))
    for j in range(len(u)):
        h = step * max(1.0, abs(u[j]))
        plus, minus = u.copy(), u.copy()
        plus[j] += h
        minus[j] -= h
        (fp, yp), (fm, ym) = evaluate(x, plus), evaluate(x, minus)
        b[:, j], d[:, j] = (fp - fm) / (2 * h), (yp - ym) / (2 * h)
    out: dict[str, Any] = {
        "fmi_version": md.fmiVersion,
        "model_name": md.modelName,
        "states": state_names,
        "inputs": input_names,
        "outputs": output_names,
        "x0": x.tolist(),
        "u0": u.tolist(),
        "f0": f0.tolist(),
        "y0": y0.tolist(),
        "A": a.tolist(),
        "B": b.tolist(),
        "C": c.tolist(),
        "D": d.tolist(),
        "fd_step": step,
        "event_indicators": int(getattr(md, "numberOfEventIndicators", 0) or 0),
    }
    validity = request.get("validity")
    if validity:
        radius, horizon = float(validity["radius"]), int(validity["horizon"])
        dt, sub = float(validity["dt"]), int(validity.get("substeps", 32))
        h = dt / sub
        trajectories = []
        for axis in range(nx):
            for sign in (1.0, -1.0):
                xs = x.copy()
                xs[axis] += sign * radius
                path = []
                for _ in range(horizon):
                    for _ in range(sub):
                        k1 = evaluate(xs, u)[0]
                        k2 = evaluate(xs + h / 2 * k1, u)[0]
                        k3 = evaluate(xs + h / 2 * k2, u)[0]
                        k4 = evaluate(xs + h * k3, u)[0]
                        xs = xs + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                    path.append(xs.tolist())
                trajectories.append({"axis": axis, "sign": sign, "states": path})
        out["validity"] = {
            "radius": radius,
            "horizon": horizon,
            "dt": dt,
            "substeps": sub,
            "trajectories": trajectories,
        }
    fmu.terminate()
    fmu.freeInstance()
    return out


def cosim(request: dict[str, Any]) -> dict[str, Any]:
    model = Model(request, "cs")
    fmu, md = model.fmu, model.md
    names = request.get("outputs") or [u.variable.name for u in md.outputs]
    outputs = model.variables(names)
    t, h = model.t0, float(request["step_size"])
    steps = []
    for inputs in request.get("history") or []:
        for name, value in inputs.items():
            model.set(name, value)
        fmu.doStep(currentCommunicationPoint=t, communicationStepSize=h)
        t += h
        values = {}
        for variable in outputs:
            got = model.get(variable)
            values[variable.name] = got if getattr(variable, "dimensions", None) else got[0]
        steps.append({"time": t, "outputs": values})
    fmu.terminate()
    fmu.freeInstance()
    return {"fmi_version": md.fmiVersion, "model_name": md.modelName, "steps": steps}


def main(argv: list[str]) -> int:
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    try:
        body = linearize(request) if request["mode"] == "linearize" else cosim(request)
    except Exception as exc:  # every FMU failure is reported, never raised
        body = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps({"schema": SCHEMA, **body}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
