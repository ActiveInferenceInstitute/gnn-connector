"""ODE models -> continuous GNN models through the linearization service.

SBML and CellML readers produce an :class:`OdeModel`: named states with units
and initial values, optional inputs, optional outputs, and a right-hand side
``dx/dt = f(x, u)`` in the model's time unit, compiled from model math
(:mod:`.expr`). :func:`linearize` converts the time unit to seconds through
:mod:`gnn_connector.core.units`, picks the operating point (the initial state,
a relaxed steady state, or a declared point), takes central-difference
Jacobians, and hands them to :func:`gnn_connector.cir.linearize.linearize`
with the nonlinear ``f``, so the validity region is measured (RK4 reference)
rather than assumed. :func:`to_cir` labels the generic ``x``/``y``/``u`` of the
service's CIR with the model's own names and units.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from gnn_connector.cir import linearize as lin
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.core import units
from gnn_connector.core.loss import LossItem, LossSeverity

Rhs = Callable[[Sequence[float], Sequence[float]], list[float]]
Output = Callable[[Sequence[float], Sequence[float]], float]
SETTLE_STEPS = 200_000


class OdeError(ValueError):
    """The model cannot be linearized as asked (no states, no steady state, bad point)."""


@dataclass(frozen=True)
class Quantity:
    id: str
    value: float
    units: str | None = None  # UCUM code, when the model's unit maps to one
    name: str | None = None
    kind: str = "state"

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "kind": self.kind, "initial": self.value}
        if self.name:
            out["name"] = self.name
        out["units"] = self.units
        return out


@dataclass
class OdeModel:
    name: str
    states: list[Quantity]
    rhs: Rhs  # per model time unit
    inputs: list[Quantity] = field(default_factory=list)
    outputs: list[tuple[Quantity, Output]] = field(default_factory=list)
    time_units: str | None = None  # UCUM code of the model's time unit
    loss: list[LossItem] = field(default_factory=list)

    @property
    def x_init(self) -> list[float]:
        return [q.value for q in self.states]

    @property
    def u_init(self) -> list[float]:
        return [q.value for q in self.inputs]


@dataclass
class Linearized:
    model: lin.LinearModel
    seconds_per_time_unit: float
    operating_point: str
    jacobian_model_time: list[list[float]]  # df/dx in the model's own time unit
    conversion: dict[str, Any] | None
    loss: list[LossItem]


def seconds_per_unit(
    time_units: str | None,
) -> tuple[float, dict[str, Any] | None, LossItem | None]:
    if time_units is None:
        return (
            1.0,
            None,
            LossItem(
                "LOSS-ODE-TIME-UNIT-ASSUMED",
                LossSeverity.WARN,
                "the model declares no time unit that maps to UCUM; one model time unit is "
                "taken as one second",
            ),
        )
    conversion = units.convert(1.0, time_units, "s")
    return conversion.value_out, conversion.to_dict(), None


def _rk4_step(f: Callable[[list[float]], list[float]], x: list[float], h: float) -> list[float]:
    k1 = f(x)
    k2 = f([a + h / 2 * b for a, b in zip(x, k1, strict=True)])
    k3 = f([a + h / 2 * b for a, b in zip(x, k2, strict=True)])
    k4 = f([a + h * b for a, b in zip(x, k3, strict=True)])
    return [
        a + h / 6 * (p + 2 * q + 2 * r + s) for a, p, q, r, s in zip(x, k1, k2, k3, k4, strict=True)
    ]


def settle(
    f: Callable[[list[float]], list[float]], x: list[float], h: float, tolerance: float = 1e-10
) -> list[float]:
    """Integrate ``dx/dt = f(x)`` with RK4 until ``max|f| <= tolerance * (1 + max|x|)``."""
    for _ in range(SETTLE_STEPS):
        rate = f(x)
        if max((abs(v) for v in rate), default=0.0) <= tolerance * (
            1.0 + max((abs(v) for v in x), default=0.0)
        ):
            return x
        x = _rk4_step(f, x, h)
        if not all(math.isfinite(v) for v in x):
            break
    raise OdeError("no steady state reached by relaxation (RK4)")


def polish(f: Callable[[list[float]], list[float]], x: list[float]) -> list[float]:
    """A few Newton steps on ``f(x) = 0`` from a relaxed point; kept only if they help."""
    best, best_norm = x, max((abs(v) for v in f(x)), default=0.0)
    for _ in range(8):
        a, _ = lin.jacobian(lambda y, _u: f(list(y)), best, [])
        try:
            step = lin.solve(a, [[v] for v in f(best)])
        except lin.LinearizationError:  # singular: conservation laws; keep the relaxed point
            return best
        trial = [v - s[0] for v, s in zip(best, step, strict=True)]
        norm = max((abs(v) for v in f(trial)), default=0.0)
        if not norm < best_norm:
            break
        best, best_norm = trial, norm
    return best


def linearize(
    ode: OdeModel,
    *,
    dt: float,
    noise: lin.NoiseAssumption,
    operating_point: str = "initial",
    x0: Mapping[str, float] | None = None,
    radius: float | None = None,
    horizon: int = 10,
    r_at: Callable[[list[float], list[float], list[float] | None], Any] | None = None,
) -> Linearized:
    """The LGSSM of ``ode`` around the chosen point; ``dt`` and the result are in seconds.

    ``r_at(x0, u0, y0)`` gives ``R`` at the operating point when the observation
    noise depends on it (PEtab noise formulas); otherwise ``noise.r`` is used.
    """
    if not ode.states:
        raise OdeError("the model has no state variables to linearize")
    scale, conversion, time_loss = seconds_per_unit(ode.time_units)
    loss = list(ode.loss) + ([time_loss] if time_loss else [])
    u0 = ode.u_init

    def f_seconds(x: Sequence[float], u: Sequence[float]) -> list[float]:
        return [v / scale for v in ode.rhs(x, u)]

    point = ode.x_init
    if operating_point == "steady_state":
        point = polish(
            lambda x: f_seconds(x, u0), settle(lambda x: f_seconds(x, u0), point, dt / 8)
        )
    elif operating_point == "declared":
        if not x0:
            raise OdeError("operating_point 'declared' needs x0")
        unknown = sorted(set(x0) - {q.id for q in ode.states})
        if unknown:
            raise OdeError(f"x0 names unknown states: {', '.join(unknown)}")
        point = [float(x0.get(q.id, q.value)) for q in ode.states]
    elif operating_point != "initial":
        raise OdeError(f"unknown operating_point {operating_point!r}")
    a, b = lin.jacobian(f_seconds, point, u0)
    c = d = None
    y0 = None
    if ode.outputs:
        outputs = [fn for _, fn in ode.outputs]

        def h(x: Sequence[float], u: Sequence[float]) -> list[float]:
            return [fn(x, u) for fn in outputs]

        c, d = lin.jacobian(h, point, u0)
        y0 = h(point, u0)
    if r_at is not None:
        noise = replace(noise, r=r_at(point, u0, y0))
    if radius is None:
        radius = 0.05 * max((abs(v) for v in point), default=0.0) or 1e-3
    f0 = f_seconds(point, u0)
    if operating_point == "steady_state":  # numerically zero: an equilibrium has no drift
        f0 = [
            0.0 if abs(v) <= 1e-9 * (1.0 + abs(x)) / dt else v
            for v, x in zip(f0, point, strict=True)
        ]
    arguments: dict[str, Any] = {
        "x0": point,
        "u0": u0,
        "dt": dt,
        "noise": noise,
        "y0": y0,
        "f0": f0,
    }
    matrices = (a, b if u0 else None, c, d if (u0 and c is not None) else None)
    try:
        model = lin.linearize(*matrices, **arguments, f=f_seconds, radius=radius, horizon=horizon)
    except (ArithmeticError, ValueError) as exc:  # the RK4 reference diverged at this dt
        if isinstance(exc, lin.LinearizationError):
            raise
        model = lin.linearize(*matrices, **arguments)
        loss.append(
            LossItem(
                "LOSS-ODE-VALIDITY-DIVERGED",
                LossSeverity.WARN,
                f"the nonlinear reference diverged over {horizon} steps of {dt} s ({exc}); "
                "validity is not measured: use a smaller dt",
            )
        )
    model_time = [[v * scale for v in row] for row in a]
    return Linearized(model, scale, operating_point, model_time, conversion, loss)


def to_cir(
    ode: OdeModel,
    result: Linearized,
    origin: Origin,
    *,
    section: str,
    source: dict[str, Any],
) -> CIRGraph:
    """The service's ``ActInfContinuous`` CIR, labeled with the model's names and units.

    ``section`` names a GNN section (kept verbatim by GNN) listing what each row
    of ``x``, ``y`` and ``u`` is; ``source`` goes to ``metadata[<section lower>]``.
    """
    graph = lin.to_cir(result.model, origin, ode.name)
    point = result.model
    states = [
        {**q.record(), "operating_point": v} for q, v in zip(ode.states, point.x0, strict=True)
    ]
    inputs = [
        {**q.record(), "operating_point": v} for q, v in zip(ode.inputs, point.u0, strict=True)
    ]
    outputs = (
        [
            {**{k: v for k, v in q.record().items() if k != "initial"}, "operating_point": y}
            for (q, _), y in zip(ode.outputs, point.y0, strict=True)
        ]
        if ode.outputs
        else [{**s, "kind": f"observed {s['kind']}"} for s in states]
    )
    labels = {
        "x": ", ".join(q.id for q in ode.states),
        "y": ", ".join(o["id"] for o in outputs),
        "u": ", ".join(q.id for q in ode.inputs),
    }
    for var, text in labels.items():
        node = graph.nodes.get(f"v:{var}")
        if node is not None and text:
            node.attrs["description"] = f"{node.get('description')}: {text}"
    record = {
        "time_units": ode.time_units,
        "seconds_per_time_unit": result.seconds_per_time_unit,
        "operating_point": result.operating_point,
        "states": states,
        "outputs": outputs,
        "inputs": inputs,
        "jacobian_per_model_time_unit": result.jacobian_model_time,
        **source,
    }
    key = section.lower()
    graph.metadata[key] = record
    where = result.operating_point.replace("_", " ")
    graph.metadata["annotation"] = (
        f"{ode.name}: {section} model linearized around its {where}"
        f" point with a zero-order hold (dt = {result.model.dt} s). x = ({labels['x']})"
        + (f", u = ({labels['u']})" if labels["u"] else "")
        + f", y = ({labels['y']}), as deviations from the operating point."
    )
    sections = dict(graph.metadata.get("sections") or {})
    sections[section] = "\n".join(
        f"- {name}: {json.dumps(value, sort_keys=True)}"
        for name, value in (
            ("states", states),
            ("inputs", inputs),
            ("outputs", outputs),
            ("time_units", ode.time_units),
            ("source", source),
        )
    )
    graph.metadata["sections"] = sections
    graph.loss = list(result.model.loss) + list(result.loss)
    return graph
