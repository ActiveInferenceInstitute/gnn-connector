"""Linearization service: Jacobian + operating point + sampling interval -> LGSSM (issue #20).

SBML, CellML, Modelica and FMU connectors share one step: around an operating
point ``(x0, u0)`` a nonlinear model ``dx/dt = f(x, u)``, ``y = h(x, u)`` has
Jacobians ``A = df/dx``, ``B = df/du``, ``C = dh/dx``, ``D = dh/du``. This module
discretizes them for the sampling interval ``dt`` with a zero-order hold and
returns the continuous GNN family (SPEC 9.2) over deviations from the
operating point (``dx = x - x0``, ``du = u - u0``)::

    dx[k+1] = F dx[k] + G du[k] + c + w,   w ~ N(0, Q)   (c: the "drift" column)
    dy[k]   = H dx[k] + v,                 v ~ N(0, R)

* ``F = expm(A dt)`` and ``G = int_0^dt expm(A s) ds B`` come from one matrix
  exponential of the augmented matrix ``[[A, B, f0], [0, 0, 0]] dt``; ``c`` is the
  drift when the point is not an equilibrium (``f0 = f(x0, u0) != 0``).
* :func:`expm` is pure Python (the parent process cannot load NumPy): scaling
  and squaring with Pade approximants of degree 3, 5, 7, 9 or 13 chosen by the
  1-norm (Higham, SIAM J. Matrix Anal. Appl. 26(4), 2005).
* ``Q`` and ``R`` are not in a Jacobian: they come from a declared
  :class:`NoiseAssumption` and are reported as ``LOSS-LIN-NOISE-ASSUMED``. A
  continuous-time process noise is discretized with Van Loan's method.
* Validity: the operating point, ``dt``, the method, and, when the nonlinear
  ``f`` is available in-process, the perturbation radius tested and the maximum
  relative error of the linear prediction over a short horizon
  (:func:`validity`, RK4 reference). Otherwise validity is recorded as not
  measured, or as supplied by the tool that produced the Jacobian.

:func:`to_cir` builds the GNN-shaped CIR that ``gnn.model`` exports as an
``ActInfContinuous`` model; the validity record travels in a ``Linearization``
section that GNN keeps verbatim.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.core.loss import LossItem, LossSeverity

Matrix = list[list[float]]
Vector = list[float]
VectorField = Callable[[Sequence[float], Sequence[float]], Sequence[float]]
METHOD = "zoh (augmented-matrix exponential, Pade scaling and squaring)"
SECTION = "Linearization"


class LinearizationError(ValueError):
    """Inconsistent shapes, non-finite numbers or a singular Pade denominator."""


# ------------------------------------------------------------ matrix helpers
def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    cols = list(zip(*b, strict=True)) if b else []
    return [[math.fsum(x * y for x, y in zip(row, col, strict=True)) for col in cols] for row in a]


def add(a: Matrix, b: Matrix, scale: float = 1.0) -> Matrix:
    return [
        [x + scale * y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)
    ]


def scaled(a: Matrix, factor: float) -> Matrix:
    return [[factor * x for x in row] for row in a]


def transpose(a: Matrix) -> Matrix:
    return [list(col) for col in zip(*a, strict=True)] if a else []


def norm1(a: Matrix) -> float:
    return max((math.fsum(abs(x) for x in col) for col in zip(*a, strict=True)), default=0.0)


def solve(a: Matrix, b: Matrix) -> Matrix:
    """``X`` with ``a X = b`` by Gaussian elimination with partial pivoting."""
    n = len(a)
    m = [list(ra) + list(rb) for ra, rb in zip(a, b, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-300:
            raise LinearizationError("singular matrix")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                factor = m[r][col] / m[col][col]
                m[r] = [x - factor * y for x, y in zip(m[r], m[col], strict=True)]
    return [[x / m[i][i] for x in m[i][n:]] for i in range(n)]


def _matrix(raw: Any, rows: int, cols: int, what: str) -> Matrix:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and rows == cols:
        return scaled(identity(rows), float(raw))  # a scalar means scalar * I
    if not isinstance(raw, Sequence) or len(raw) != rows:
        raise LinearizationError(f"{what}: expected {rows}x{cols}")
    out = []
    for row in raw:
        if not isinstance(row, Sequence) or len(row) != cols:
            raise LinearizationError(f"{what}: expected {rows}x{cols}")
        values = [float(x) for x in row]
        if not all(math.isfinite(x) for x in values):
            raise LinearizationError(f"{what}: non-finite entry")
        out.append(values)
    return out


def _vector(raw: Any, size: int, what: str) -> Vector:
    if not isinstance(raw, Sequence) or len(raw) != size:
        raise LinearizationError(f"{what}: expected {size} values")
    values = [float(x) for x in raw]
    if not all(math.isfinite(x) for x in values):
        raise LinearizationError(f"{what}: non-finite entry")
    return values


# ---------------------------------------------------------- matrix exponential
_THETA = {3: 1.495585217958292e-2, 5: 2.539398330063230e-1, 7: 9.504178996162932e-1}
_THETA |= {9: 2.097847961257068e0, 13: 5.371920351148152e0}
_PADE: dict[int, tuple[float, ...]] = {
    3: (120.0, 60.0, 12.0, 1.0),
    5: (30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0),
    7: (17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0),
    9: (
        17643225600.0,
        8821612800.0,
        2075673600.0,
        302702400.0,
        30270240.0,
        2162160.0,
        110880.0,
        3960.0,
        90.0,
        1.0,
    ),
    13: (
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    ),
}


def _pade(a: Matrix, degree: int) -> Matrix:
    n = len(a)
    b = _PADE[degree]
    eye = identity(n)
    a2 = matmul(a, a)
    if degree == 13:
        a4 = matmul(a2, a2)
        a6 = matmul(a4, a2)
        inner_u = add(add(scaled(a6, b[13]), a4, b[11]), a2, b[9])
        u = matmul(
            a,
            add(
                matmul(a6, inner_u),
                add(add(add(scaled(a6, b[7]), a4, b[5]), a2, b[3]), eye, b[1]),
            ),
        )
        inner_v = add(add(scaled(a6, b[12]), a4, b[10]), a2, b[8])
        v = add(matmul(a6, inner_v), add(add(add(scaled(a6, b[6]), a4, b[4]), a2, b[2]), eye, b[0]))
    else:
        powers = [eye, a2]
        while len(powers) < degree // 2 + 1:
            powers.append(matmul(powers[-1], a2))
        u_sum, v_sum = zeros(n, n), zeros(n, n)
        for k, power in enumerate(powers):
            u_sum = add(u_sum, power, b[2 * k + 1])
            v_sum = add(v_sum, power, b[2 * k])
        u, v = matmul(a, u_sum), v_sum
    return solve(add(v, u, -1.0), add(v, u))


def expm(a: Matrix) -> Matrix:
    """``exp(a)`` by scaling and squaring with a Pade approximant (Higham 2005)."""
    n = len(a)
    if n == 0:
        return []
    if any(len(row) != n for row in a) or not all(math.isfinite(x) for row in a for x in row):
        raise LinearizationError("expm needs a finite square matrix")
    norm = norm1(a)
    for degree in (3, 5, 7, 9):
        if norm <= _THETA[degree]:
            return _pade(a, degree)
    squarings = max(0, math.ceil(math.log2(norm / _THETA[13])))
    result = _pade(scaled(a, 2.0**-squarings), 13)
    for _ in range(squarings):
        result = matmul(result, result)
    return result


# ------------------------------------------------------------- discretization
def zoh(
    a: Matrix, b: Matrix, dt: float, drift: Vector | None = None
) -> tuple[Matrix, Matrix, Vector]:
    """``(F, G, c)`` for ``dx/dt = A x + B u + drift`` held constant over ``dt``."""
    n, m = len(a), len(b[0]) if b else 0
    k = m + (1 if drift is not None else 0)
    big = zeros(n + k, n + k)
    for i in range(n):
        big[i][:n] = [dt * x for x in a[i]]
        big[i][n : n + m] = [dt * x for x in (b[i] if m else [])]
        if drift is not None:
            big[i][n + m] = dt * drift[i]
    e = expm(big)
    f = [row[:n] for row in e[:n]]
    g = [row[n : n + m] for row in e[:n]]
    c = [row[n + m] for row in e[:n]] if drift is not None else [0.0] * n
    return f, g, c


def van_loan(a: Matrix, qc: Matrix, dt: float) -> Matrix:
    """Discrete process noise ``int_0^dt e^{As} Qc e^{A's} ds`` (Van Loan, 1978)."""
    n = len(a)
    big = zeros(2 * n, 2 * n)
    at = transpose(a)
    for i in range(n):
        big[i][:n] = [-dt * x for x in a[i]]
        big[i][n:] = [dt * x for x in qc[i]]
        big[n + i][n:] = [dt * x for x in at[i]]
    e = expm(big)
    phi12 = [row[n:] for row in e[:n]]
    phi22 = [row[n:] for row in e[n:]]
    q = matmul(transpose(phi22), phi12)
    return [[0.5 * (q[i][j] + q[j][i]) for j in range(n)] for i in range(n)]


def jacobian(
    f: VectorField, x0: Sequence[float], u0: Sequence[float] = (), eps: float = 1e-6
) -> tuple[Matrix, Matrix]:
    """Central finite differences ``(df/dx, df/du)`` at ``(x0, u0)``."""
    x0, u0 = list(map(float, x0)), list(map(float, u0))

    def column(which: str, j: int) -> Vector:
        step = eps * max(1.0, abs((x0 if which == "x" else u0)[j]))
        plus_x, minus_x, plus_u, minus_u = list(x0), list(x0), list(u0), list(u0)
        if which == "x":
            plus_x[j] += step
            minus_x[j] -= step
        else:
            plus_u[j] += step
            minus_u[j] -= step
        hi, lo = f(plus_x, plus_u), f(minus_x, minus_u)
        return [(p - q) / (2 * step) for p, q in zip(hi, lo, strict=True)]

    a_cols = [column("x", j) for j in range(len(x0))]
    b_cols = [column("u", j) for j in range(len(u0))]
    a = transpose(a_cols)
    b = transpose(b_cols) if b_cols else [[] for _ in x0]
    return a, b


# ------------------------------------------------------------------- the model
@dataclass(frozen=True)
class NoiseAssumption:
    """Declared noise: ``q`` per step (``q_kind="discrete"``) or a continuous-time intensity
    (``"continuous"``, discretized with Van Loan), ``r``, and the prior over deviations.
    Scalars mean scalar times the identity. ``basis`` says where the numbers come from."""

    q: Any
    r: Any
    basis: str
    q_kind: str = "discrete"
    prior_cov: Any = 1.0

    def declaration(self) -> dict[str, Any]:
        return {
            "q": self.q,
            "q_kind": self.q_kind,
            "r": self.r,
            "prior_cov": self.prior_cov,
            "basis": self.basis,
        }


@dataclass
class LinearModel:
    f: Matrix
    g: Matrix
    h: Matrix
    q: Matrix
    r: Matrix
    c: Vector
    prior_cov: Matrix
    x0: Vector
    u0: Vector
    y0: Vector
    dt: float
    validity: dict[str, Any]
    noise: NoiseAssumption
    loss: list[LossItem] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.f)

    def predict(self, dx: Vector, du: Vector | None = None, steps: int = 1) -> Vector:
        """The deviation after ``steps`` steps of the linear model (noise-free)."""
        du = du or [0.0] * len(self.u0)
        for _ in range(steps):
            moved = [math.fsum(fij * xj for fij, xj in zip(row, dx, strict=True)) for row in self.f]
            pushed = [
                math.fsum(gij * uj for gij, uj in zip(row, du, strict=True)) for row in self.g
            ]
            dx = [a + b + c for a, b, c in zip(moved, pushed, self.c, strict=True)]
        return dx

    def record(self) -> dict[str, Any]:
        """The linearization metadata (SPEC 9.2: point and validity region)."""
        return {
            "method": METHOD,
            "dt": self.dt,
            "operating_point": {"x0": self.x0, "u0": self.u0, "y0": self.y0},
            "coordinates": "deviations from the operating point",
            "drift": self.c if any(self.c) else None,
            "noise": self.noise.declaration(),
            "validity": self.validity,
        }


def _rk4(f: VectorField, x: Vector, u: Vector, dt: float, substeps: int) -> Vector:
    h = dt / substeps
    for _ in range(substeps):
        k1 = list(f(x, u))
        k2 = list(f([a + h / 2 * b for a, b in zip(x, k1, strict=True)], u))
        k3 = list(f([a + h / 2 * b for a, b in zip(x, k2, strict=True)], u))
        k4 = list(f([a + h * b for a, b in zip(x, k3, strict=True)], u))
        x = [
            a + h / 6 * (p + 2 * q + 2 * r + s)
            for a, p, q, r, s in zip(x, k1, k2, k3, k4, strict=True)
        ]
    return x


def validity(
    f: VectorField,
    model: LinearModel,
    radius: float,
    horizon: int = 10,
    substeps: int = 32,
) -> dict[str, Any]:
    """Max relative error of the linear prediction against an RK4 reference.

    Starts from ``x0 +/- radius * e_i`` (each state axis, both signs) with the input
    held at ``u0``, for ``horizon`` steps; the error at a step is
    ``|x_nonlinear - x_linear| / max(|x_nonlinear - x0|, radius)``.
    """
    worst = 0.0
    for axis in range(model.n):
        for sign in (1.0, -1.0):
            dx = [sign * radius if i == axis else 0.0 for i in range(model.n)]
            x = [a + b for a, b in zip(model.x0, dx, strict=True)]
            lin = dx
            for _ in range(horizon):
                x = _rk4(f, x, model.u0, model.dt, substeps)
                lin = model.predict(lin)
                truth = [a - b for a, b in zip(x, model.x0, strict=True)]
                gap = math.dist(truth, lin)
                scale = max(math.hypot(*truth), radius)
                worst = max(worst, gap / scale)
    return {
        "measured": True,
        "radius": radius,
        "horizon_steps": horizon,
        "horizon_s": horizon * model.dt,
        "samples": 2 * model.n,
        "reference": f"RK4, {substeps} substeps per interval",
        "max_relative_error": worst,
    }


def linearize(
    a: Any,
    b: Any = None,
    c: Any = None,
    d: Any = None,
    *,
    x0: Sequence[float],
    u0: Sequence[float] = (),
    dt: float,
    noise: NoiseAssumption,
    y0: Sequence[float] | None = None,
    f0: Sequence[float] | None = None,
    f: VectorField | None = None,
    radius: float | None = None,
    horizon: int = 10,
    validity_record: dict[str, Any] | None = None,
) -> LinearModel:
    """The LGSSM for Jacobians ``a`` (n x n), ``b`` (n x m), ``c`` (p x n), ``d`` (p x m).

    ``f0 = f(x0, u0)`` adds the drift of a non-equilibrium point (computed from ``f``
    when given). ``f`` and ``radius`` measure validity; ``validity_record`` takes a
    tool's own measurement instead.
    """
    if not (isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0):
        raise LinearizationError("dt must be a positive number of seconds")
    n = len(x0)
    point = _vector(x0, n, "x0")
    inputs = _vector(u0, len(u0), "u0")
    m = len(inputs)
    a_m = _matrix(a, n, n, "A")
    b_m = _matrix(b, n, m, "B") if b is not None else [[] for _ in range(n)]
    loss: list[LossItem] = []
    if c is None:
        h = identity(n)
        loss.append(
            LossItem(
                "LOSS-LIN-OBSERVATION-ASSUMED",
                LossSeverity.INFO,
                "no output Jacobian: every state is observed (H = I)",
                scope="d:H",
            )
        )
    else:
        h = _matrix(c, len(c), n, "C")
    p = len(h)
    if d is not None and any(x != 0.0 for row in _matrix(d, p, m, "D") for x in row):
        loss.append(
            LossItem(
                "LOSS-LIN-FEEDTHROUGH-DROPPED",
                LossSeverity.WARN,
                "the input-to-output Jacobian D is nonzero; the continuous GNN family has no "
                "feedthrough term",
            )
        )
    if f0 is None and f is not None:
        f0 = list(f(point, inputs))
    drift = _vector(f0, n, "f0") if f0 is not None and any(float(v) for v in f0) else None
    f_m, g_m, c_v = zoh(a_m, b_m, float(dt), drift)
    q_raw = _matrix(noise.q, n, n, "Q")
    if noise.q_kind == "continuous":
        q_m = van_loan(a_m, q_raw, float(dt))
    elif noise.q_kind == "discrete":
        q_m = q_raw
    else:
        raise LinearizationError("noise q_kind is discrete or continuous")
    r_m = _matrix(noise.r, p, p, "R")
    prior = _matrix(noise.prior_cov, n, n, "prior_cov")
    loss.append(
        LossItem(
            "LOSS-LIN-NOISE-ASSUMED",
            LossSeverity.WARN,
            f"Q ({noise.q_kind}), R and the prior covariance are declared assumptions, not "
            f"properties of the source model: {noise.basis}",
            scope="d:Q,d:R,d:prior_cov",
        )
    )
    model = LinearModel(
        f_m,
        g_m,
        h,
        q_m,
        r_m,
        c_v,
        prior,
        point,
        inputs,
        _vector(y0, p, "y0") if y0 is not None else [0.0] * p,
        float(dt),
        {"measured": False, "reason": "no nonlinear model in process"},
        noise,
        loss,
    )
    if validity_record is not None:
        model.validity = {"measured": True, **validity_record}
    elif f is not None and radius is not None:
        model.validity = validity(f, model, radius, horizon)
    else:
        model.loss.append(
            LossItem(
                "LOSS-LIN-VALIDITY-UNMEASURED",
                LossSeverity.WARN,
                "the linear model's validity region was not measured",
            )
        )
    return model


# ---------------------------------------------------------------------- to CIR
_ONTOLOGY = {
    "F": "StateTransitionMatrix",
    "H": "ObservationMatrix",
    "Q": "ProcessNoiseCovariance",
    "R": "ObservationNoiseCovariance",
    "prior_mean": "PriorMean",
    "prior_cov": "PriorCovariance",
    "x": "HiddenState",
    "y": "Observation",
}


def to_cir(model: LinearModel, origin: Origin, name: str = "Linearized model") -> CIRGraph:
    """GNN-shaped CIR (``ActInfContinuous``): ``x``, ``y``, ``u`` and ``F``, ``G``, ``H``,
    ``Q``, ``R``, ``prior_mean``, ``prior_cov`` (and the ``drift`` column ``c``)."""
    graph = CIRGraph()
    n, p, m = model.n, len(model.h), len(model.u0)
    order = [0]

    def node(node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
        term = _ONTOLOGY.get(str(attrs["name"]))
        extra: dict[str, Any] = {"ontology": [term]} if term else {}
        graph.add_node(Node(node_id, kind, origin, {**attrs, **extra, "order": order[0]}))
        order[0] += 1

    def variable(var: str, role: Role, size: int, description: str) -> None:
        node(
            f"v:{var}",
            NodeKind.VARIABLE,
            {
                "name": var,
                "role": role.value,
                "dimensions": [size, 1],
                "dtype": "float",
                "domain": {"type": "continuous", "dim": size},
                "description": description,
            },
        )

    def tensor(var: str, values: Any, description: str) -> None:
        shape = (
            [len(values), len(values[0])]
            if values and isinstance(values[0], list)
            else [len(values)]
        )
        node(
            f"d:{var}",
            NodeKind.DISTRIBUTION,
            {
                "name": var,
                "family": var,
                "normalization": "none",
                "shape": shape,
                "dimensions": shape,
                "dtype": "float",
                "values": values,
                "description": description,
            },
        )

    variable("x", Role.HIDDEN_STATE, n, "state deviation from the operating point")
    variable("y", Role.OBSERVATION, p, "output deviation from the operating point")
    if m:
        variable("u", Role.ACTION, m, "input deviation from the operating point")
    tensor("F", model.f, "zero-order-hold state transition")
    if m:
        tensor("G", model.g, "zero-order-hold input matrix")
    tensor("H", model.h, "output Jacobian")
    tensor("Q", model.q, f"process noise ({model.noise.q_kind}, assumed)")
    tensor("R", model.r, "observation noise (assumed)")
    tensor("prior_mean", [0.0] * n, "prior mean of the deviation")
    tensor("prior_cov", model.prior_cov, "prior covariance (assumed)")
    drift = any(model.c)
    if drift:  # a column, so GNN's two value readers agree on its shape
        tensor("drift", [[v] for v in model.c], "drift per step: the point is not an equilibrium")
    wiring = [("prior_mean", "x"), ("prior_cov", "x"), ("F", "x"), ("Q", "x")]
    wiring += [("G", "x"), ("u", "x")] if m else []
    wiring += [("drift", "x")] if drift else []
    wiring += [("x", "y"), ("H", "y"), ("R", "y")]
    for number, (tail, head) in enumerate(wiring):
        tail_id = f"{'v' if tail in ('x', 'u') else 'd'}:{tail}"
        graph.add_edge(
            Edge(
                tail_id,
                f"v:{head}",
                EdgeKind.DEPENDS_ON,
                origin,
                {
                    "gnn_op": ">",
                    "directed": True,
                    "connection": number,
                    "group_sources": [tail],
                    "group_targets": [head],
                    "position": 0,
                },
            )
        )
    record = model.record()
    graph.metadata.update(
        {
            "model_name": name,
            "gnn_section": "ActInfContinuous",
            "model_kind": "continuous",
            "model_parameters": {
                "num_states": n,
                "num_observations": p,
                **({"num_inputs": m} if m else {}),
                "dt": model.dt,
            },
            "linearization": record,
            "sections": {
                SECTION: "\n".join(
                    f"- {key}: {json.dumps(value, sort_keys=True)}" for key, value in record.items()
                )
            },
        }
    )
    graph.loss = list(model.loss)
    return graph
