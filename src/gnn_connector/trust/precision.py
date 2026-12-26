"""Trust-weighted precision (SPEC 10.3-10.6, GC-OBS-013).

* Categorical likelihood tempering: ``Ã[:, j] = A[:, j]**z / sum_i A[i, j]**z``
  for every column ``j`` over the trailing axes (hidden-state combinations).
* Gaussian covariance inflation: ``R̃ = k R`` with ``k >= 1``; positive
  definiteness is preserved.
* Surprise (negative log predictive probability) above the profile threshold
  raises a review flag instead of being silently absorbed.
* Calibration: deterministic grid search for per-tier ``z`` maximizing held-out
  predictive log-likelihood, returned as a new profile with provenance.

Pure Python on nested lists; tensors in GNN models are small.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from gnn_connector.core.fidelity import nested_shape
from gnn_connector.trust.tiers import Tier, TrustProfile


class PrecisionError(ValueError):
    pass


def _get(t: Any, idx: tuple[int, ...]) -> float:
    for i in idx:
        t = t[i]
    return float(t)


def _set(t: Any, idx: tuple[int, ...], value: float) -> None:
    for i in idx[:-1]:
        t = t[i]
    t[idx[-1]] = value


def _zeros(shape: list[int]) -> Any:
    if len(shape) == 1:
        return [0.0] * shape[0]
    return [_zeros(shape[1:]) for _ in range(shape[0])]


def temper_likelihood(a: Any, z: float) -> Any:
    """Temper a column-stochastic likelihood (axis 0 = outcomes) by weight ``z`` in (0, 1]."""
    if not 0.0 < z <= 1.0:
        raise PrecisionError(f"tempering weight must be in (0, 1], got {z}")
    shape = nested_shape(a)
    if len(shape) < 1:
        raise PrecisionError("likelihood must have at least one axis")
    out = _zeros(shape)
    columns = itertools.product(*(range(n) for n in shape[1:])) if len(shape) > 1 else [()]
    for rest in columns:
        powered = []
        for i in range(shape[0]):
            value = _get(a, (i, *rest))
            if value < 0:
                raise PrecisionError("likelihood entries must be non-negative")
            powered.append(value**z if value > 0 else 0.0)
        total = sum(powered)
        for i, value in enumerate(powered):
            _set(out, (i, *rest), value / total if total > 0 else 0.0)
    return out


def inflate_covariance(r: Sequence[Sequence[float]], k: float) -> list[list[float]]:
    if k < 1.0:
        raise PrecisionError(f"covariance multiplier must be >= 1, got {k}")
    return [[k * float(x) for x in row] for row in r]


def precision_adjustment(tier: Tier, profile: TrustProfile, model_kind: str) -> dict[str, Any]:
    """``trust.precision``: the adjustment a tier implies for a model kind."""
    if model_kind == "continuous":
        return {"kind": "covariance_inflation", "k": profile.k[tier], "tier": tier.value}
    return {"kind": "likelihood_tempering", "z": profile.z[tier], "tier": tier.value}


# --------------------------------------------------------------- surprise
@dataclass(frozen=True)
class SurpriseResult:
    nats: float
    threshold: float

    @property
    def review_flag(self) -> bool:
        return self.nats > self.threshold

    def to_dict(self) -> dict[str, Any]:
        nats = self.nats if math.isfinite(self.nats) else 1e308
        return {"surprise_nats": nats, "threshold": self.threshold, "review_flag": self.review_flag}


def predictive(a: Any, belief: Sequence[float]) -> list[float]:
    """``p(o) = sum_s A[o, s] q(s)`` for a single-factor likelihood."""
    shape = nested_shape(a)
    if len(shape) != 2 or shape[1] != len(belief):
        raise PrecisionError(f"likelihood shape {shape} incompatible with belief of {len(belief)}")
    return [
        sum(float(a[o][s]) * float(belief[s]) for s in range(shape[1])) for o in range(shape[0])
    ]


def categorical_surprise(prob: Sequence[float], index: int, threshold: float) -> SurpriseResult:
    p = float(prob[index])
    return SurpriseResult(-math.log(p) if p > 0 else math.inf, threshold)


def _cholesky(m: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(m)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                d = float(m[i][i]) - s
                if d <= 0:
                    raise PrecisionError("covariance is not positive definite")
                lower[i][j] = math.sqrt(d)
            else:
                lower[i][j] = (float(m[i][j]) - s) / lower[j][j]
    return lower


def gaussian_surprise(
    y: Sequence[float], mean: Sequence[float], cov: Sequence[Sequence[float]], threshold: float
) -> SurpriseResult:
    """``-ln N(y; mean, cov)`` via Cholesky."""
    n = len(y)
    lower = _cholesky(cov)
    diff = [float(y[i]) - float(mean[i]) for i in range(n)]
    sol = [0.0] * n  # forward substitution: L sol = diff
    for i in range(n):
        sol[i] = (diff[i] - sum(lower[i][k] * sol[k] for k in range(i))) / lower[i][i]
    mahalanobis = sum(v * v for v in sol)
    log_det = 2.0 * sum(math.log(lower[i][i]) for i in range(n))
    nats = 0.5 * (n * math.log(2.0 * math.pi) + log_det + mahalanobis)
    return SurpriseResult(nats, threshold)


# ------------------------------------------------------------ calibration
@dataclass(frozen=True)
class HeldOutRecord:
    tier: Tier
    likelihood: Any  # A[o][s]
    belief: tuple[float, ...]
    observed: int


def calibrate_z(
    records: Sequence[HeldOutRecord],
    profile: TrustProfile,
    *,
    grid: Sequence[float] | None = None,
    name: str | None = None,
) -> TrustProfile:
    """Fit ``z`` per tier by maximizing held-out predictive log-likelihood.

    Tiers without records keep their current ``z``. A caller-supplied ``grid``
    must be non-empty and every value in ``(0, 1]``. The fitted values are then
    made non-decreasing in tier by raising a later tier to the previous tier's
    value, so the profile still validates.
    """
    candidates: list[float]
    if grid is None:
        candidates = [round(0.05 * i, 2) for i in range(1, 21)]
    else:
        candidates = []
        for value in grid:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PrecisionError(f"calibration grid entries must be numbers, got {value!r}")
            number = float(value)
            if not math.isfinite(number) or not 0.0 < number <= 1.0:
                raise PrecisionError(f"calibration grid entries must be in (0, 1], got {value!r}")
            candidates.append(number)
        if not candidates:
            raise PrecisionError("calibration grid must not be empty")
    fitted = dict(profile.z)
    evidence: dict[str, Any] = {}
    for tier in Tier:
        subset = [r for r in records if r.tier is tier]
        if not subset:
            continue
        best_z, best_ll = fitted[tier], -math.inf
        for z in candidates:
            ll = 0.0
            for record in subset:
                p = predictive(temper_likelihood(record.likelihood, z), record.belief)[
                    record.observed
                ]
                ll += math.log(p) if p > 0 else -1e9
            if ll > best_ll:
                best_z, best_ll = z, ll
        fitted[tier] = best_z
        evidence[tier.value] = {"n": len(subset), "z": best_z, "log_likelihood": best_ll}
    ordered = [fitted[t] for t in Tier]
    for i in range(1, len(ordered)):
        ordered[i] = max(ordered[i], ordered[i - 1])
    monotone = {t: ordered[i] for i, t in enumerate(Tier)}
    return TrustProfile(
        name=name or f"{profile.name}-calibrated",
        z=monotone,
        k=dict(profile.k),
        unsigned_max_tier=profile.unsigned_max_tier,
        require_signatures=profile.require_signatures,
        surprise_threshold_nats=profile.surprise_threshold_nats,
        mappings=dict(profile.mappings),
        provenance={
            "derived_from": profile.hash,
            "method": "grid_search_heldout_predictive_log_likelihood",
            "grid": candidates,
            "evidence": evidence,
        },
    )
