"""Discretization and quantization strategies (SPEC 24.6, issue #22).

A strategy turns a reading into a category index of an observation or state
factor. Every strategy is declared as data, deterministic given its
declaration and the data, and attested by the hash of its declaration (which,
for fitted strategies, includes the fitted parameters and the hash of the
window they were fitted on):

* ``fixed``: increasing bin edges (``observation.jsonl``'s ``discretize``
  list); values outside are clipped to the end bins and flagged;
* ``quantile``: ``bins`` equal-mass bins fitted on a declared calibration
  window (explicit values, or the readings of a time window), linear
  interpolation between order statistics (Hyndman and Fan type 7);
* ``ordinal``: a hand-specified scale: labels mapped to levels, and/or
  thresholds for numbers;
* ``soft``: fixed edges with Gaussian uncertainty: probabilities per bin (the
  end bins absorb the tails), rounded to :data:`SOFT_DECIMALS` decimal places so
  records do not depend on the platform's ``erfc`` (glibc and macOS differ in
  the last bit), index = most probable bin;
* ``spatial``: a point to a cell of a :mod:`gnn_connector.core.spatial` index.

k-means is not implemented (SPEC 24.6 lists it); declare it and the strategy
is refused, not approximated.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gnn_connector.core import spatial
from gnn_connector.core.hashing import content_hash

KINDS = ("fixed", "quantile", "ordinal", "soft", "spatial")
# Soft-bin probabilities are rounded to this many decimal places: math.erfc comes from the
# C library, whose last bit differs across platforms; rounding keeps records (and golden
# files) identical on every platform.
SOFT_DECIMALS = 12


class DiscretizationError(ValueError):
    """A strategy declaration or a value the strategy cannot bin."""


@dataclass(frozen=True)
class Binned:
    index: int
    clipped: bool = False
    probabilities: tuple[float, ...] | None = None


def _edges(raw: Any, what: str = "edges") -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise DiscretizationError(f"{what}: at least two numbers")
    try:
        edges = tuple(float(e) for e in raw)
    except OverflowError:
        raise DiscretizationError(f"{what}: number outside the finite float range") from None
    except (TypeError, ValueError):
        raise DiscretizationError(f"{what}: numbers only, got {raw!r}") from None
    if not all(math.isfinite(e) for e in edges) or not all(
        a < b for a, b in itertools.pairwise(edges)
    ):
        raise DiscretizationError(f"{what} must be finite and strictly increasing: {raw!r}")
    return edges


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiscretizationError(f"{value!r} is not a number")
    try:
        number = float(value)
    except OverflowError:
        raise DiscretizationError("number outside the finite float range") from None
    if not math.isfinite(number):
        raise DiscretizationError(f"{value!r} is not finite")
    return number


def bin_index(value: float, edges: Sequence[float]) -> tuple[int, bool]:
    """Bin index for ``value`` over increasing ``edges``; clipped=True when outside.

    Bins are ``[e_i, e_{i+1})`` except the last, which includes its upper edge.
    """
    if value < edges[0]:
        return 0, True
    for index in range(len(edges) - 1):
        if edges[index] <= value < edges[index + 1]:
            return index, False
    return len(edges) - 2, value != edges[-1]


class Strategy:
    """A declared strategy; subclasses implement :meth:`apply`."""

    kind = ""

    def declaration(self) -> dict[str, Any]:
        raise NotImplementedError

    @property
    def hash(self) -> str:
        return content_hash(self.declaration())

    @property
    def size(self) -> int:
        raise NotImplementedError

    def apply(self, value: Any, uncertainty: float | None = None) -> Binned:
        raise NotImplementedError

    def record(self) -> dict[str, Any]:
        """What attestations bind: the declaration and its hash."""
        return {"strategy": self.kind, "hash": self.hash, "declaration": self.declaration()}


@dataclass(frozen=True, eq=False)
class FixedBins(Strategy):
    edges: tuple[float, ...]
    kind = "fixed"

    @classmethod
    def of(cls, edges: Any) -> FixedBins:
        return cls(_edges(edges))

    def declaration(self) -> dict[str, Any]:
        return {"strategy": self.kind, "edges": list(self.edges)}

    @property
    def size(self) -> int:
        return len(self.edges) - 1

    def apply(self, value: Any, uncertainty: float | None = None) -> Binned:
        index, clipped = bin_index(_number(value), self.edges)
        return Binned(index, clipped)


def quantile(sorted_values: Sequence[float], p: float) -> float:
    """Type-7 quantile of already sorted values."""
    h = (len(sorted_values) - 1) * p
    low = math.floor(h)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (h - low) * (sorted_values[high] - sorted_values[low])


@dataclass(frozen=True, eq=False)
class QuantileBins(Strategy):
    bins: int
    window: dict[str, Any]  # the declared calibration window
    window_hash: str
    edges: tuple[float, ...]
    kind = "quantile"

    @classmethod
    def fit(cls, bins: Any, values: Sequence[float], window: Mapping[str, Any]) -> QuantileBins:
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise DiscretizationError("quantile bins: a positive integer")
        data = sorted(_number(v) for v in values)
        if len(data) < 2:
            raise DiscretizationError("quantile window holds fewer than two values")
        edges = [quantile(data, k / bins) for k in range(bins + 1)]
        if not all(a < b for a, b in itertools.pairwise(edges)):
            raise DiscretizationError(
                f"quantile window cannot support {bins} bins: repeated quantiles {edges}"
            )
        return cls(bins, dict(window), content_hash(data), tuple(edges))

    def declaration(self) -> dict[str, Any]:
        return {
            "strategy": self.kind,
            "bins": self.bins,
            "method": "linear (type 7)",
            "window": self.window,
            "window_hash": self.window_hash,
            "edges": list(self.edges),
        }

    @property
    def size(self) -> int:
        return self.bins

    def apply(self, value: Any, uncertainty: float | None = None) -> Binned:
        index, clipped = bin_index(_number(value), self.edges)
        return Binned(index, clipped)


@dataclass(frozen=True, eq=False)
class OrdinalScale(Strategy):
    levels: tuple[str, ...]
    labels: tuple[tuple[str, int], ...] = ()  # label -> level
    thresholds: tuple[float, ...] = ()  # numbers: level = count of thresholds <= value
    kind = "ordinal"

    @classmethod
    def of(cls, data: Mapping[str, Any]) -> OrdinalScale:
        levels = data.get("levels")
        if not isinstance(levels, list) or not levels or len(set(map(str, levels))) != len(levels):
            raise DiscretizationError("ordinal: levels is a list of distinct names")
        names = [str(x) for x in levels]
        raw_map = data.get("map") or {}
        if not isinstance(raw_map, Mapping):
            raise DiscretizationError("ordinal: map is {label: level name}")
        labels = []
        for label, level in raw_map.items():
            if str(level) not in names:
                raise DiscretizationError(f"ordinal: {label!r} maps to unknown level {level!r}")
            labels.append((str(label), names.index(str(level))))
        thresholds: tuple[float, ...] = ()
        if data.get("thresholds") is not None:
            raw = data["thresholds"]
            if not isinstance(raw, list) or len(raw) != len(names) - 1:
                raise DiscretizationError("ordinal: one threshold between each pair of levels")
            thresholds = tuple(_number(t) for t in raw)
            if not all(a < b for a, b in itertools.pairwise(thresholds)):
                raise DiscretizationError(f"ordinal: thresholds must increase: {raw!r}")
        if not labels and not thresholds:
            raise DiscretizationError("ordinal: give a label map, thresholds, or both")
        return cls(tuple(names), tuple(sorted(labels)), thresholds)

    def declaration(self) -> dict[str, Any]:
        out: dict[str, Any] = {"strategy": self.kind, "levels": list(self.levels)}
        if self.labels:
            out["map"] = {label: self.levels[level] for label, level in self.labels}
        if self.thresholds:
            out["thresholds"] = list(self.thresholds)
        return out

    @property
    def size(self) -> int:
        return len(self.levels)

    def apply(self, value: Any, uncertainty: float | None = None) -> Binned:
        if isinstance(value, str):
            for label, level in self.labels:
                if label == value:
                    return Binned(level)
            if value in self.levels:
                return Binned(self.levels.index(value))
            raise DiscretizationError(f"ordinal: {value!r} is not on the scale")
        if not self.thresholds:
            raise DiscretizationError("ordinal: this scale maps labels, not numbers")
        number = _number(value)
        return Binned(sum(1 for t in self.thresholds if t <= number))


def _phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@dataclass(frozen=True, eq=False)
class SoftBins(Strategy):
    edges: tuple[float, ...]
    sigma: float
    use_reading_uncertainty: bool = False
    kind = "soft"

    @classmethod
    def of(cls, data: Mapping[str, Any]) -> SoftBins:
        sigma = _number(data.get("sigma"))
        if sigma <= 0:
            raise DiscretizationError("soft: sigma > 0")
        return cls(_edges(data.get("edges")), sigma, bool(data.get("use_reading_uncertainty")))

    def declaration(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "strategy": self.kind,
            "edges": list(self.edges),
            "sigma": self.sigma,
            "kernel": "gaussian",
        }
        if self.use_reading_uncertainty:
            out["use_reading_uncertainty"] = True
        return out

    @property
    def size(self) -> int:
        return len(self.edges) - 1

    def apply(self, value: Any, uncertainty: float | None = None) -> Binned:
        x = _number(value)
        sigma = self.sigma
        if self.use_reading_uncertainty and uncertainty is not None:
            sigma = _number(uncertainty)
            if sigma <= 0:
                raise DiscretizationError("soft: a reading's uncertainty must be > 0")
        cuts = [_phi((e - x) / sigma) for e in self.edges[1:-1]]
        cdf = [0.0, *cuts, 1.0]
        probabilities = tuple(max(0.0, b - a) for a, b in itertools.pairwise(cdf))
        total = sum(probabilities)
        probabilities = tuple(round(p / total, SOFT_DECIMALS) for p in probabilities)
        index = max(range(len(probabilities)), key=lambda i: (probabilities[i], -i))
        _, clipped = bin_index(x, self.edges)
        return Binned(index, clipped, probabilities)


@dataclass(frozen=True, eq=False)
class SpatialBins(Strategy):
    index: spatial.SpatialIndex
    kind = "spatial"

    def declaration(self) -> dict[str, Any]:
        return {"strategy": self.kind, "index": self.index.declaration()}

    @property
    def size(self) -> int:
        return self.index.size

    def apply(self, value: Any, uncertainty: float | None = None) -> Binned:
        try:
            return Binned(self.index.cell(spatial.point(value)))
        except spatial.SpatialError as exc:
            raise DiscretizationError(str(exc)) from None


def from_declaration(raw: Any, fit_values: Sequence[float] | None = None) -> Strategy:
    """A strategy from its declaration: a list of edges (``fixed``) or ``{strategy: ...}``.

    ``quantile`` needs the window's values: ``window: {values: [...]}`` in the
    declaration, or ``fit_values`` gathered by the caller from the declared window.
    """
    if isinstance(raw, list):
        return FixedBins.of(raw)
    if not isinstance(raw, Mapping):
        raise DiscretizationError(f"a discretization is a list of edges or a mapping, not {raw!r}")
    kind = raw.get("strategy")
    if kind == "fixed":
        return FixedBins.of(raw.get("edges"))
    if kind == "quantile":
        window = raw.get("window")
        if not isinstance(window, Mapping):
            raise DiscretizationError("quantile: declare the calibration window")
        values = window.get("values") if fit_values is None else fit_values
        if values is None:
            raise DiscretizationError("quantile: the window holds no values")
        declared = {k: v for k, v in window.items() if k != "values"} or {"values": "inline"}
        return QuantileBins.fit(raw.get("bins"), list(values), declared)
    if kind == "ordinal":
        return OrdinalScale.of(raw)
    if kind == "soft":
        return SoftBins.of(raw)
    if kind == "spatial":
        index = raw.get("index")
        if not isinstance(index, Mapping):
            raise DiscretizationError("spatial: declare the index")
        try:
            return SpatialBins(spatial.index_from_declaration(index))
        except spatial.SpatialError as exc:
            raise DiscretizationError(str(exc)) from None
    raise DiscretizationError(f"unknown strategy {kind!r}; implemented: {', '.join(KINDS)}")
