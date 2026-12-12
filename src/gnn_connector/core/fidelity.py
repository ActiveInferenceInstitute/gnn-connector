"""Fidelity levels L0-L3 (SPEC 7.1) and tensor tolerances (GC-FID-011)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

DEFAULT_RTOL = 1e-9
DEFAULT_ATOL = 1e-12


class Level(StrEnum):
    L0 = "L0"  # metadata: labels, links, citations, ontology URIs
    L1 = "L1"  # structural: variables, connectivity, control constructs
    L2 = "L2"  # parametric: tensors, units, normalization
    L3 = "L3"  # behavioral: verified equivalence with proof or numeric witness

    @property
    def rank(self) -> int:
        return int(self.value[1])

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Level):
            return NotImplemented
        return self.rank >= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Level):
            return NotImplemented
        return self.rank > other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Level):
            return NotImplemented
        return self.rank <= other.rank

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Level):
            return NotImplemented
        return self.rank < other.rank


def close(a: float, b: float, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL) -> bool:
    """``|a - b| <= atol + rtol * |b|`` (numpy.isclose semantics, asymmetric in b)."""
    return abs(a - b) <= atol + rtol * abs(b)


def tensors_close(a: Any, b: Any, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL) -> bool:
    """Element-wise closeness of two nested numeric lists with identical shape."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            tensors_close(x, y, rtol, atol) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return close(float(a), float(b), rtol, atol)
    return bool(a == b)


def nested_shape(value: Any) -> list[int]:
    """Shape of a rectangular nested list; raises ValueError when ragged."""
    if not isinstance(value, (list, tuple)):
        return []
    if not value:
        return [0]
    inner = [nested_shape(item) for item in value]
    if any(shape != inner[0] for shape in inner):
        raise ValueError("ragged tensor")
    return [len(value), *inner[0]]
