"""Exact rational tensors with declared rounding.

PRISM, Storm/JANI, SMT-LIB and Lean exports need probabilities that sum to
exactly 1, while GNN tensors are floats (often decimal literals such as
``0.33333``). This service turns a tensor into exact rationals and states what
it changed.

Values
    The original decimal literal when it is known: :func:`literals_from_gnn`
    reads the verbatim ``InitialParameterization`` text (from the GNN source, or
    from ``metadata.sections`` when a record keeps that section verbatim). A
    literal is used only when its flattened values equal the tensor's floats
    exactly, so a reordered or reshaped tensor falls back safely. Otherwise
    ``Fraction.from_float(x).limit_denominator(max_denominator)``: with the
    default bound (10**6) every decimal with at most six places comes back
    exactly. Integers are exact. The source is recorded per tensor.

Renormalization, declared per export (:class:`Policy`)
    ``exact`` refuses a column that does not sum to 1; ``last-entry`` adds the
    residual to the last entry of the column's support; ``proportional`` divides
    the column by its sum. Neither changes a column's support, and both refuse
    negative entries, empty columns and a residual that would empty or flip
    the last entry. Every changed tensor gets one ``LOSS-RATIONAL-RENORMALIZED``
    item carrying the column count and the maximum residual magnitude (``info``
    when that is within the GC-FID-011 tolerance, float noise; ``warn``
    otherwise); the residual of every column is returned as data.

Columns follow the CIR ``normalization`` attribute: ``column`` sums over the
first axis for every index of the others (``A[o, s...]``, ``B[s', s, a]``),
``sum`` sums the whole tensor (``D``, ``E``), ``none`` is never renormalized.

Output: rational strings (``"1/3"``, ``"1"``) and decimal strings at a stated
precision (round half to even), plus floats for round-trip checks.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from enum import StrEnum
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from gnn_connector.core.fidelity import DEFAULT_ATOL, nested_shape
from gnn_connector.core.loss import LossItem, LossSeverity

if TYPE_CHECKING:  # pragma: no cover - typing only: core does not import cir
    from gnn_connector.cir.graph import CIRGraph

DEFAULT_MAX_DENOMINATOR = 10**6
DEFAULT_PRECISION = 12
RENORMALIZED = "LOSS-RATIONAL-RENORMALIZED"
REFUSED = "LOSS-RATIONAL-REFUSED"
_DECIMAL = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_ASSIGNMENT = re.compile(r"^\s*([^\s=#{}()]+)\s*=\s*\{", re.MULTILINE)
_SECTION = re.compile(r"^##\s*InitialParameterization\s*$", re.MULTILINE)


class Policy(StrEnum):
    EXACT = "exact"
    LAST_ENTRY = "last-entry"
    PROPORTIONAL = "proportional"


class RationalError(ValueError):
    """The tensor cannot be made exact under the declared policy (a refusal)."""


# ------------------------------------------------------------------ scalars
def parse_decimal(text: str) -> Fraction:
    """A decimal literal (``0.33333``, ``-1e-3``) as the exact rational it denotes."""
    text = text.strip()
    if not _DECIMAL.match(text):
        raise RationalError(f"not a decimal literal: {text!r}")
    return Fraction(text)


def from_float(value: float | int, max_denominator: int = DEFAULT_MAX_DENOMINATOR) -> Fraction:
    """The closest rational with a denominator at most ``max_denominator`` (ints exact)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RationalError(f"not a number: {value!r}")
    if isinstance(value, int):
        return Fraction(value)
    if not math.isfinite(value):
        raise RationalError(f"non-finite value {value!r}")
    return Fraction.from_float(value).limit_denominator(max_denominator)


def rational_string(value: Fraction) -> str:
    return (
        str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    )


def decimal_string(value: Fraction, precision: int = DEFAULT_PRECISION) -> str:
    """``value`` with exactly ``precision`` digits after the point, rounded half to even."""
    if precision < 0:
        raise ValueError("precision must be non-negative")
    with localcontext() as ctx:
        ctx.prec = precision + len(str(abs(value.numerator) // value.denominator)) + 10
        exact = Decimal(value.numerator) / Decimal(value.denominator)
        rounded = exact.quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_EVEN)
    text = format(rounded, "f")
    return text[1:] if rounded == 0 and text.startswith("-") else text


# ------------------------------------------------------------------ literals
def literals_from_gnn(text: str) -> dict[str, list[str]]:
    """Verbatim number literals of every ``name={...}`` in InitialParameterization.

    ``text`` is a GNN Markdown file (the section is located) or the section's
    body. Values are flattened in reading order; comments are ignored.
    """
    match = _SECTION.search(text)
    if match:
        body = text[match.end() :]
        following = re.search(r"^##\s", body, re.MULTILINE)
        body = body[: following.start()] if following else body
    else:
        body = text
    body = "\n".join(line.split("#", 1)[0] for line in body.splitlines())
    out: dict[str, list[str]] = {}
    for found in _ASSIGNMENT.finditer(body):
        depth, end = 0, None
        for index in range(found.end() - 1, len(body)):
            depth += {"{": 1, "}": -1}.get(body[index], 0)
            if depth == 0:
                end = index
                break
        if end is not None:
            out[found.group(1)] = _NUMBER.findall(body[found.end() : end])
    return out


def literals_for(graph: CIRGraph, source_text: str | None = None) -> dict[str, list[str]]:
    """Literals from the GNN source when given, else from a verbatim metadata section."""
    if source_text is not None:
        return literals_from_gnn(source_text)
    section = (graph.metadata.get("sections") or {}).get("InitialParameterization")
    return literals_from_gnn(section) if isinstance(section, str) else {}


# ------------------------------------------------------------------- tensors
def _flatten(values: Any) -> list[Any]:
    if isinstance(values, (list, tuple)):
        return [x for item in values for x in _flatten(item)]
    return [values]


def _unflatten(flat: Sequence[Any], shape: Sequence[int]) -> Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    step = math.prod(shape[1:])
    return [_unflatten(flat[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


def _map(values: Any, fn: Any) -> Any:
    if isinstance(values, list):
        return [_map(item, fn) for item in values]
    return fn(values)


@dataclass(frozen=True)
class RationalTensor:
    """Exact values of one tensor, with where they came from."""

    name: str
    shape: tuple[int, ...]
    values: Any  # nested lists of Fraction (a Fraction for a scalar)
    normalization: str = "none"
    source: str = "float"  # literal | float | integer
    max_denominator: int = DEFAULT_MAX_DENOMINATOR

    def flat(self) -> list[Fraction]:
        return list(_flatten(self.values))

    def strings(self) -> Any:
        return _map(self.values, rational_string)

    def decimals(self, precision: int = DEFAULT_PRECISION) -> Any:
        return _map(self.values, lambda q: decimal_string(q, precision))

    def floats(self) -> Any:
        return _map(self.values, float)

    def columns(self) -> Iterator[tuple[tuple[int, ...], list[int]]]:
        """(column key, flat indices) per normalized column, in row-major key order."""
        flat_size = math.prod(self.shape) if self.shape else 1
        if self.normalization == "sum" or len(self.shape) <= 1:
            yield (), list(range(flat_size))
            return
        rest = math.prod(self.shape[1:])
        for offset in range(rest):
            yield (
                _unravel(offset, self.shape[1:]),
                [r * rest + offset for r in range(self.shape[0])],
            )

    def with_flat(self, flat: Sequence[Fraction]) -> RationalTensor:
        return RationalTensor(
            self.name,
            self.shape,
            _unflatten(list(flat), self.shape),
            self.normalization,
            self.source,
            self.max_denominator,
        )

    def to_dict(self, precision: int = DEFAULT_PRECISION) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "normalization": self.normalization,
            "source": self.source,
            "max_denominator": self.max_denominator,
            "rational": self.strings(),
            "decimal": self.decimals(precision),
            "precision": precision,
        }


def _unravel(index: int, shape: Sequence[int]) -> tuple[int, ...]:
    out = []
    for size in reversed(shape):
        index, digit = divmod(index, size)
        out.append(digit)
    return tuple(reversed(out))


def rational_tensor(
    values: Any,
    *,
    name: str = "",
    normalization: str = "none",
    literals: Sequence[str] | None = None,
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
) -> RationalTensor:
    """Exact values for a nested numeric tensor; literals win when they match exactly."""
    try:
        shape = tuple(nested_shape(values))
    except ValueError as exc:
        raise RationalError(f"{name or 'tensor'}: {exc}") from None
    flat = _flatten(values)
    if literals is not None and len(literals) == len(flat):
        try:
            exact = [parse_decimal(text) for text in literals]
        except RationalError:
            exact = []
        if exact and all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and float(q) == float(v)
            for q, v in zip(exact, flat, strict=True)
        ):
            return RationalTensor(
                name, shape, _unflatten(exact, shape), normalization, "literal", max_denominator
            )
    converted = [from_float(v, max_denominator) for v in flat]
    source = "integer" if all(isinstance(v, int) for v in flat) else "float"
    return RationalTensor(
        name, shape, _unflatten(converted, shape), normalization, source, max_denominator
    )


@dataclass
class Renormalized:
    tensor: RationalTensor
    residuals: dict[tuple[int, ...], Fraction]  # column -> 1 - original sum (changed only)
    columns: int
    policy: Policy

    @property
    def max_residual(self) -> Fraction:
        return max((abs(r) for r in self.residuals.values()), default=Fraction(0))

    def loss(self) -> LossItem | None:
        if not self.residuals:
            return None
        largest = self.max_residual
        severity = LossSeverity.INFO if largest <= DEFAULT_ATOL else LossSeverity.WARN
        return LossItem(
            RENORMALIZED,
            severity,
            f"{self.policy.value} renormalized {len(self.residuals)} of {self.columns} "
            f"column(s) of {self.tensor.name or 'tensor'}; max |residual| "
            f"{rational_string(largest)} (~{float(largest):.3g})",
            scope=self.tensor.name or None,
        )

    def residual_strings(self) -> dict[str, str]:
        return {
            ",".join(map(str, key)) or "*": rational_string(value)
            for key, value in sorted(self.residuals.items())
        }


def renormalize(tensor: RationalTensor, policy: Policy | str = Policy.EXACT) -> Renormalized:
    """Make every normalized column sum to exactly 1 under ``policy`` (or refuse)."""
    policy = Policy(policy)
    if tensor.normalization not in ("column", "sum"):
        return Renormalized(tensor, {}, 0, policy)
    flat = tensor.flat()
    label = tensor.name or "tensor"
    if any(q < 0 for q in flat):
        raise RationalError(f"{label} has negative entries: not a stochastic tensor")
    residuals: dict[tuple[int, ...], Fraction] = {}
    count = 0
    for key, indices in tensor.columns():
        count += 1
        total = sum((flat[i] for i in indices), Fraction(0))
        residual = 1 - total
        if residual == 0:
            continue
        where = f"{label} column {key or '*'}"
        if total == 0:
            raise RationalError(f"{where} is all zero: no support to renormalize")
        if policy is Policy.EXACT:
            raise RationalError(
                f"{where} sums to {rational_string(total)}, not 1 (policy exact refuses)"
            )
        if policy is Policy.PROPORTIONAL:
            for i in indices:
                flat[i] = flat[i] / total
        else:
            last = max(i for i in indices if flat[i] != 0)
            if flat[last] + residual <= 0:
                raise RationalError(
                    f"{where}: the residual {rational_string(residual)} would empty its last entry"
                )
            flat[last] += residual
        residuals[key] = residual
    return Renormalized(tensor.with_flat(flat), residuals, count, policy)


# --------------------------------------------------------------------- graph
@dataclass
class Rationalized:
    """Every distribution of a model, exact, with the declared policy's record."""

    policy: Policy
    max_denominator: int
    tensors: dict[str, RationalTensor] = field(default_factory=dict)
    residuals: dict[str, dict[str, str]] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)
    loss: list[LossItem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refused

    def to_dict(self, precision: int = DEFAULT_PRECISION) -> dict[str, Any]:
        return {
            "policy": self.policy.value,
            "max_denominator": self.max_denominator,
            "precision": precision,
            "tensors": {n: t.to_dict(precision) for n, t in sorted(self.tensors.items())},
            "residuals": dict(sorted(self.residuals.items())),
            "refused": dict(sorted(self.refused.items())),
            "loss": [item.to_dict() for item in self.loss],
        }


def rationalize_graph(
    graph: CIRGraph,
    *,
    policy: Policy | str = Policy.EXACT,
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
    literals: Mapping[str, Sequence[str]] | None = None,
    source_text: str | None = None,
) -> Rationalized:
    """Exact tensors for every numeric distribution of ``graph``.

    A tensor the policy refuses is listed in ``refused`` and adds an ``error``
    ``LOSS-RATIONAL-REFUSED`` item, so an export that reports this loss fails.
    """
    out = Rationalized(Policy(policy), max_denominator)
    known = dict(literals) if literals is not None else literals_for(graph, source_text)
    for node in graph.distributions():
        values = node.get("values")
        name = str(node.get("name") or node.id)
        if not isinstance(values, list):
            continue
        try:
            tensor = rational_tensor(
                values,
                name=name,
                normalization=str(node.get("normalization") or "none"),
                literals=known.get(name),
                max_denominator=max_denominator,
            )
            result = renormalize(tensor, out.policy)
        except RationalError as exc:
            out.refused[name] = str(exc)
            out.loss.append(LossItem(REFUSED, LossSeverity.ERROR, str(exc), scope=name))
            continue
        out.tensors[name] = result.tensor
        if result.residuals:
            out.residuals[name] = result.residual_strings()
        item = result.loss()
        if item is not None:
            out.loss.append(item)
    return out
