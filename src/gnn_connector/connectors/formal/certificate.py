"""What a proof-assistant certificate states: scaled natural-number tensors and their shapes.

Lean and Coq certificates check well-formedness by computation on natural
numbers: each normalized tensor (``A``, ``B``, ``D``, ``E``) becomes integer
numerators over one common denominator (the least common multiple of its
entries' denominators, :mod:`core.rational`), stored as rows over its first
axis with the remaining axes flattened row-major. A column (CIR
``normalization: column``: one index of the trailing axes) is stochastic iff
its numerators sum to the denominator; a ``sum`` tensor iff all of them do.
The scaling is exact; it is the one step the certificate trusts this code for.

Dimension facts come from :func:`cir.factor.factored_model`: every ``B`` is
``n x n x k`` for its factor, ``D`` has ``n`` entries, ``A``'s trailing axes
are its factors' sizes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from gnn_connector.cir.factor import FactorError, factored_model, unravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import identifier
from gnn_connector.connectors.smtlib.encode import model_tensors
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.core.rational import DEFAULT_MAX_DENOMINATOR, RationalTensor

MAX_ENTRIES = 20_000


class CertificateError(ValueError):
    """The model cannot be stated with natural numbers (``loss`` says why)."""

    def __init__(self, message: str, loss: LossItem | None = None) -> None:
        super().__init__(message)
        self.loss = loss


@dataclass(frozen=True)
class Scaled:
    name: str  # identifier-safe
    tensor: str  # CIR name
    node: str
    shape: tuple[int, ...]
    normalization: str  # column | sum
    den: int
    rows: list[list[int]]  # [first axis][flattened rest]; one row for a vector

    @property
    def width(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    def columns(self) -> list[tuple[tuple[int, ...], int]]:
        """(column key, flat column index) in row-major order (``column`` tensors)."""
        rest = self.shape[1:]
        return [(unravel(c, rest), c) for c in range(self.width)]

    def column_sum(self, index: int) -> int:
        return sum(row[index] for row in self.rows)

    @property
    def stochastic(self) -> bool:
        if self.normalization == "sum":
            return sum(map(sum, self.rows)) == self.den
        return all(self.column_sum(c) == self.den for _, c in self.columns())


@dataclass(frozen=True)
class Dimension:
    """One shape fact: ``tensor`` axis ``axis`` has the size of ``what``."""

    tensor: str
    axis: int
    size: int
    what: str


@dataclass
class Statement:
    graph_id: str
    model_name: str
    tensors: list[Scaled]
    dimensions: list[Dimension]
    factors: dict[str, int]
    loss: list[LossItem]

    @property
    def tag(self) -> str:
        """A short identifier for the model: the first 12 hex digits of its graph id."""
        return self.graph_id.split(":", 1)[-1][:12] or "model"


def scale(tensor: RationalTensor, node: str, taken: set[str]) -> Scaled:
    flat = tensor.flat()
    if any(q < 0 for q in flat):
        raise CertificateError(
            f"{tensor.name} has negative entries: not a probability tensor",
            LossItem(
                "LOSS-CERT-NEGATIVE",
                LossSeverity.ERROR,
                f"{tensor.name} has negative entries, which natural numbers cannot state",
                scope=node,
            ),
        )
    den = 1
    for q in flat:
        den = math.lcm(den, Fraction(q).denominator)
    nums = [int(Fraction(q) * den) for q in flat]
    if tensor.normalization == "sum" or len(tensor.shape) <= 1:
        rows = [nums]
        normalization = "sum"
    else:
        width = math.prod(tensor.shape[1:])
        rows = [nums[i * width : (i + 1) * width] for i in range(tensor.shape[0])]
        normalization = "column"
    base = identifier(tensor.name or node)
    name, i = base, 1
    while name in taken:
        i += 1
        name = f"{base}_{i}"
    taken.add(name)
    return Scaled(name, tensor.name, node, tensor.shape, normalization, den, rows)


def statement(
    graph: CIRGraph,
    *,
    policy: str = "none",
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
    max_entries: int = MAX_ENTRIES,
) -> Statement:
    """The tensors and dimension facts a certificate states (CertificateError when it cannot)."""
    tensors, loss = model_tensors(graph, policy, max_denominator)
    if not tensors:
        raise CertificateError("the model has no normalized discrete tensor")
    if sum(math.prod(t.shape or (1,)) for _, t in tensors) > max_entries:
        raise CertificateError(
            f"more than {max_entries} tensor entries",
            LossItem(
                "LOSS-CERT-SIZE-CAP",
                LossSeverity.ERROR,
                f"more than {max_entries} entries (max_entries)",
            ),
        )
    taken: set[str] = set()
    scaled = [scale(t, node, taken) for node, t in tensors]
    dimensions: list[Dimension] = []
    factors: dict[str, int] = {}
    try:
        model = factored_model(graph)
    except FactorError as exc:
        loss.append(
            LossItem(
                "LOSS-CERT-DIMENSIONS",
                LossSeverity.WARN,
                f"no factored structure, so no dimension facts: {exc}",
            )
        )
    else:
        by_tensor = {s.tensor: s for s in scaled}
        for f in model.factors:
            factors[f.name] = f.size
            if f.b_name in by_tensor:
                dimensions += [
                    Dimension(f.b_name, 0, f.size, f"next {f.name}"),
                    Dimension(f.b_name, 1, f.size, f"previous {f.name}"),
                ]
            if f.d_name in by_tensor:
                dimensions.append(Dimension(f.d_name, -1, f.size, f.name))
        for m in model.modalities:
            if m.a_name in by_tensor:
                sizes = {f.name: f.size for f in model.factors}
                dimensions.append(Dimension(m.a_name, 0, m.size, m.name))
                for axis, dep in enumerate(m.depends_on, start=1):
                    dimensions.append(Dimension(m.a_name, axis, sizes[dep], dep))
        if model.notes:
            loss.append(LossItem("LOSS-FACTOR-PARTIAL", LossSeverity.WARN, "; ".join(model.notes)))
    return Statement(
        graph.graph_id,
        str(graph.metadata.get("model_name") or "model"),
        scaled,
        dimensions,
        factors,
        loss,
    )


def comment_text(text: Any, limit: int = 200) -> str:
    """Text safe inside any comment of Lean or Coq: one line, no comment delimiters."""
    out = str(text)
    for token in ("-/", "/-", "*)", "(*"):
        out = out.replace(token, " ")
    return " ".join(out.split())[:limit]
