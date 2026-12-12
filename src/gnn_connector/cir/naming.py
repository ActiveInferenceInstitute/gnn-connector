"""GNN names for variables and tensors read from other formats.

GNN pairs a hidden-state factor with its tensors by the name's suffix
(``s_q`` with ``B_q`` and ``D_q``; ``s`` with ``B`` and ``D``; see
:mod:`cir.views`), and observations likewise (``o_qc`` with ``A_qc``). Importers
whose sources name factors freely (SPM labels, Bayesian-network variables)
use these helpers so the names they make pair the same way.
"""

from __future__ import annotations

import re
from collections.abc import Sequence


def identifier(label: str | None, prefix: str, fallback: str) -> str:
    """A GNN name for a foreign label (``where`` -> ``s_where``); ``fallback`` without one."""
    if not label:
        return fallback
    name = re.sub(r"\W+", "_", label.strip(), flags=re.ASCII).strip("_")
    if not name:
        return fallback
    if name == prefix or name.startswith(prefix + "_"):
        return name
    return f"{prefix}_{name}"


def owner_names(labels: Sequence[str | None], prefix: str) -> list[str]:
    """GNN names for factors (``s``) or modalities (``o``) from their source labels.

    A label that is already an identifier is kept when the tensor names it
    implies (``B``/``B_q`` by the name's suffix, as GNN pairs them) are distinct;
    otherwise every label is prefixed (``where`` -> ``s_where``, tensors
    ``B_where``). Unlabeled entries are ``s`` (alone) or ``s_1``, ``s_2``, ...
    """
    count = len(labels)
    fallback = [prefix if count == 1 else f"{prefix}_{i + 1}" for i in range(count)]
    plain = [
        label.strip() if label and re.fullmatch(r"[A-Za-z_]\w*", label.strip()) else None
        for label in labels
    ]
    kept = [p if p is not None else fallback[i] for i, p in enumerate(plain)]
    if len({suffix(n) for n in kept}) == count and len(set(kept)) == count:
        return kept
    return unique([identifier(label, prefix, fallback[i]) for i, label in enumerate(labels)])


def suffix(name: str) -> str:
    return name.split("_", 1)[1] if "_" in name else ""


def tensor_name(family: str, owner: str) -> str:
    tail = suffix(owner)
    return f"{family}_{tail}" if tail else family


def unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for name in names:
        count = seen.get(name, 0)
        seen[name] = count + 1
        out.append(name if count == 0 else f"{name}_{count + 1}")
    return out
