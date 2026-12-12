"""SPM ``MDP`` structures <-> GNN-CIR (no MATLAB, no numpy: plain nested lists).

The MAT file itself is read and written by ``data/tools/spm_mat.py`` in the
pinned ``spm`` tool environment; this module maps the decoded value tree
(see that script's docstring) to CIR and back. Field meanings follow
``spm_MDP_VB_X.m`` and ``spm_MDP_check.m`` (SPM, GitHub ``spm/spm``):

==========================  ===============================================
SPM                         GNN-CIR
==========================  ===============================================
``B{f}(Ns,Ns,Nu)``          hidden-state factor ``s_*`` and ``B_*`` (next,
                            previous, action: GNN's canonical order)
``D{f}(Ns,1)``              ``D_*`` (normalized as ``spm_norm`` does)
``A{g}(No,Ns(1),...)``      observation ``o_*`` and ``A_*``; ``MDP.id.A{g}``
                            (``spm_MDP_VB_XXX``) names the factors it spans
``C{g}(No,T)``              ``C_*`` log-preferences; a time-varying ``C`` keeps
                            its first column (``LOSS-SPM-C-TIME``)
``E(P,1)``                  ``E`` (prior over the allowable policies)
``a b c d e``               ``dirichlet_<tensor>`` concentration parameters
``U(1,P,F)`` / ``V``        control groups: factors that move together share
                            one action variable ``u_*``
``T``                       ``num_timesteps`` and ``ModelTimeHorizon``
``label``                   factor, state, modality, outcome, action names
==========================  ===============================================

Everything else (precisions, simulation traces, outputs of a previous run,
hierarchical ``MDP.MDP``/``link``, function handles) is reported as loss and
never evaluated.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.naming import owner_names, tensor_name
from gnn_connector.cir.naming import unique as _unique
from gnn_connector.cir.views import categorical_factors
from gnn_connector.core.loss import LossItem, LossSeverity

FIELD = "LOSS-SPM-FIELD"
NORMALIZED = "LOSS-SPM-NORMALIZED"
C_TIME = "LOSS-SPM-C-TIME"
POLICIES = "LOSS-SPM-POLICIES"
HIERARCHY = "LOSS-SPM-HIERARCHY"
DEFAULT = "LOSS-SPM-DEFAULT"
STRUCT_ARRAY = "LOSS-SPM-STRUCT-ARRAY"
DIRICHLET = {"a": "A", "b": "B", "c": "C", "d": "D", "e": "E"}
MODEL_FIELDS = frozenset({"A", "B", "C", "D", "E", "T", "U", "V", "label", "id", *DIRICHLET})
# Outputs of a previous spm_MDP_VB_X / _XXX run: data about one run, not the model.
OUTPUT_FIELDS = frozenset(
    {
        "P", "Q", "X", "R", "Y", "Z", "F", "G", "H", "Fa", "Fb", "Fc", "Fd", "Fe",
        "un", "vn", "xn", "wn", "dn", "rt", "v", "w", "mdp",
    }
)  # fmt: skip


# True states, outcomes and actions that drive one simulation (spm_MDP_VB_X "optional").
DATA_FIELDS = frozenset({"s", "o", "O", "u", "n", "m"})


class MdpError(ValueError):
    """The value tree is not an MDP structure this mapping can read or write."""


# ----------------------------------------------------------- nested lists
def shape_of(values: Any) -> list[int]:
    out = []
    while isinstance(values, list):
        out.append(len(values))
        values = values[0] if values else None
    return out


def flatten(values: Any) -> list[Any]:
    if isinstance(values, list):
        return [x for v in values for x in flatten(v)]
    return [values]


def nest(flat: Sequence[Any], shape: Sequence[int]) -> Any:
    if not shape:
        return flat[0]
    size = math.prod(shape[1:])
    return [nest(flat[i * size : (i + 1) * size], shape[1:]) for i in range(shape[0])]


def reshape(values: Any, shape: Sequence[int]) -> Any:
    """Same row-major data, new shape (only adds or removes singleton axes here)."""
    flat = flatten(values)
    if len(flat) != math.prod(shape):
        raise MdpError(f"cannot reshape {shape_of(values)} to {list(shape)}")
    return nest(flat, shape)


def at(values: Any, index: Sequence[int]) -> Any:
    for i in index:
        values = values[i]
    return values


def matlab_shape(shape: Sequence[int]) -> list[int]:
    """MATLAB drops trailing singleton dimensions beyond the second."""
    out = list(shape)
    while len(out) > 2 and out[-1] == 1:
        out.pop()
    if len(out) == 1:
        out.append(1)  # vectors are columns
    return out


def column_normalize(values: Any, shape: Sequence[int]) -> tuple[Any, int, int]:
    """``spm_norm``: columns (axis 0) divided by their sum; zero columns become uniform.

    Returns (tensor, columns changed, zero columns).
    """
    n = shape[0]
    rest = list(shape[1:])
    flat = flatten(values)
    stride = math.prod(rest) if rest else 1
    changed = zeros = 0
    out = list(flat)
    for column in range(stride):
        cells = [column + i * stride for i in range(n)]
        total = sum(float(flat[c]) for c in cells)
        if total == 0.0:
            zeros += 1
            for c in cells:
                out[c] = 1.0 / n
            continue
        if total != 1.0:
            normalized = [float(flat[c]) / total for c in cells]
            if any(abs(a - float(flat[c])) > 1e-12 for a, c in zip(normalized, cells, strict=True)):
                changed += 1
                for a, c in zip(normalized, cells, strict=True):
                    out[c] = a
    return nest([float(x) for x in out], list(shape)), changed, zeros


# ------------------------------------------------------------- value tree
def _number(value: Any, where: str) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    raise MdpError(f"{where}: {value!r} is not a finite number")


def array(node: Any, where: str) -> tuple[list[int], Any]:
    """(MATLAB shape, nested float values) of an array node."""
    if not isinstance(node, dict) or node.get("t") != "array":
        kind = node.get("t") if isinstance(node, dict) else type(node).__name__
        raise MdpError(f"{where} is a {kind}, not a numeric array")
    shape = [int(s) for s in node.get("shape") or []]
    if any(s == 0 for s in shape):
        return shape, []
    flat = [_number(x, where) for x in flatten(node.get("data"))]
    if len(flat) != math.prod(shape):
        raise MdpError(f"{where}: data does not match shape {shape}")
    return shape, nest(flat, shape)


def items(node: Any, where: str) -> list[Any]:
    """Cell items (MATLAB linear order); a bare array is ``{array}`` as ``spm_MDP_check`` does."""
    if isinstance(node, dict) and node.get("t") == "cell":
        return list(node.get("items") or [])
    if isinstance(node, dict) and node.get("t") == "array":
        return [node]
    raise MdpError(f"{where} is neither a cell array nor a numeric array")


def text(node: Any) -> str | None:
    if isinstance(node, dict) and node.get("t") == "char":
        value = node.get("value")
        return " ".join(value) if isinstance(value, list) else str(value)
    return None


def texts(node: Any) -> list[str | None]:
    if isinstance(node, dict) and node.get("t") == "cell":
        return [text(x) for x in node.get("items") or []]
    single = text(node)
    return [single] if single is not None else []


def scalar(node: Any, where: str) -> float:
    shape, values = array(node, where)
    flat = flatten(values)
    if len(flat) != 1:
        raise MdpError(f"{where} must be a scalar, got shape {shape}")
    return float(flat[0])


def array_node(values: Any, shape: Sequence[int] | None = None) -> dict[str, Any]:
    shape = list(shape) if shape is not None else shape_of(values)
    return {"t": "array", "class": "double", "shape": shape, "data": reshape(values, shape)}


def cell_node(values: Sequence[dict[str, Any]], row: bool = True) -> dict[str, Any]:
    shape = [1, len(values)] if row else [len(values), 1]
    return {"t": "cell", "shape": shape, "items": list(values)}


def char_node(value: str) -> dict[str, Any]:
    return {"t": "char", "value": value}


def has_opaque(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("t") == "opaque":
        return True
    children = list(node.get("items") or []) + list((node.get("fields") or {}).values())
    return any(has_opaque(c) for c in children)


# ------------------------------------------------------------ the model
@dataclass
class Factor:
    name: str
    size: int
    b: Any  # [n, n, k]
    d: Any | None = None  # [n]
    labels: list[str] | None = None
    action_labels: list[str] | None = None
    label: str | None = None  # the SPM label text, when it differs from the name

    @property
    def n_actions(self) -> int:
        return len(self.b[0][0])


@dataclass
class Modality:
    name: str
    size: int
    a: Any  # [o, *sizes of domain]
    domain: list[int]  # factor indices (0-based)
    c: Any | None = None  # [o]
    labels: list[str] | None = None
    label: str | None = None


@dataclass
class MdpModel:
    factors: list[Factor]
    modalities: list[Modality]
    groups: list[list[int]]  # control groups: factor indices that share one action
    e: Any | None = None  # [P]
    horizon: int | None = None
    dirichlet: dict[tuple[str, int], Any] = field(default_factory=dict)  # (A..E, index) -> counts
    loss: list[LossItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def warn(self, code: str, detail: str, scope: str | None = None, info: bool = False) -> None:
        severity = LossSeverity.INFO if info else LossSeverity.WARN
        self.loss.append(LossItem(code, severity, detail, scope=scope))


# ---------------------------------------------------------- import: read
def select_struct(variables: dict[str, Any], name: str | None, index: int | None) -> Any:
    """The MDP struct among the file's variables (``name``, else ``MDP``, else the only struct)."""
    if name is not None:
        if name not in variables:
            raise MdpError(f"the file has no variable {name!r} (has {sorted(variables)})")
        chosen = variables[name]
    elif "MDP" in variables:
        chosen = variables["MDP"]
    else:
        structs = [
            k for k, v in variables.items() if isinstance(v, dict) and v.get("t") == "struct"
        ]
        if len(structs) != 1:
            raise MdpError(f"no variable MDP and {len(structs)} struct variables: name one")
        chosen = variables[structs[0]]
    if not isinstance(chosen, dict) or chosen.get("t") != "struct":
        raise MdpError("the MDP variable is not a struct")
    if "fields" in chosen:
        return chosen
    elements = chosen.get("items") or []
    if index is None:
        raise MdpError(
            f"the MDP variable is a {chosen.get('shape')} struct array (several models or "
            "epochs): choose one with the option index"
        )
    if not 1 <= index <= len(elements):
        raise MdpError(f"index {index} outside the struct array of {len(elements)}")
    return {
        "t": "struct",
        "shape": [1, 1],
        "fields": elements[index - 1],
        "array": {"shape": chosen.get("shape"), "index": index},
    }


def _pad(values: Any, shape: list[int], ndim: int) -> tuple[list[int], Any]:
    """MATLAB drops trailing singletons: put them back up to ``ndim`` axes."""
    if len(shape) > ndim:
        if any(s != 1 for s in shape[ndim:]):
            raise MdpError(f"shape {shape} has more than {ndim} axes")
        shape = shape[:ndim]
    full = shape + [1] * (ndim - len(shape))
    return full, reshape(values, full) if values != [] else values


def _vector(values: Any, shape: list[int], where: str) -> list[float]:
    flat = flatten(values)
    if len([s for s in shape if s != 1]) > 1:
        raise MdpError(f"{where} must be a vector, got shape {shape}")
    return [float(x) for x in flat]


def read_mdp(struct: dict[str, Any], *, reduce: bool = True, normalize: bool = True) -> MdpModel:
    fields: dict[str, Any] = dict(struct.get("fields") or {})
    loss: list[LossItem] = []
    if "array" in struct:
        loss.append(
            LossItem(
                STRUCT_ARRAY,
                LossSeverity.INFO,
                f"element {struct['array']['index']} of a {struct['array']['shape']} MDP array; "
                "the other elements were not read",
            )
        )
    label = fields.get("label") if isinstance(fields.get("label"), dict) else None
    label_fields = (label or {}).get("fields") or {}
    # ---- factors from B (or b)
    b_source = "B" if "B" in fields else "b" if "b" in fields else None
    if b_source is None:
        raise MdpError("no B or b field: not an MDP structure")
    b_items = items(fields[b_source], b_source)
    factor_labels = texts(label_fields.get("factor"))
    state_labels = (label_fields.get("name") or {}).get("items") or []
    action_labels = (label_fields.get("action") or {}).get("items") or []
    names = owner_names(
        [factor_labels[f] if f < len(factor_labels) else None for f in range(len(b_items))], "s"
    )
    normalized: list[str] = []
    zero_columns: list[str] = []
    factors: list[Factor] = []
    for f, node in enumerate(b_items):
        where = f"{b_source}{{{f + 1}}}"
        shape, values = array(node, where)
        shape, values = _pad(values, shape, 3)
        if shape[0] != shape[1] or shape[0] == 0:
            raise MdpError(f"{where} must be (Ns, Ns, Nu), got {shape}")
        b, changed, zeros = column_normalize(values, shape)
        if changed and normalize:
            normalized.append(where)
        if zeros:
            zero_columns.append(where)
        labels = [t or "" for t in texts(state_labels[f])] if f < len(state_labels) else []
        actions = [t or "" for t in texts(action_labels[f])] if f < len(action_labels) else []
        raw_label = factor_labels[f] if f < len(factor_labels) else None
        factors.append(
            Factor(
                names[f],
                shape[0],
                b if normalize or zeros else values,
                labels=labels if len(labels) == shape[0] else None,
                action_labels=actions if len(actions) == shape[2] else None,
                label=raw_label if raw_label and raw_label != names[f] else None,
            )
        )
    sizes = [f.size for f in factors]
    model = MdpModel(factors, [], [], loss=loss)
    # ---- D (or d, or SPM's default uniform prior)
    d_source = "D" if "D" in fields else "d" if "d" in fields else None
    d_items = items(fields[d_source], d_source) if d_source else []
    if d_source and len(d_items) != len(factors):
        raise MdpError(f"{d_source} has {len(d_items)} entries for {len(factors)} factors")
    for f, factor in enumerate(factors):
        if d_source is None:
            factor.d = [1.0 / factor.size] * factor.size
            continue
        where = f"{d_source}{{{f + 1}}}"
        shape, values = array(d_items[f], where)
        d = _vector(values, shape, where)
        if len(d) != factor.size:
            raise MdpError(f"{where} has {len(d)} entries; B{{{f + 1}}} has {factor.size} states")
        total = sum(d)
        if total <= 0:
            factor.d = [1.0 / factor.size] * factor.size
            zero_columns.append(where)
        elif abs(total - 1.0) > 1e-12:
            factor.d = [x / total for x in d]
            normalized.append(where)
        else:
            factor.d = d
    if d_source is None:
        model.warn(DEFAULT, "no D: SPM's default uniform prior over initial states", "D", True)
    # ---- A (or a), with the domain from id.A when present
    a_source = "A" if "A" in fields else "a" if "a" in fields else None
    domains = _domains(fields.get("id"), len(factors))
    if a_source is not None:
        modality_labels = texts(label_fields.get("modality"))
        outcome_labels = (label_fields.get("outcome") or {}).get("items") or []
        a_items = items(fields[a_source], a_source)
        o_names = owner_names(
            [modality_labels[g] if g < len(modality_labels) else None for g in range(len(a_items))],
            "o",
        )
        for g, node in enumerate(a_items):
            where = f"{a_source}{{{g + 1}}}"
            domain = domains[g] if domains and g < len(domains) else list(range(len(factors)))
            shape, values = array(node, where)
            shape, values = _pad(values, shape, 1 + len(domain))
            expected = [sizes[f] for f in domain]
            if shape[1:] != expected:
                raise MdpError(
                    f"{where} has shape {shape}; the factors it spans have {expected} states"
                )
            a, changed, zeros = column_normalize(values, shape)
            if changed and normalize:
                normalized.append(where)
            if zeros:
                zero_columns.append(where)
            if not (normalize or zeros):
                a = values
            if reduce:
                a, domain = reduce_axes(a, domain)
            labels = [t or "" for t in texts(outcome_labels[g])] if g < len(outcome_labels) else []
            raw_label = modality_labels[g] if g < len(modality_labels) else None
            model.modalities.append(
                Modality(
                    o_names[g],
                    shape[0],
                    a,
                    domain,
                    labels=labels if len(labels) == shape[0] else None,
                    label=raw_label if raw_label and raw_label != o_names[g] else None,
                )
            )
    _read_c(model, fields)
    if normalized:
        model.warn(
            NORMALIZED,
            f"normalized as SPM does (spm_norm): {', '.join(normalized)}",
            ",".join(normalized),
            info=True,
        )
    if zero_columns:
        model.warn(
            NORMALIZED,
            "all-zero columns made uniform as spm_norm does: " + ", ".join(zero_columns),
            ",".join(zero_columns),
        )
    model.groups = _groups(model, fields)
    _read_e(model, fields)
    if "T" in fields:
        horizon = scalar(fields["T"], "T")
        if horizon != int(horizon) or horizon < 1:
            raise MdpError(f"T must be a positive integer, got {horizon}")
        model.horizon = int(horizon)
    _read_dirichlet(model, fields, domains, a_source, b_source, d_source)
    _report_other_fields(model, fields)
    return model


def _domains(node: Any, n_factors: int) -> list[list[int]] | None:
    if not isinstance(node, dict) or node.get("t") != "struct":
        return None
    id_a = (node.get("fields") or {}).get("A")
    if id_a is None:
        return None
    out = []
    for g, item in enumerate(items(id_a, "id.A")):
        _, values = array(item, f"id.A{{{g + 1}}}")
        domain = [int(x) - 1 for x in flatten(values)]
        if any(not 0 <= f < n_factors for f in domain) or len(set(domain)) != len(domain):
            raise MdpError(f"id.A{{{g + 1}}} names factors outside 1..{n_factors}")
        out.append(sorted(domain))
        if domain != sorted(domain):
            raise MdpError(f"id.A{{{g + 1}}} must list its factors in increasing order")
    return out


def reduce_axes(a: Any, domain: list[int]) -> tuple[Any, list[int]]:
    """Drop factor axes along which ``a`` is exactly constant: it does not depend on them."""
    shape = shape_of(a)
    keep = list(range(1, len(shape)))
    for axis in range(1, len(shape)):
        if shape[axis] == 1:
            continue
        others = [range(n) for i, n in enumerate(shape) if i != axis]
        constant = True
        for index in itertools.product(*others):
            first = [*index[:axis], 0, *index[axis:]]
            ref = at(a, first)
            for k in range(1, shape[axis]):
                probe = [*index[:axis], k, *index[axis:]]
                if at(a, probe) != ref:
                    constant = False
                    break
            if not constant:
                break
        if constant:
            keep.remove(axis)
    if len(keep) == len(shape) - 1 or not keep:
        return a, domain
    new_shape = [shape[0]] + [shape[i] for i in keep]
    out = [
        at(a, [o, *_expand(rest, keep, shape)])
        for o in range(shape[0])
        for rest in itertools.product(*(range(shape[i]) for i in keep))
    ]
    return nest(out, new_shape), [domain[i - 1] for i in keep]


def _expand(rest: Sequence[int], keep: list[int], shape: list[int]) -> list[int]:
    index = [0] * (len(shape) - 1)
    for value, axis in zip(rest, keep, strict=True):
        index[axis - 1] = value
    return index


def _read_c(model: MdpModel, fields: dict[str, Any]) -> None:
    if "C" not in fields:
        return
    c_items = items(fields["C"], "C")
    if len(c_items) != len(model.modalities):
        raise MdpError(f"C has {len(c_items)} entries for {len(model.modalities)} modalities")
    for g, (modality, node) in enumerate(zip(model.modalities, c_items, strict=True)):
        where = f"C{{{g + 1}}}"
        shape, values = array(node, where)
        if len(shape) > 2:
            raise MdpError(f"{where} must be (No, T), got {shape}")
        if shape[0] == 1 and len(shape) == 2 and shape[1] == modality.size != 1:
            shape, values = [shape[1], 1], [[x] for x in values[0]]  # a row vector
        if shape[0] != modality.size:
            raise MdpError(f"{where} has {shape[0]} rows; A{{{g + 1}}} has {modality.size}")
        rows = [list(row) if isinstance(row, list) else [row] for row in values]
        first = [row[0] for row in rows]
        if any(any(x != row[0] for x in row) for row in rows):
            model.warn(
                C_TIME,
                f"{where} varies over {len(rows[0])} time steps; GNN's C is one vector: "
                "the first column is kept",
                where,
            )
        modality.c = first


def _read_e(model: MdpModel, fields: dict[str, Any]) -> None:
    node = fields.get("E")
    if node is None:
        return
    if isinstance(node, dict) and node.get("t") == "cell":
        model.warn(
            FIELD,
            "E{f}: per-factor path priors (spm_MDP_VB_XXX) have no GNN counterpart",
            "E",
        )
        return
    shape, values = array(node, "E")
    e = _vector(values, shape, "E")
    total = sum(e)
    if total <= 0 or any(x < 0 for x in e):
        raise MdpError("E must be non-negative with a positive entry")
    model.e = [x / total for x in e] if abs(total - 1.0) > 1e-12 else e
    if model.e is not e:
        model.warn(NORMALIZED, "E normalized as SPM does (spm_norm)", "E", info=True)


def _groups(model: MdpModel, fields: dict[str, Any]) -> list[list[int]]:
    """Control groups from U (or V): controlled factors that always move together."""
    controlled = [f for f, factor in enumerate(model.factors) if factor.n_actions > 1]
    independent = [[f] for f in controlled]
    policies = None
    for key in ("U", "V"):
        if key not in fields:
            continue
        node = fields[key]
        if isinstance(node, dict) and node.get("class") == "logical":
            model.warn(
                FIELD,
                f"{key}: a logical indicator of controllable factors (spm_MDP_VB_XXX); "
                "control is read from the B tensors' action axes",
                key,
            )
            return independent
        shape, values = array(node, key)
        n_factors = len(model.factors)
        shape, values = _pad(values, shape, 3)
        if shape[2] != n_factors and not (n_factors == 1 and shape[2] == 1):
            model.warn(POLICIES, f"{key} {shape} does not match {n_factors} factors", key)
            return independent
        if shape[0] > 1:
            model.warn(
                POLICIES,
                f"{key}: {shape[1]} policies over {shape[0]} moves; GNN declares one-step "
                "actions, the sequences are not kept",
                key,
            )
            return independent
        policies = [
            tuple(int(values[0][p][f]) - 1 for f in range(n_factors)) for p in range(shape[1])
        ]
        break
    if policies is None:
        return independent  # spm_MDP_check: every combination of every factor's controls
    for p in policies:
        for f, u in enumerate(p):
            if not 0 <= u < model.factors[f].n_actions:
                raise MdpError(f"policy {p} uses control {u + 1} of factor {f + 1}")
    groups: list[list[int]] = []
    for f in controlled:
        for group in groups:
            lead = group[0]
            if all(p[f] == p[lead] for p in policies):
                group.append(f)
                break
        else:
            groups.append([f])
    expected = set(itertools.product(*(range(model.factors[g[0]].n_actions) for g in groups)))
    seen = {tuple(p[g[0]] for g in groups) for p in policies}
    uncontrolled_moves = any(
        p[f] != 0 for p in policies for f in range(len(model.factors)) if f not in controlled
    )
    if seen != expected or len(policies) != len(seen) or uncontrolled_moves:
        model.warn(
            POLICIES,
            f"{len(policies)} allowable actions are not every combination of the control "
            "groups; GNN has no restricted action set, all combinations are allowed",
            "U",
        )
    return groups


def _read_dirichlet(
    model: MdpModel,
    fields: dict[str, Any],
    domains: list[list[int]] | None,
    a_source: str | None,
    b_source: str,
    d_source: str | None,
) -> None:
    for key, family in DIRICHLET.items():
        if key not in fields:
            continue
        node = fields[key]
        if family == "E":
            if isinstance(node, dict) and node.get("t") == "cell":
                model.warn(FIELD, "e{f}: per-factor path counts have no GNN counterpart", "e")
                continue
            shape, values = array(node, "e")
            model.dirichlet[("E", 0)] = _vector(values, shape, "e")
            continue
        entries = items(node, key)
        for index, item in enumerate(entries):
            where = f"{key}{{{index + 1}}}"
            shape, values = array(item, where)
            if family == "B":
                if index >= len(model.factors):
                    raise MdpError(f"{where}: more b entries than factors")
                _, values = _pad(values, shape, 3)
            elif family == "D":
                values = _vector(values, shape, where)
            elif family == "A":
                if index >= len(model.modalities):
                    raise MdpError(f"{where}: more a entries than modalities")
                full = domains[index] if domains else list(range(len(model.factors)))
                _, values = _pad(values, shape, 1 + len(full))
                kept = model.modalities[index].domain
                if kept != full:  # A was reduced: reduce the counts along the same axes
                    values, reduced = reduce_axes(values, full)
                    if reduced != kept:
                        model.warn(
                            FIELD,
                            f"{where} varies along factors its A does not depend on; "
                            "the counts are not kept",
                            where,
                        )
                        continue
            elif family == "C":
                _, values = array(item, where)
                values = [row[0] if isinstance(row, list) else row for row in values]
            model.dirichlet[(family, index)] = values
    del a_source, b_source, d_source


def _report_other_fields(model: MdpModel, fields: dict[str, Any]) -> None:
    for name in sorted(fields):
        node = fields[name]
        if name in MODEL_FIELDS:
            if has_opaque(node):
                model.warn(FIELD, f"{name} holds a function handle or object: not evaluated", name)
            continue
        if name in ("MDP", "link", "linkC", "linkE", "demi"):
            model.warn(
                HIERARCHY,
                f"{name}: hierarchical (deep) MDP structure is not imported yet",
                name,
            )
        elif name in OUTPUT_FIELDS:
            model.warn(FIELD, f"{name}: output of a previous SPM run, not the model", name, True)
        elif name in DATA_FIELDS:
            model.warn(FIELD, f"{name}: states, outcomes or actions of a simulation", name, True)
        elif has_opaque(node):
            model.warn(FIELD, f"{name}: function handle or object, not evaluated", name)
        else:
            model.warn(FIELD, f"{name}: SPM setting or data with no GNN counterpart", name)


# ------------------------------------------------------------ import: CIR
def to_cir(model: MdpModel, origin: Origin, *, model_name: str, annotation: str) -> CIRGraph:
    graph = CIRGraph()
    order = [0]

    def add(node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
        graph.add_node(Node(node_id, kind, origin, {**attrs, "order": order[0]}))
        order[0] += 1

    def dist(name: str, family: str, norm: str, values: Any, description: str) -> None:
        shape = shape_of(values)
        attrs: dict[str, Any] = {
            "name": name,
            "family": family,
            "normalization": norm,
            "dtype": "float",
            "dimensions": shape,
            "shape": shape,
            "values": values,
            "description": description,
        }
        if family == "B":
            attrs["orientation"] = ["next_state", "previous_state", "action"]
        add(f"d:{name}", NodeKind.DISTRIBUTION, attrs)

    connection = [0]

    def wire(tail: str, head: str, op: str) -> None:
        graph.add_edge(
            Edge(
                tail,
                head,
                EdgeKind.DEPENDS_ON,
                origin,
                {
                    "gnn_op": op,
                    "directed": op == ">",
                    "connection": connection[0],
                    "group_sources": [graph.nodes[tail].get("name")],
                    "group_targets": [graph.nodes[head].get("name")],
                    "position": 0,
                },
            )
        )
        connection[0] += 1

    group_of: dict[int, str] = {}
    action_names = _unique(
        [
            "u" if len(model.groups) == 1 else tensor_name("u", model.factors[g[0]].name)
            for g in model.groups
        ]
    )
    for group, name in zip(model.groups, action_names, strict=True):
        for f in group:
            group_of[f] = name
    for f, factor in enumerate(model.factors):
        spm = f"B{{{f + 1}}}"
        dist(tensor_name("B", factor.name), "B", "column", factor.b, f"SPM {spm}")
        dist(tensor_name("D", factor.name), "D", "sum", factor.d, f"SPM D{{{f + 1}}}")
    for g, modality in enumerate(model.modalities):
        dist(tensor_name("A", modality.name), "A", "column", modality.a, f"SPM A{{{g + 1}}}")
        if modality.c is not None:
            dist(tensor_name("C", modality.name), "C", "none", modality.c, f"SPM C{{{g + 1}}}")
    if model.e is not None:
        dist("E", "E", "sum", model.e, "SPM E: prior over the allowable policies")
    for (family, index), counts in sorted(model.dirichlet.items()):
        owner = _owner(model, family, index)
        if owner is None:
            continue
        key = family.lower()
        dist(
            f"dirichlet_{owner}",
            "other",
            "none",
            counts,
            f"SPM {key}{{{index + 1}}}: Dirichlet concentration parameters of {owner}",
        )
    for f, factor in enumerate(model.factors):
        domain: dict[str, Any] = {"type": "categorical", "size": factor.size}
        if factor.labels:
            domain["labels"] = list(factor.labels)
        add(
            f"v:{factor.name}",
            NodeKind.VARIABLE,
            {
                "name": factor.name,
                "role": Role.HIDDEN_STATE.value,
                "dtype": "float",
                "dimensions": [factor.size, 1],
                "domain": domain,
                "description": factor.label or f"SPM hidden factor {f + 1}",
            },
        )
    for g, modality in enumerate(model.modalities):
        domain = {"type": "categorical", "size": modality.size}
        if modality.labels:
            domain["labels"] = list(modality.labels)
        add(
            f"v:{modality.name}",
            NodeKind.VARIABLE,
            {
                "name": modality.name,
                "role": Role.OBSERVATION.value,
                "dtype": "integer",
                "dimensions": [modality.size, 1],
                "domain": domain,
                "description": modality.label or f"SPM outcome modality {g + 1}",
            },
        )
    for group, name in zip(model.groups, action_names, strict=True):
        lead = model.factors[group[0]]
        domain = {"type": "categorical", "size": lead.n_actions}
        if lead.action_labels:
            domain["labels"] = list(lead.action_labels)
        add(
            f"v:{name}",
            NodeKind.VARIABLE,
            {
                "name": name,
                "role": Role.ACTION.value,
                "dtype": "integer",
                "dimensions": [1],
                "domain": domain,
                "description": "SPM control states of "
                + ", ".join(model.factors[f].name for f in group),
            },
        )
    for factor in model.factors:
        wire(f"d:{tensor_name('D', factor.name)}", f"v:{factor.name}", ">")
    for modality in model.modalities:
        a_id = f"d:{tensor_name('A', modality.name)}"
        for f in modality.domain:
            wire(f"v:{model.factors[f].name}", a_id, "-")
        wire(a_id, f"v:{modality.name}", "-")
        if modality.c is not None:
            wire(f"d:{tensor_name('C', modality.name)}", f"v:{modality.name}", ">")
    for f, factor in enumerate(model.factors):
        b_id = f"d:{tensor_name('B', factor.name)}"
        wire(f"v:{factor.name}", b_id, "-")
        if f in group_of:
            wire(f"v:{group_of[f]}", b_id, ">")
    if model.e is not None and len(model.groups) == 1:
        wire("d:E", f"v:{action_names[0]}", ">")
    kinds = ["factored"] if len(model.factors) > 1 or len(model.modalities) > 1 else ["flat"]
    if model.dirichlet:
        kinds.append("learning")
    params: dict[str, Any] = {}
    if model.horizon is not None:
        params["num_timesteps"] = model.horizon
    graph.metadata = {
        "model_name": model_name,
        "annotation": annotation,
        "gnn_section": "ActInfPOMDP",
        "model_kind": "discrete",
        "model_kinds": kinds,
        "model_parameters": params,
        "sections": {
            "Time": "Dynamic\nDiscrete\nModelTimeHorizon="
            + (str(model.horizon) if model.horizon is not None else "Unbounded")
        },
    }
    if model.factors and not model.modalities:
        graph.metadata["completion_required"] = ["A: the MDP has no outcome modalities"]
    graph.loss.extend(model.loss)
    return graph


def _owner(model: MdpModel, family: str, index: int) -> str | None:
    if family in ("B", "D"):
        if index < len(model.factors):
            return tensor_name(family, model.factors[index].name)
        return None
    if family in ("A", "C"):
        if index < len(model.modalities):
            return tensor_name(family, model.modalities[index].name)
        return None
    return "E"


# --------------------------------------------------------------- export
def categorical_only(graph: CIRGraph) -> bool:
    return all(
        (n.get("domain") or {}).get("type") != "continuous" for n in graph.variables()
    ) and bool(categorical_factors(graph))


HORIZON = "LOSS-SPM-HORIZON"
DIRICHLET_LOSS = "LOSS-SPM-DIRICHLET"
AUXILIARY = "LOSS-SPM-AUXILIARY"
METADATA = "LOSS-SPM-METADATA"
DISTRIBUTION = "LOSS-SPM-DISTRIBUTION"
PARTIAL = "LOSS-SPM-PARTIAL"
_TIME_HORIZON = re.compile(r"ModelTimeHorizon\s*=\s*(\d+)")


def horizon_of(graph: CIRGraph) -> int | None:
    """``num_timesteps`` from ModelParameters, else an integer ``ModelTimeHorizon``."""
    value = (graph.metadata.get("model_parameters") or {}).get("num_timesteps")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    time = str((graph.metadata.get("sections") or {}).get("Time") or "")
    match = _TIME_HORIZON.search(time)
    return int(match.group(1)) if match else None


def broadcast(a: Any, depends: Sequence[int], sizes: Sequence[int]) -> Any:
    """``A[o, deps...]`` -> ``A[o, s_1, ..., s_F]`` (constant along the other factors)."""
    shape = shape_of(a)
    out = [
        at(a, [o, *(index[f] for f in depends)])
        for o in range(shape[0])
        for index in itertools.product(*(range(n) for n in sizes))
    ]
    return nest(out, [shape[0], *sizes])


def dirichlet_owners(graph: CIRGraph) -> dict[str, str]:
    """``dirichlet_<tensor>`` distribution name -> owner tensor name."""
    names = {str(n.get("name")) for n in graph.distributions()}
    return {
        name: name[len("dirichlet_") :]
        for name in names
        if name.startswith("dirichlet_") and name[len("dirichlet_") :] in names
    }


@dataclass
class Exported:
    struct: dict[str, Any]
    loss: list[LossItem]
    data: dict[str, Any]


def from_cir(graph: CIRGraph, *, layout: str = "full", horizon: int | None = None) -> Exported:
    """The ``MDP`` struct (value tree) for ``graph``. Raises ``FactorError`` when not discrete."""
    from gnn_connector.cir.factor import factored_model

    model = factored_model(graph)
    loss: list[LossItem] = []

    def lose(code: str, severity: LossSeverity, detail: str, scope: str | None = None) -> None:
        loss.append(LossItem(code, severity, detail, scope=scope))

    factors = list(model.factors)
    sizes = [f.size for f in factors]
    index_of = {f.name: i for i, f in enumerate(factors)}
    fields: dict[str, Any] = {}
    fields["B"] = cell_node(
        [array_node(f.b, matlab_shape([f.size, f.size, f.n_actions])) for f in factors]
    )
    with_d = [f for f in factors if f.d is not None]
    if with_d:
        if len(with_d) < len(factors):
            lose(
                DEFAULT,
                LossSeverity.INFO,
                "factors without D get SPM's default uniform prior",
                ",".join(f.name for f in factors if f.d is None),
            )
        fields["D"] = cell_node(
            [
                array_node(f.d if f.d is not None else [1.0 / f.size] * f.size, [f.size, 1])
                for f in factors
            ]
        )
    elif factors:
        lose(DEFAULT, LossSeverity.INFO, "no D: SPM uses a uniform prior over initial states")
    modalities = list(model.modalities)
    domains = [[index_of[name] for name in m.depends_on] for m in modalities]
    if modalities:
        a_items = []
        for m, domain in zip(modalities, domains, strict=True):
            if layout == "domain":
                a_items.append(array_node(m.a, matlab_shape([m.size, *(sizes[f] for f in domain)])))
            else:
                full = broadcast(m.a, domain, sizes) if domain != list(range(len(sizes))) else m.a
                a_items.append(array_node(full, matlab_shape([m.size, *sizes])))
        fields["A"] = cell_node(a_items)
        if layout == "domain":
            fields["id"] = {
                "t": "struct",
                "shape": [1, 1],
                "fields": {
                    "A": cell_node(
                        [array_node([float(f + 1) for f in d], [1, len(d)]) for d in domains]
                    )
                },
            }
        if any(m.c is not None for m in modalities):
            missing = [m.name for m in modalities if m.c is None]
            if missing:
                lose(
                    DEFAULT,
                    LossSeverity.INFO,
                    "modalities without C get SPM's default (no preferences: zeros)",
                    ",".join(missing),
                )
            fields["C"] = cell_node(
                [
                    array_node(
                        [float(x) for x in (m.c if m.c is not None else [0.0] * m.size)],
                        [m.size, 1],
                    )
                    for m in modalities
                ]
            )
    # ---- allowable one-step actions: every combination of the control groups
    groups = list(model.controls)
    group_index = {g.name: i for i, g in enumerate(groups)}
    joint = list(itertools.product(*(range(g.size) for g in groups))) or [()]
    policies = [
        [float(p[group_index[f.control]] + 1) if f.control is not None else 1.0 for f in factors]
        for p in joint
    ]
    u_values = [[[policies[p][f] for f in range(len(factors))] for p in range(len(joint))]]
    fields["U"] = array_node(u_values, matlab_shape([1, len(joint), len(factors)]))
    used = {f.b_name for f in factors} | {f.d_name for f in factors if f.d_name}
    used |= {m.a_name for m in modalities} | {m.c_name for m in modalities if m.c_name}
    e_nodes = [n for n in graph.distributions() if n.get("family") == "E"]
    for e_node in e_nodes:
        values = e_node.get("values")
        flat_e = flatten(values) if isinstance(values, list) else []
        if len(e_nodes) == 1 and len(flat_e) == len(joint) and len(groups) <= 1:
            fields["E"] = array_node([float(x) for x in flat_e], [len(flat_e), 1])
            used.add(str(e_node.get("name")))
        else:
            lose(
                POLICIES,
                LossSeverity.WARN,
                f"{e_node.get('name')} has {len(flat_e)} entries; SPM's E is over the "
                f"{len(joint)} allowable actions of a single control group",
                str(e_node.get("name")),
            )
    # ---- Dirichlet concentration parameters
    owners = dirichlet_owners(graph)
    counts = {owner: graph.nodes[f"d:{name}"].get("values") for name, owner in owners.items()}
    for key, family_of_key, owners_in_order in (
        ("b", "B", [f.b_name for f in factors]),
        ("d", "D", [f.d_name for f in factors]),
        ("a", "A", [m.a_name for m in modalities]),
        ("c", "C", [m.c_name for m in modalities]),
    ):
        present = [o for o in owners_in_order if o in counts]
        if not present:
            continue
        if len(present) < len(owners_in_order):
            lose(
                DIRICHLET_LOSS,
                LossSeverity.WARN,
                f"SPM reads {key}{{i}} for every {family_of_key} tensor; only "
                f"{', '.join(present)} have counts, so {key} is not written",
                key,
            )
            continue
        entries = []
        for i, owner in enumerate(owners_in_order):
            values = counts[str(owner)]
            if family_of_key == "B":
                n = sizes[i]
                entries.append(array_node(values, matlab_shape([n, n, factors[i].n_actions])))
            elif family_of_key == "A":
                m, domain = modalities[i], domains[i]
                if layout == "domain":
                    shape = matlab_shape([m.size, *(sizes[f] for f in domain)])
                    entries.append(array_node(values, shape))
                else:
                    full = (
                        broadcast(values, domain, sizes)
                        if domain != list(range(len(sizes)))
                        else values
                    )
                    entries.append(array_node(full, matlab_shape([m.size, *sizes])))
            else:
                flat_counts = [float(x) for x in flatten(values)]
                entries.append(array_node(flat_counts, [len(flat_counts), 1]))
        fields[key] = cell_node(entries)
        used |= {f"dirichlet_{o}" for o in present}
    if "E" in counts and "E" in fields:
        flat_counts = [float(x) for x in flatten(counts["E"])]
        fields["e"] = array_node(flat_counts, [len(flat_counts), 1])
        used.add("dirichlet_E")
    # ---- horizon and labels
    steps = horizon if horizon is not None else horizon_of(graph)
    if steps is not None:
        fields["T"] = array_node([float(steps)], [1, 1])
    else:
        lose(
            HORIZON,
            LossSeverity.WARN,
            "the model declares no integer time horizon; SPM needs MDP.T (option horizon)",
        )
    label: dict[str, Any] = {
        "factor": cell_node([char_node(f.name) for f in factors]),
    }
    if any(f.labels for f in factors):
        label["name"] = cell_node(
            [cell_node([char_node(x) for x in (f.labels or [])]) for f in factors]
        )
    group_labels = {g.name: g.labels for g in groups}
    if any(group_labels.get(f.control or "") for f in factors):
        label["action"] = cell_node(
            [
                cell_node([char_node(x) for x in (group_labels.get(f.control or "") or [])])
                for f in factors
            ]
        )
    if modalities:
        label["modality"] = cell_node([char_node(m.name) for m in modalities])
        if any(m.labels for m in modalities):
            label["outcome"] = cell_node(
                [cell_node([char_node(x) for x in (m.labels or [])]) for m in modalities]
            )
    fields["label"] = {"t": "struct", "shape": [1, 1], "fields": label}
    # ---- what has no SPM field
    for note in model.notes:
        lose(PARTIAL, LossSeverity.WARN, note)
    unused = sorted(
        str(n.get("name")) for n in graph.distributions() if str(n.get("name")) not in used
    )
    if unused:
        lose(
            DISTRIBUTION,
            LossSeverity.WARN,
            "distributions with no MDP field: " + ", ".join(unused),
            ",".join(unused),
        )
    auxiliary = sorted(str(v.get("name")) for v in graph.variables(Role.AUXILIARY))
    if auxiliary:
        lose(
            AUXILIARY,
            LossSeverity.INFO,
            "auxiliary variables (policies, expected free energy, time) are computed by SPM, "
            "not declared: " + ", ".join(auxiliary),
            ",".join(auxiliary),
        )
    actions = sorted(str(v.get("name")) for v in graph.variables(Role.ACTION))
    kept_meta = {"Time"}
    dropped = [key for key in ("model_name", "annotation") if graph.metadata.get(key)] + sorted(
        k for k in (graph.metadata.get("sections") or {}) if k not in kept_meta
    )
    described = [n for n in graph.nodes.values() if n.get("description") or n.get("ontology")]
    if dropped or described or actions:
        detail = []
        if dropped:
            detail.append("model metadata and sections: " + ", ".join(dropped))
        if described:
            detail.append(f"{len(described)} descriptions or ontology annotations")
        if actions:
            detail.append("action variable names: " + ", ".join(actions))
        lose(METADATA, LossSeverity.INFO, "; ".join(detail))
    others = sorted(
        n.id
        for n in graph.nodes.values()
        if n.kind not in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION)
    )
    if others:
        lose(
            METADATA,
            LossSeverity.INFO,
            f"{len(others)} non-model nodes (process, event, agent, annotation)",
            ",".join(others),
        )
    struct = {"t": "struct", "shape": [1, 1], "fields": fields}
    data = {
        "factors": [f.name for f in factors],
        "modalities": [m.name for m in modalities],
        "control_groups": [[g.name, g.size] for g in groups],
        "allowable_actions": len(joint),
        "layout": layout,
        "horizon": steps,
    }
    return Exported(struct, loss, data)


def projection(graph: CIRGraph, level_rank: int) -> dict[str, Any]:
    """What ``spm.mdp`` preserves: factors, modalities, control structure, horizon (L1);
    plus every MDP tensor by its role (L2)."""
    from gnn_connector.cir.factor import FactorError, factored_model

    try:
        model = factored_model(graph)
    except FactorError as exc:
        return {"error": str(exc)}
    out: dict[str, Any] = {
        "factors": [[f.name, f.size, list(f.labels or [])] for f in model.factors],
        "modalities": [
            [m.name, m.size, list(m.depends_on), list(m.labels or [])] for m in model.modalities
        ],
        "controls": sorted(
            [
                sorted(f.name for f in model.factors if f.control == g.name),
                g.size,
                list(g.labels or []),
            ]
            for g in model.controls
        ),
        "horizon": horizon_of(graph),
    }
    if level_rank < 2:
        return out
    tensors: dict[str, Any] = {}

    def put(key: str, values: Any) -> None:
        tensors[key] = {"shape": shape_of(values), "values": values}

    role: dict[str, str] = {}
    for f in model.factors:
        put(f"B({f.name})", f.b)
        role[f.b_name] = f"B({f.name})"
        if f.d is not None and f.d_name:
            put(f"D({f.name})", f.d)
            role[f.d_name] = f"D({f.name})"
    for m in model.modalities:
        put(f"A({m.name})", m.a)
        role[m.a_name] = f"A({m.name})"
        if m.c is not None and m.c_name:
            put(f"C({m.name})", m.c)
            role[m.c_name] = f"C({m.name})"
    for node in graph.distributions():
        if node.get("family") == "E" and isinstance(node.get("values"), list):
            put("E", flatten(node.get("values")))
            role[str(node.get("name"))] = "E"
    for name, owner in dirichlet_owners(graph).items():
        if owner in role:
            put(f"dirichlet({role[owner]})", graph.nodes[f"d:{name}"].get("values"))
    out["distributions"] = tensors
    return out
