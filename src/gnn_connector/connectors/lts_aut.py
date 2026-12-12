"""``lts.aut``: labeled transition systems in the Aldebaran (``.aut``) format.

The cheapest bridge to the LTS ecosystem (CADP, mCRL2, LTSmin)::

    des (0, 11, 3)
    (0, "0", 0)
    (0, "1", 1)
    ...

* Export: the support LTS of a GNN model (:mod:`gnn_connector.cir.lts`),
  states in canonical joint order (every state, or ``reachable_only``), one
  line per transition labelled by its joint action. ``labels`` chooses the
  label text: ``actions`` (the model's action labels, default) or ``mcrl2``
  (``u(1)``, ``u_a(0)|u_b(1)``, ``noop``: the multi-actions ``mcrl2.spec``
  generates, so ``ltscompare`` can compare the two). ``probabilities`` appends
  ``[p=...]`` with the joint ``B`` entry. The format has one initial state:
  several initial states get a fresh initial state whose ``initial_label``
  transitions (default ``gnn_init``) lead to each of them.
* Import: one hidden-state factor (one value per state), one action value per
  distinct label (in order of first appearance), ``B`` uniform over each
  (state, label)'s targets or from ``[p=...]``, ``D`` uniform over the initial
  states (the targets of a fresh ``initial_label`` state). A label not enabled
  in a state keeps the state (``LOSS-AUT-DISABLED-STAY``: ``B`` needs a
  distribution for every action).

Round-trip view (L1): the support graph (state count, initial states,
transitions with their label text).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.factor import joint, unravel
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.lts import LTS, LTSError, build_lts
from gnn_connector.cir.projections import generic_projection
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.checkers import Mangler, Prepared, ascii_identifier, prepare
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.sources import InputError

MEDIA_TYPE = "text/x-aldebaran"
DEFAULT_INITIAL_LABEL = "gnn_init"
DEFAULT_MAX_IMPORT_STATES = 512
MAX_LABELS = 1024
MAX_CELLS = 4_000_000  # B entries (states x states x labels) an import may allocate
_HEADER = re.compile(r"^\s*des\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$")
_PROBABILITY = re.compile(r"^(?P<label>.*?)\s*\[p=(?P<p>[0-9.eE+-]+(?:/[0-9]+)?)\]$")


class AutError(ValueError):
    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.line = line


class AutTooLarge(AutError):
    """Well-formed, but more states than the import handles."""


# ------------------------------------------------------------------ parsing
def parse_aut(
    text: str, *, max_states: int = DEFAULT_MAX_IMPORT_STATES
) -> tuple[int, int, list[tuple[int, str, int]]]:
    """``(initial, number of states, transitions)``; AutError on anything malformed."""
    lines = [(i, ln) for i, ln in enumerate(text.splitlines(), start=1) if ln.strip()]
    if not lines:
        raise AutError("empty file: no 'des (initial, transitions, states)' header")
    number, first = lines[0]
    match = _HEADER.match(first)
    if match is None:
        raise AutError("expected 'des (initial, transitions, states)'", number)
    initial, count, states = (int(g) for g in match.groups())
    if states < 1:
        raise AutError("an LTS has at least one state", number)
    if states > max_states:
        raise AutTooLarge(f"{states} states: the import handles up to {max_states}", number)
    if initial >= states:
        raise AutError(f"initial state {initial} is not below the {states} states", number)
    if len(lines) - 1 != count:
        raise AutError(f"the header declares {count} transitions, the file has {len(lines) - 1}")
    transitions = []
    for number, line in lines[1:]:
        transitions.append(_transition(line.strip(), number, states))
    return initial, states, transitions


def _transition(line: str, number: int, states: int) -> tuple[int, str, int]:
    if not (line.startswith("(") and line.endswith(")")):
        raise AutError("expected '(from, label, to)'", number)
    inner = line[1:-1]
    head, sep, rest = inner.partition(",")
    label, sep2, tail = rest.rpartition(",")
    if not sep or not sep2:
        raise AutError("expected '(from, label, to)'", number)
    try:
        source, target = int(head.strip()), int(tail.strip())
    except ValueError:
        raise AutError("state numbers must be non-negative integers", number) from None
    if not (0 <= source < states and 0 <= target < states):
        raise AutError(f"state out of range 0..{states - 1}", number)
    label = label.strip()
    if len(label) >= 2 and label[0] == label[-1] == '"':
        label = label[1:-1]
    elif '"' in label or not label:
        raise AutError("a label is a quoted string or a token without quotes", number)
    return source, label, target


def _probability(text: str) -> float | Fraction:
    return Fraction(text) if "/" in text else float(text)


# ---------------------------------------------------------------- connector
class LtsAutConnector(Connector):
    """Aldebaran LTS export (support of a GNN model) and import (one factor, one action)."""

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        """The support graph: state count, initial states, labelled transitions."""
        try:
            lts = build_lts(graph)
        except LTSError:
            return generic_projection(graph, level)
        return {
            "states": lts.n_states,
            "initial": list(lts.initial),
            "transitions": sorted([s, lts.action_labels[a], t] for s, a, t in lts.transitions),
        }

    # ----------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        prepared = prepare(self.id, cir, params, Mangler())
        if isinstance(prepared, OperationResult):
            return prepared
        lts = prepared.lts
        if params.get("reachable_only"):
            lts = build_lts(cir, reachable_only=True, max_states=prepared.lts.n_states)
        mode = str(params.get("labels") or "actions")
        initial_label = str(params.get("initial_label") or DEFAULT_INITIAL_LABEL)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        texts = [label_text(prepared, lts, a, mode) for a in range(len(lts.action_labels))]
        cleaned = [_clean(t) for t in texts]
        if cleaned != texts:
            loss.add(
                LossItem(
                    "LOSS-AUT-LABEL-TEXT",
                    LossSeverity.INFO,
                    "double quotes and line breaks in action labels are replaced (\" -> ')",
                )
            )
        lines = []
        for s, a, t in lts.transitions:
            label = cleaned[a]
            if params.get("probabilities"):
                label += f" [p={_format(joint_probability(prepared, lts, s, a, t))}]"
            lines.append(f'({s}, "{label}", {t})')
        n, initial = lts.n_states, lts.initial[0] if len(lts.initial) == 1 else None
        if initial is None:
            initial = n
            lines += [f'({initial}, "{_clean(initial_label)}", {s})' for s in lts.initial]
            n += 1
            loss.add(
                LossItem(
                    "LOSS-AUT-INITIAL",
                    LossSeverity.INFO,
                    f"{len(lts.initial)} initial states: state {initial} is a fresh initial "
                    f"state with {initial_label!r} transitions to each (the format has one)",
                    recoverable_via="lts.aut import with the same initial_label",
                )
            )
        loss.extend(_export_loss(prepared, lts, bool(params.get("probabilities"))))
        text = f"des ({initial}, {len(lines)}, {n})\n" + "".join(f"{ln}\n" for ln in lines)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.aut", MEDIA_TYPE, text)],
            data={
                "states": lts.n_states,
                "initial": list(lts.initial),
                "labels": cleaned,
                "state_values": [list(s) for s in lts.states],
                "factors": list(lts.factors),
            },
        ).settle()

    # ----------------------------------------------------------- import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        cap = int(params.get("max_states") or DEFAULT_MAX_IMPORT_STATES)
        try:
            initial, n, transitions = parse_aut(src.text(), max_states=cap + 1)
        except AutTooLarge as exc:
            return OperationResult.unsupported("import", self.id, f"{exc} (max_states={cap})")
        except (AutError, InputError) as exc:
            line = getattr(exc, "line", None)
            span = Span(src.name, line=line) if line else Span(src.name)
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-AUT-001", str(exc), span=span)]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        initial_label = str(params.get("initial_label") or DEFAULT_INITIAL_LABEL)
        initials, n, transitions = _initial_states(initial, n, transitions, initial_label)
        if n > cap:
            return OperationResult.unsupported(
                "import", self.id, f"{n} states, above max_states={cap}"
            )
        labels, probabilities = _labels(transitions)
        if len(labels) > MAX_LABELS or n * n * max(1, len(labels)) > MAX_CELLS:
            return OperationResult.unsupported(
                "import",
                self.id,
                f"{n} states x {len(labels)} labels needs a B tensor above {MAX_CELLS} entries",
            )
        b, stays = _b_tensor(n, labels, transitions, probabilities)
        if stays:
            loss.add(
                LossItem(
                    "LOSS-AUT-DISABLED-STAY",
                    LossSeverity.WARN,
                    f"{stays} (state, label) pairs have no transition; B needs a distribution "
                    "for every action, so the state stays (a self-loop the LTS did not have)",
                )
            )
        if not probabilities:
            loss.add(
                LossItem(
                    "LOSS-AUT-UNIFORM",
                    LossSeverity.INFO,
                    "no [p=...] labels: B is uniform over each (state, label)'s targets",
                )
            )
        factor = ascii_identifier(str(params.get("factor") or "s"))
        action = ascii_identifier(str(params.get("action") or "u"))
        spec = DiscreteModelSpec(
            states=[str(i) for i in range(n)],
            b=b,
            actions=labels or ["noop"],
            d=[1.0 / len(initials) if i in initials else 0.0 for i in range(n)],
            factor=factor,
            action=action,
            controllable=len(labels) > 1,
        )
        graph = build_discrete_model(
            spec,
            Origin(self.id, src.hash),
            metadata={"model_name": f"{src.name} (Aldebaran LTS)", "model_kinds": ["flat"]},
        )
        loss.add(
            LossItem(
                "LOSS-AUT-NO-OBSERVATIONS",
                LossSeverity.INFO,
                "the format has no observations or preferences: A and C need completion",
            )
        )
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={"states": n, "initial": sorted(initials), "labels": labels},
        ).settle()


# ------------------------------------------------------------------ helpers
def label_text(prepared: Prepared, lts: LTS, action: int, mode: str) -> str:
    """The label of joint action ``action``: the model's, or mCRL2's multi-action."""
    if mode != "mcrl2":
        return lts.action_labels[action]
    if not lts.controls:
        return "noop"
    digits = unravel(action, lts.action_radices)
    parts = sorted(
        f"{ident}({value})" for ident, value in zip(prepared.control_ids, digits, strict=True)
    )
    return "|".join(parts)


def joint_probability(prepared: Prepared, lts: LTS, s: int, a: int, t: int) -> float | Fraction:
    """``prod_f B_f[t_f, s_f, a_g(f)]`` for one LTS transition."""
    digits = unravel(a, lts.action_radices) if lts.action_radices else ()
    value: Any = 1
    for position, factor in enumerate(prepared.model.factors):
        group = prepared.control_of(position)
        own = digits[group] if group is not None else 0
        value = value * factor.b[lts.states[t][position]][lts.states[s][position]][own]
    return value  # type: ignore[no-any-return]


def _format(value: float | Fraction) -> str:
    return str(value) if isinstance(value, Fraction) else format(float(value), ".12g")


def _clean(label: str) -> str:
    return " ".join(label.replace('"', "'").splitlines())


def _export_loss(prepared: Prepared, lts: LTS, probabilities: bool) -> list[LossItem]:
    out = [
        LossItem(
            "LOSS-AUT-NO-OBSERVATIONS",
            LossSeverity.WARN,
            "A and C are dropped: the format has only transition labels",
        )
    ]
    if probabilities:
        out.append(
            LossItem(
                "LOSS-AUT-PROBABILITY-LABELS",
                LossSeverity.INFO,
                "B entries are in the labels ([p=...]), not a probabilistic LTS semantics",
            )
        )
    if len(prepared.model.factors) > 1:
        out.append(
            LossItem(
                "LOSS-AUT-FACTORS",
                LossSeverity.INFO,
                f"{len(prepared.model.factors)} factors flattened to one state number "
                "(joint index, first factor most significant); data['state_values'] maps back",
            )
        )
    if any(f.labels for f in prepared.model.factors):
        out.append(LossItem("LOSS-AUT-STATE-LABELS", LossSeverity.INFO, "states are numbers"))
    if lts.reachable_only and lts.n_states < prepared.lts.n_states:
        out.append(
            LossItem(
                "LOSS-AUT-UNREACHABLE",
                LossSeverity.INFO,
                f"{prepared.lts.n_states - lts.n_states} unreachable states left out",
            )
        )
    return out


def _initial_states(
    initial: int, n: int, transitions: Sequence[tuple[int, str, int]], label: str
) -> tuple[set[int], int, list[tuple[int, str, int]]]:
    """A fresh initial state (only ``label`` steps out, nothing in) stands for several."""
    out = [t for t in transitions if t[0] == initial]
    fresh = (
        out
        and all(lab == label for _, lab, _ in out)
        and not any(t[2] == initial for t in transitions)
    )
    if not fresh:
        return {initial}, n, list(transitions)

    def renumber(state: int) -> int:
        return state - 1 if state > initial else state

    kept = [(renumber(s), lab, renumber(t)) for s, lab, t in transitions if s != initial]
    return {renumber(t) for _, _, t in out}, n - 1, kept


def _labels(
    transitions: Sequence[tuple[int, str, int]],
) -> tuple[list[str], bool]:
    labels: list[str] = []
    probabilistic = False
    for _, label, _ in transitions:
        match = _PROBABILITY.match(label)
        probabilistic = probabilistic or match is not None
        base = match.group("label") if match else label
        if base not in labels:
            labels.append(base)
    return labels, probabilistic


def _b_tensor(
    n: int,
    labels: Sequence[str],
    transitions: Sequence[tuple[int, str, int]],
    probabilistic: bool,
) -> tuple[list[list[list[float]]], int]:
    k = max(1, len(labels))
    index = {label: i for i, label in enumerate(labels)}
    weights: dict[tuple[int, int], dict[int, float]] = {}
    for s, label, t in transitions:
        match = _PROBABILITY.match(label) if probabilistic else None
        base = match.group("label") if match else label
        weight = float(_probability(match.group("p"))) if match else 1.0
        cell = weights.setdefault((s, index[base]), {})
        cell[t] = cell.get(t, 0.0) + weight
    b = [[[0.0] * k for _ in range(n)] for _ in range(n)]
    stays = 0
    for s, a in joint((n, k)):
        cell = weights.get((s, a), {})
        if not cell:
            b[s][s][a] = 1.0
            stays += 1
            continue
        total = sum(cell.values())
        for t, w in cell.items():
            b[t][s][a] = w / total if total > 0 else 1.0 / len(cell)
    return b, stays
