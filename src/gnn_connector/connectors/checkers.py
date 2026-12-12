"""Shared plumbing for exporters to model checkers built on the support LTS.

TLA+, SMV, Promela, Alloy, mCRL2 and UPPAAL exporters all print the same
object, the qualitative support of a GNN model (:mod:`gnn_connector.cir.lts`),
in different syntax. This module owns what they share, so no exporter
re-implements it differently:

* :func:`prepare`: the factored support model (per-factor successor sets from
  the support of ``B``, initial values from the support of ``D``), the full
  LTS (every joint state, canonical numbering) and its loss
  (``LOSS-LTS-PROBABILITIES`` always, ``LOSS-LTS-PARTIAL`` when part of the
  model could not be represented); ``unsupported`` without categorical factors
  (continuous models), ``refused`` above the state cap.
* :class:`Mangler`: target identifiers for CIR names. Non-ASCII characters
  (GNN writes ``π``) become ``u<hex>``, other characters ``_``; identifiers
  start with a letter, avoid the target's reserved words and the generator's
  own names, and are unique. The map is reversible: it is written into the
  artifact's header (:func:`header_line`) and returned in ``data``.
* :class:`Predicate`: declared state properties (``forbid`` for safety,
  ``goal`` for reachability) over factor values (index or state label) and
  LTS propositions (``obs_o_2``, ``avoid_o``, ``terminal``).
* :func:`read_header` and :func:`annotate`: a tool's counterexample or witness,
  as joint states and actions, back to a CIR ``trace`` annotation through
  :func:`cir.annotations.trace_from_lts`, validated before it is returned.

Probabilities are dropped by design (the LTS keeps their support); every
exporter reports :func:`cir.lts.probabilities_loss`.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.annotations import (
    AnnotationSet,
    References,
    attach,
    trace_from_lts,
    validate_annotations,
)
from gnn_connector.cir.factor import FactoredModel, ravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import DEFAULT_MAX_STATES, LTS, LTSError, build_lts, support_model
from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.loss import LossItem
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

HEADER_TAG = "gnn-connector"
HEADER_VERSION = "1"
MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
_KEEP = re.compile(r"[A-Za-z0-9_]")

State = tuple[int, ...]
Step = tuple[State, tuple[int, ...] | None]  # joint state, joint action taken from it


class PredicateError(ValueError):
    """A declared property names an unknown factor, value or proposition."""


# ---------------------------------------------------------------- identifiers
def comment_safe(text: str, limit: int = 120) -> str:
    """Text for a one-line comment: no line breaks, control characters or comment closers."""
    flat = "".join(ch if ch.isprintable() else " " for ch in str(text))
    for closer in ("*/", "*)", "-->", "\\*"):
        flat = flat.replace(closer, " ")
    return flat[:limit]


def ascii_identifier(text: str) -> str:
    """``text`` as ``[A-Za-z][A-Za-z0-9_]*`` (non-ASCII as ``u<hex>``; lossy, see Mangler)."""
    out: list[str] = []
    for char in unicodedata.normalize("NFC", text):
        if _KEEP.match(char):
            out.append(char)
        elif ord(char) > 127:
            out.append(f"u{ord(char):04X}")
        else:
            out.append("_")
    ident = re.sub(r"_+", "_", "".join(out)).strip("_")
    return ident if ident and ident[0].isalpha() else "v" + (ident or "")


class Mangler:
    """Unique, valid target identifiers for CIR names, with the reverse map."""

    def __init__(
        self,
        reserved: Iterable[str] = (),
        *,
        case_insensitive: bool = False,
        forbidden_prefixes: Sequence[str] = (),
    ) -> None:
        self.case_insensitive = case_insensitive
        self.forbidden_prefixes = tuple(forbidden_prefixes)
        self.taken = {self._key(word) for word in reserved}
        self.entries: dict[str, dict[str, Any]] = {}
        self.by_name: dict[tuple[str, str], str] = {}

    def _key(self, ident: str) -> str:
        return ident.lower() if self.case_insensitive else ident

    def reserve(self, *words: str) -> None:
        self.taken.update(self._key(word) for word in words)

    def name(self, kind: str, original: str, *, prefix: str = "", **extra: Any) -> str:
        """The identifier of ``original`` (stable per ``(kind, original)``)."""
        if (kind, original) in self.by_name:
            return self.by_name[(kind, original)]
        base = ascii_identifier(prefix + original)
        if base.startswith(self.forbidden_prefixes):
            base = "v_" + base
        ident, n = base, 1
        while self._key(ident) in self.taken:
            n += 1
            ident = f"{base}_{n}"
        self.taken.add(self._key(ident))
        self.by_name[(kind, original)] = ident
        self.entries[ident] = {"kind": kind, "name": original, **extra}
        return ident

    def original(self, ident: str) -> str | None:
        entry = self.entries.get(ident)
        return None if entry is None else str(entry["name"])

    def table(self) -> dict[str, dict[str, Any]]:
        """``identifier -> {kind, name, ...}`` (the reversible map)."""
        return {k: dict(v) for k, v in sorted(self.entries.items())}


# ----------------------------------------------------------------- predicates
@dataclass(frozen=True)
class Predicate:
    """A conjunction of factor values and propositions; ``kind`` is forbid or goal."""

    ident: str
    kind: str
    terms: tuple[tuple[int, int], ...]  # (factor position, value index)
    props: tuple[str, ...]  # LTS proposition names
    text: str  # human-readable form

    def holds(self, lts: LTS, state: int) -> bool:
        values = lts.states[state]
        held = set(lts.holds(state))
        return all(values[f] == v for f, v in self.terms) and all(p in held for p in self.props)

    def states(self, lts: LTS) -> list[int]:
        return [i for i in range(lts.n_states) if self.holds(lts, i)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.ident,
            "kind": self.kind,
            "terms": [list(t) for t in self.terms],
            "props": list(self.props),
            "text": self.text,
        }


def parse_predicate(
    raw: Any, model: FactoredModel, lts: LTS, *, ident: str, kind: str
) -> Predicate:
    """``{"<factor>": <index or label>, "holds": <proposition or list>}`` as a Predicate."""
    if not isinstance(raw, Mapping) or not raw:
        raise PredicateError(f"{kind} {ident}: expected a non-empty object of factor values")
    positions = {f.name: i for i, f in enumerate(model.factors)}
    vocabulary = {p.name for p in lts.propositions}
    terms: list[tuple[int, int]] = []
    props: list[str] = []
    parts: list[str] = []
    for key, value in raw.items():
        if key == "holds":
            names = [value] if isinstance(value, str) else list(value or [])
            unknown = [str(n) for n in names if n not in vocabulary]
            if unknown or not names:
                raise PredicateError(
                    f"{kind} {ident}: unknown proposition(s) {', '.join(unknown) or '(none)'}; "
                    f"known: {', '.join(sorted(vocabulary)) or 'none'}"
                )
            props.extend(str(n) for n in names)
            parts.extend(str(n) for n in names)
            continue
        if key not in positions:
            raise PredicateError(
                f"{kind} {ident}: {key!r} is not a hidden-state factor "
                f"(factors: {', '.join(positions)})"
            )
        factor = model.factors[positions[key]]
        index = _value_index(factor.labels, factor.size, value)
        if index is None:
            raise PredicateError(f"{kind} {ident}: {key} has no value {value!r}")
        terms.append((positions[key], index))
        parts.append(f"{key}={index}")
    return Predicate(ident, kind, tuple(sorted(terms)), tuple(props), " & ".join(parts))


def _value_index(labels: Sequence[str] | None, size: int, value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value < size else None
    if isinstance(value, str) and labels and value in labels:
        return list(labels).index(value)
    return None


# ------------------------------------------------------------------- prepare
@dataclass
class Prepared:
    """What every support exporter prints: the factored support and its LTS."""

    graph: CIRGraph
    model: FactoredModel
    lts: LTS
    loss: list[LossItem]
    names: Mangler
    factor_ids: list[str] = field(default_factory=list)
    control_ids: list[str] = field(default_factory=list)
    prop_ids: dict[str, str] = field(default_factory=dict)
    forbid: list[Predicate] = field(default_factory=list)
    goal: list[Predicate] = field(default_factory=list)

    @property
    def model_name(self) -> str:
        return comment_safe(str(self.graph.metadata.get("model_name") or "GNN model"))

    def successors(self, position: int) -> dict[tuple[int, int], tuple[int, ...]]:
        """``(previous value, own action) -> next values`` with ``B > 0`` for one factor."""
        factor = self.model.factors[position]
        return {
            (prev, a): tuple(
                nxt for nxt in range(factor.size) if float(factor.b[nxt][prev][a]) > 0.0
            )
            for prev in range(factor.size)
            for a in range(factor.n_actions)
        }

    def initial_values(self, position: int) -> list[int]:
        factor = self.model.factors[position]
        if factor.d is None:
            return list(range(factor.size))
        return [x for x in range(factor.size) if float(factor.d[x]) > 0.0]

    def control_of(self, position: int) -> int | None:
        """The control-group position that drives factor ``position`` (None: uncontrolled)."""
        control = self.model.factors[position].control
        names = [g.name for g in self.model.controls]
        return names.index(control) if control in names else None

    def value_label(self, position: int, value: int) -> str:
        """The state label of a factor value, safe for a comment."""
        labels = self.model.factors[position].labels
        return comment_safe(labels[value]) if labels and value < len(labels) else str(value)

    def action_label(self, group: int, value: int) -> str:
        labels = self.model.controls[group].labels
        return comment_safe(labels[value]) if labels and value < len(labels) else str(value)

    def props_holding(self, name: str) -> list[int]:
        index = next(i for i, p in enumerate(self.lts.propositions) if p.name == name)
        return [s for s in range(self.lts.n_states) if index in self.lts.labelling[s]]

    def properties(self) -> list[Predicate]:
        return [*self.forbid, *self.goal]

    def header(self, connector: str, **extra: Any) -> dict[str, Any]:
        """What :func:`read_header` needs to map tool output back to CIR."""
        refs = References(self.graph)
        return {
            "header": HEADER_VERSION,
            "connector": connector,
            "cir": self.graph.graph_id,
            "factors": [
                {"id": ident, "name": f.name, "node": refs.node_id(f.name), "size": f.size}
                for ident, f in zip(self.factor_ids, self.model.factors, strict=True)
            ],
            "controls": [
                {"id": ident, "name": g.name, "node": refs.node_id(g.name), "size": g.size}
                for ident, g in zip(self.control_ids, self.model.controls, strict=True)
            ],
            "properties": [p.to_dict() for p in self.properties()],
            **extra,
        }


def prepare(
    connector: str,
    cir: CIRGraph,
    params: Mapping[str, Any],
    names: Mangler,
    *,
    operation: str = "export",
    factor_prefix: str = "",
    control_prefix: str = "",
) -> Prepared | OperationResult:
    """The support of ``cir`` or the outcome that stops the export."""
    cap = int(params.get("max_states") or DEFAULT_MAX_STATES)
    try:
        support = support_model(cir)
        lts = build_lts(cir, max_states=cap)
    except LTSError as exc:
        if exc.loss is not None:
            result = OperationResult.refused(operation, connector, [str(exc)])
            result.data["loss"] = [exc.loss.to_dict()]
            return result
        return OperationResult.unsupported(
            operation,
            connector,
            f"{connector} needs categorical hidden-state factors with B: {exc}",
        )
    except ValueError as exc:
        return OperationResult.unsupported(operation, connector, f"no discrete support: {exc}")
    model = support.model
    prepared = Prepared(cir, model, lts, list(lts.loss), names)
    prepared.factor_ids = [
        names.name("factor", f.name, prefix=factor_prefix, size=f.size) for f in model.factors
    ]
    prepared.control_ids = [
        names.name("control", g.name, prefix=control_prefix, size=g.size) for g in model.controls
    ]
    try:
        prepared.forbid = [
            parse_predicate(raw, model, lts, ident=f"Safe_{i + 1}", kind="forbid")
            for i, raw in enumerate(_listed(params.get("forbid")))
        ]
        prepared.goal = [
            parse_predicate(raw, model, lts, ident=f"Goal_{i + 1}", kind="goal")
            for i, raw in enumerate(_listed(params.get("goal")))
        ]
    except PredicateError as exc:
        return OperationResult.failed(
            operation, connector, str(exc), [error("GC-CHK-001", str(exc))]
        )
    for pred in prepared.properties():
        names.reserve(pred.ident)
    return prepared


def _listed(raw: Any) -> list[Any]:
    if raw is None:
        return []
    return list(raw) if isinstance(raw, list) else [raw]


# -------------------------------------------------------------------- header
def header_line(data: Mapping[str, Any]) -> str:
    """The header as one line of JSON (``/`` escaped: safe in every comment syntax)."""
    text = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return f"{HEADER_TAG} " + text.replace("/", "\\/").replace("--", "-\\u002d")


def read_header(artifact: Artifact) -> dict[str, Any] | None:
    """The header :func:`header_line` wrote into the artifact, if any."""
    if len(artifact.data) > MAX_ARTIFACT_BYTES:
        return None
    text = artifact.data.decode("utf-8", "replace")
    for line in text.splitlines()[:40]:
        start = line.find(f"{HEADER_TAG} {{")
        if start < 0:
            continue
        body = line[start + len(HEADER_TAG) + 1 :]
        end = body.rfind("}")
        try:
            data = json.loads(body[: end + 1])
        except ValueError:
            return None
        return data if isinstance(data, dict) and data.get("header") == HEADER_VERSION else None
    return None


def artifact_problem(artifact: Artifact, connector: str) -> OperationResult | None:
    """Oversized or headerless artifacts cannot be validated against their model."""
    if len(artifact.data) > MAX_ARTIFACT_BYTES:
        return OperationResult.refused(
            "validate_target",
            connector,
            [f"artifact is {len(artifact.data)} bytes, above the {MAX_ARTIFACT_BYTES} cap"],
        )
    header = read_header(artifact)
    if header is None or header.get("connector") != connector:
        return OperationResult.failed(
            "validate_target",
            connector,
            f"{artifact.name} has no {connector} header: validate artifacts this connector "
            "exported",
        )
    return None


def value_maps(header: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Target identifiers of the factors and the controls, in model order."""
    return [f["id"] for f in header["factors"]], [g["id"] for g in header["controls"]]


# --------------------------------------------------------------------- traces
def raw_trace(header: Mapping[str, Any], steps: Sequence[Step]) -> list[dict[str, Any]]:
    """A tool path in CIR names (no model needed): factor and control values per step."""
    factors = [f["name"] for f in header["factors"]]
    controls = [g["name"] for g in header["controls"]]
    out = []
    for state, action in steps:
        row: dict[str, Any] = {"state": dict(zip(factors, state, strict=True))}
        if action is not None and controls:
            row["action"] = dict(zip(controls, action, strict=True))
        out.append(row)
    return out


@dataclass
class Finding:
    """One checked property: verdict and, when the tool gives one, its path."""

    prop: str  # property id in the artifact
    kind: str  # invariant | reachability | ctl | ltl | deadlock | ...
    verdict: str  # holds | violated | reachable | unreachable | unknown
    steps: list[Step] = field(default_factory=list)
    loop_start: int | None = None
    detail: str = ""

    @property
    def trace_verdict(self) -> str:
        return "witness" if self.verdict == "reachable" else "counterexample"

    def to_dict(self, header: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"property": self.prop, "kind": self.kind, "verdict": self.verdict}
        if self.detail:
            out["detail"] = self.detail
        if self.steps:
            out["trace"] = raw_trace(header, self.steps)
            if self.loop_start is not None:
                out["loop_start"] = self.loop_start
        return out


def annotate(
    cir: CIRGraph,
    header: Mapping[str, Any],
    findings: Sequence[Finding],
    source: Mapping[str, Any],
    prefix: str,
) -> tuple[AnnotationSet, list[Diagnostic]]:
    """Every finding with a path as a validated ``trace`` annotation bound to ``cir``."""
    if header.get("cir") != cir.graph_id:
        return AnnotationSet.for_graph(cir), [
            error(
                "GC-CHK-002",
                f"the artifact was exported from {header.get('cir')}, not this model "
                f"({cir.graph_id})",
            )
        ]
    lts = build_lts(cir)
    annotations = AnnotationSet.for_graph(cir)
    problems: list[Diagnostic] = []
    for finding in findings:
        if not finding.steps:
            continue
        try:
            path = [
                (
                    ravel(state, lts.radices),
                    ravel(action, lts.action_radices)
                    if action is not None and lts.action_radices
                    else None,
                )
                for state, action in finding.steps
            ]
        except ValueError as exc:
            problems.append(warning("GC-CHK-003", f"{finding.prop}: unmappable trace: {exc}"))
            continue
        annotations.add(
            trace_from_lts(
                cir,
                lts,
                path,
                annotation_id=f"{prefix}.{finding.prop}",
                source=source,
                verdict=finding.trace_verdict,
                prop=finding.prop,
                loop_start=finding.loop_start,
            )
        )
    problems.extend(validate_annotations(cir, annotations))
    return annotations, problems


def attach_findings(
    result: OperationResult,
    header: Mapping[str, Any],
    findings: Sequence[Finding],
    *,
    cir: CIRGraph | None,
    source: Mapping[str, Any],
    prefix: str,
) -> None:
    """Verdicts into ``data``; with the model, trace annotations on a copy of it."""
    result.data["findings"] = [f.to_dict(header) for f in findings]
    for finding in findings:
        if finding.verdict in ("violated", "unreachable", "unknown"):
            result.diagnostics.append(
                warning(
                    "GC-CHK-010",
                    f"{finding.prop} ({finding.kind}): {finding.verdict}"
                    + (f": {finding.detail}" if finding.detail else ""),
                )
            )
    if cir is None:
        return
    annotations, problems = annotate(cir, header, findings, source, prefix)
    result.diagnostics.extend(problems)
    graph = cir.copy()
    if annotations.annotations and not attach(graph, annotations):
        result.cir = graph
    result.data["annotations"] = annotations.to_dict()


def excerpt(text: str, limit: int = 1200) -> str:
    """A tool's output for a diagnostic: non-empty lines, JVM banners dropped, capped."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("Picked up")]
    out = "\n".join(lines)
    return out if len(out) <= limit else out[:limit] + " ..."


def tool_source(
    result: OperationResult, tool: str, connector: str, artifact: Artifact
) -> dict[str, Any]:
    """The ``source`` of annotations made from a tool run recorded in ``result.tools``."""
    record = result.tools[0] if result.tools else {}
    return {
        "tool": tool,
        "version": str(record.get("version") or "unknown"),
        "connector": connector,
        "artifact_hash": artifact.hash,
    }


def tool_unavailable(connector: str, reason: str | None) -> OperationResult:
    return OperationResult(
        "validate_target", connector, Outcome.UNAVAILABLE, reasons=[reason or "tool missing"]
    )


__all__ = [
    "Finding",
    "Mangler",
    "Predicate",
    "PredicateError",
    "Prepared",
    "annotate",
    "artifact_problem",
    "ascii_identifier",
    "attach_findings",
    "comment_safe",
    "excerpt",
    "header_line",
    "prepare",
    "raw_trace",
    "read_header",
    "tool_source",
    "tool_unavailable",
    "value_maps",
]
