"""``ach.matrix``: Analysis of Competing Hypotheses matrices <-> a single-factor model (W5).

ACH (an analytic, defensive method) rates each evidence item against each
hypothesis on an ordinal consistency scale. Import reads the matrix (this
connector's own documented JSON or CSV layout, see docs/connectors/ach.matrix.md)
with a *declared* rating scale, and builds:

* one categorical hidden-state factor ``hypothesis`` with a static ``B``
  (identity) and ``D`` from the declared priors (uniform when none);
* one observation modality ``o_<item>`` per evidence item with outcomes
  ``present`` / ``absent`` and ``A_<item>[present, h] = likelihood(rating)``
  from a versioned calibration table (``data/calibrations/ach.ratings.yaml``
  or a table embedded in the input); the table's name, version and hash are
  reported (``LOSS-ACH-CALIBRATION``) and attested (``mapping_profile``);
* ``metadata.evidence_observed`` (which items were reported, and how) and
  ``metadata.posteriors``: the exact posterior over hypotheses given them,
  with evidence items conditionally independent given the hypothesis.

Export reports, for any model with one categorical factor, its ``D`` and
``A`` modalities over it, the posterior given the observed evidence, the ACH
inconsistency score per hypothesis (when ratings are known) and the evidence
still to collect ranked by expected information gain (bits). Nothing is
executed; the report is data.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.hashing import canonical_json, content_hash, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

CALIBRATIONS = Path(__file__).resolve().parent.parent / "data" / "calibrations" / "ach.ratings.yaml"
FORMAT_VERSION = "1"
OUTCOMES = ("present", "absent")
OBSERVED = ("present", "absent", "unknown")
RESERVED_COLUMNS = ("id", "evidence", "observed", "credibility", "relevance", "source", "notes")
MAX_HYPOTHESES = 64
MAX_EVIDENCE = 2000
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class AchError(ValueError):
    pass


@dataclass(frozen=True)
class Scale:
    name: str
    version: str
    hash: str
    likelihood: dict[str, float]
    inconsistency: dict[str, float]
    source: str = ""

    def evidence(self) -> dict[str, str]:
        """``mapping_profile`` attestation evidence (GC-MAP-004)."""
        return {"name": f"ach.ratings/{self.name}", "version": self.version, "hash": self.hash}


def bundled_scale(name: str) -> Scale | None:
    raw = CALIBRATIONS.read_bytes()
    table = yaml.safe_load(raw)
    scale = (table.get("scales") or {}).get(name)
    if scale is None:
        return None
    return _scale(name, str(table["version"]), sha256_bytes(raw), scale, str(table["source"]))


def _scale(name: str, version: str, digest: str, data: Any, source: str = "") -> Scale:
    ratings = data.get("ratings") if isinstance(data, dict) else None
    if not isinstance(ratings, dict) or not ratings:
        raise AchError(f"rating scale {name!r} declares no ratings")
    likelihood, inconsistency = {}, {}
    for code, spec in ratings.items():
        value = spec.get("likelihood") if isinstance(spec, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
            raise AchError(f"rating {code!r}: likelihood must be a number in (0, 1)")
        likelihood[str(code)] = float(value)
        inconsistency[str(code)] = float(spec.get("inconsistency", 0))
    return Scale(name, version, digest, likelihood, inconsistency, source)


@dataclass
class Item:
    id: str
    label: str
    observed: str
    ratings: dict[str, str]
    extras: dict[str, str] = field(default_factory=dict)


@dataclass
class Matrix:
    title: str | None
    scale_ref: Any
    hypotheses: list[tuple[str, str]]  # (id, label)
    priors: dict[str, float]
    items: list[Item]
    unmapped: list[str] = field(default_factory=list)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def read_json(text: str) -> Matrix:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise AchError(f"not JSON: {type(exc).__name__}") from exc
    if not isinstance(data, dict) or str(data.get("ach_matrix")) != FORMAT_VERSION:
        raise AchError(f'not an ACH matrix: expected "ach_matrix": "{FORMAT_VERSION}"')
    hyps, priors = [], {}
    for raw in data.get("hypotheses") or []:
        if not isinstance(raw, dict) or not _text(raw.get("id")):
            raise AchError("every hypothesis needs an id")
        hyps.append((_text(raw["id"]), _text(raw.get("label")) or _text(raw["id"])))
        if raw.get("prior") is not None:
            priors[_text(raw["id"])] = raw["prior"]
    items = []
    for raw in data.get("evidence") or []:
        if not isinstance(raw, dict) or not _text(raw.get("id")):
            raise AchError("every evidence item needs an id")
        ratings = raw.get("ratings") or {}
        if not isinstance(ratings, dict):
            raise AchError(f"evidence {raw['id']}: ratings must be an object")
        extras = {
            k: _text(raw[k]) for k in ("credibility", "relevance", "source", "notes") if k in raw
        }
        observed = raw.get("observed", "present")
        observed = {True: "present", False: "unknown"}.get(observed, observed)
        items.append(
            Item(
                _text(raw["id"]),
                _text(raw.get("label")) or _text(raw["id"]),
                _text(observed).lower(),
                {_text(k): _text(v) for k, v in ratings.items()},
                extras,
            )
        )
    known = {"ach_matrix", "title", "rating_scale", "hypotheses", "evidence"}
    return Matrix(
        _text(data.get("title")) or None,
        data.get("rating_scale"),
        hyps,
        priors,
        items,
        sorted(set(data) - known),
    )


def read_csv(text: str) -> Matrix:
    lines = text.splitlines()
    meta: dict[str, str] = {}
    body: list[str] = []
    for line in lines:
        if line.startswith("#") and not body:
            key, _, value = line[1:].partition(":")
            meta[key.strip().lower()] = value.strip()
        elif line.strip():
            body.append(line)
    if meta.get("ach_matrix") != FORMAT_VERSION:
        raise AchError(f"not an ACH matrix: expected a '# ach_matrix: {FORMAT_VERSION}' line")
    try:
        rows = list(csv.reader(io.StringIO("\n".join(body))))
    except csv.Error as exc:
        raise AchError(f"malformed CSV: {exc}") from exc
    if not rows:
        raise AchError("no header row")
    header = [h.strip() for h in rows[0]]
    columns = {h.lower(): i for i, h in enumerate(header) if h.lower() in RESERVED_COLUMNS}
    if "evidence" not in columns and "id" not in columns:
        raise AchError("the header needs an 'evidence' or 'id' column")
    hyps = []
    hyp_columns = []
    for i, name in enumerate(header):
        if name.lower() in RESERVED_COLUMNS:
            continue
        ident, _, label = name.partition(":")
        hyps.append((ident.strip(), label.strip() or ident.strip()))
        hyp_columns.append(i)
    priors: dict[str, Any] = {}
    for part in meta.get("prior", "").split(","):
        if "=" in part:
            key, _, value = part.partition("=")
            try:
                priors[key.strip()] = float(value)
            except ValueError as exc:
                raise AchError(f"prior {part.strip()!r} is not a number") from exc
    items = []
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise AchError(f"row {number}: {len(row)} cells for {len(header)} columns")

        def cell(name: str, row: list[str] = row) -> str:
            return row[columns[name]].strip() if name in columns else ""

        ident = cell("id") or f"E{number - 1}"
        extras = {k: cell(k) for k in ("credibility", "relevance", "source", "notes") if cell(k)}
        items.append(
            Item(
                ident,
                cell("evidence") or ident,
                (cell("observed") or "present").lower(),
                {hyps[k][0]: row[i].strip() for k, i in enumerate(hyp_columns)},
                extras,
            )
        )
    return Matrix(meta.get("title") or None, meta.get("rating_scale"), hyps, priors, items)


def read_matrix(src: Source) -> Matrix:
    try:
        text = src.text()
    except InputError as exc:
        raise AchError(str(exc)) from exc
    if src.name.lower().endswith(".csv") or text.lstrip().startswith("#"):
        return read_csv(text)
    return read_json(text)


def resolve_scale(ref: Any) -> Scale:
    if isinstance(ref, str) and ref:
        scale = bundled_scale(ref)
        if scale is None:
            raise AchError(f"rating scale {ref!r} is not in the bundled calibration table")
        return scale
    if isinstance(ref, dict):
        name = _text(ref.get("id")) or "inline"
        version = _text(ref.get("version"))
        if not version:
            raise AchError("an embedded rating scale needs an id and a version")
        return _scale(name, version, content_hash(ref), ref, _text(ref.get("source")))
    raise AchError("declare the rating scale (rating_scale) or pass the rating_scale option")


def posterior(prior: list[float], likelihoods: list[list[float]]) -> list[float]:
    """Exact Bayes over one factor; ``likelihoods`` holds one row per observed item."""
    weights = list(prior)
    for row in likelihoods:
        weights = [w * p for w, p in zip(weights, row, strict=True)]
    total = sum(weights)
    if total <= 0:
        raise AchError("the observed evidence has zero probability under every hypothesis")
    return [w / total for w in weights]


def entropy(p: list[float]) -> float:
    return -sum(x * math.log2(x) for x in p if x > 0)


def information_gain(belief: list[float], a: list[list[float]]) -> float:
    """Mutual information (bits) between the factor and one modality's outcome."""
    gain = entropy(belief)
    for row in a:
        p_o = sum(r * b for r, b in zip(row, belief, strict=True))
        if p_o > 0:
            gain -= p_o * entropy([r * b / p_o for r, b in zip(row, belief, strict=True)])
    return max(0.0, gain)


def _safe_cell(text: str) -> str:
    """Spreadsheet formula injection guard for exported CSV cells."""
    return "'" + text if text.startswith(FORMULA_PREFIXES) else text


class AchMatrixConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            matrix = read_matrix(src)
            scale = resolve_scale(matrix.scale_ref or params.get("rating_scale"))
        except AchError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-ACH-001", str(exc))]
            )
        diagnostics = self._check(matrix, scale)
        if diagnostics:
            return OperationResult.failed("import", self.id, "invalid ACH matrix", diagnostics)
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        try:
            graph = self._build(matrix, scale, Origin(self.id, src.hash), loss)
        except AchError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-ACH-005", str(exc))]
            )
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], cir=graph, loss=loss
        )
        result.data["mapping_profile"] = scale.evidence()
        result.data["posteriors"] = graph.metadata["posteriors"]
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _check(self, matrix: Matrix, scale: Scale) -> list[Diagnostic]:
        out: list[Diagnostic] = []
        hyp_ids = [h for h, _ in matrix.hypotheses]
        item_ids = [i.id for i in matrix.items]
        if not 2 <= len(hyp_ids) <= MAX_HYPOTHESES:
            out.append(error("GC-ACH-002", f"{len(hyp_ids)} hypotheses (2..{MAX_HYPOTHESES})"))
        if not 1 <= len(item_ids) <= MAX_EVIDENCE:
            out.append(error("GC-ACH-002", f"{len(item_ids)} evidence items (1..{MAX_EVIDENCE})"))
        for kind, ids in (("hypothesis", hyp_ids), ("evidence", item_ids)):
            duplicates = sorted({x for x in ids if ids.count(x) > 1})
            if duplicates:
                out.append(error("GC-ACH-002", f"duplicate {kind} id(s) {duplicates}"))
        for item in matrix.items:
            if item.observed not in OBSERVED:
                out.append(
                    error("GC-ACH-003", f"{item.id}: observed {item.observed!r} not in {OBSERVED}")
                )
            for hyp in hyp_ids:
                code = item.ratings.get(hyp, "") or ("NA" if "NA" in scale.likelihood else "")
                if code not in scale.likelihood:
                    out.append(
                        error(
                            "GC-ACH-003",
                            f"{item.id}/{hyp}: rating {code!r} is not in scale {scale.name} "
                            f"({', '.join(scale.likelihood)})",
                        )
                    )
            extra = sorted(set(item.ratings) - set(hyp_ids))
            if extra:
                out.append(error("GC-ACH-003", f"{item.id}: ratings for unknown {extra}"))
        return out

    def _build(self, matrix: Matrix, scale: Scale, origin: Origin, loss: LossReport) -> CIRGraph:
        hyp_ids = [h for h, _ in matrix.hypotheses]
        n = len(hyp_ids)
        if matrix.priors:
            raw = [matrix.priors.get(h) for h in hyp_ids]
            if any(isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 for p in raw):
                raise AchError("priors must be given for every hypothesis as numbers >= 0")
            total = sum(float(p) for p in raw if p is not None)
            if abs(total - 1.0) > 1e-6:
                raise AchError(f"priors sum to {total}, not 1")
            prior = [float(p) for p in raw if p is not None]
        else:
            prior = [1.0 / n] * n
        graph = CIRGraph()
        order = [0]

        def add(node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
            graph.add_node(Node(node_id, kind, origin, {**attrs, "order": order[0]}))
            order[0] += 1

        def connect(a: str, b: str, op: str) -> None:
            graph.add_edge(
                Edge(
                    a,
                    b,
                    EdgeKind.DEPENDS_ON,
                    origin,
                    {
                        "gnn_op": op,
                        "directed": op == ">",
                        "connection": len(graph.edges),
                        "group_sources": [graph.nodes[a].get("name")],
                        "group_targets": [graph.nodes[b].get("name")],
                        "position": 0,
                    },
                )
            )

        add(
            "v:hypothesis",
            NodeKind.VARIABLE,
            {
                "name": "hypothesis",
                "role": Role.HIDDEN_STATE.value,
                "dimensions": [n, 1],
                "dtype": "float",
                "domain": {"type": "categorical", "size": n, "labels": hyp_ids},
                "description": "competing hypotheses",
                "ach_labels": [label for _, label in matrix.hypotheses],
            },
        )
        add(
            "d:D",
            NodeKind.DISTRIBUTION,
            {
                "name": "D",
                "family": "D",
                "normalization": "sum",
                "shape": [n],
                "values": prior,
                "description": "prior over hypotheses"
                + ("" if matrix.priors else " (uniform: none declared)"),
            },
        )
        identity = [[[1.0 if i == j else 0.0] for j in range(n)] for i in range(n)]
        add(
            "d:B",
            NodeKind.DISTRIBUTION,
            {
                "name": "B",
                "family": "B",
                "normalization": "column",
                "shape": [n, n, 1],
                "values": identity,
                "orientation": ["next_state", "previous_state", "action"],
                "description": "hypotheses do not change during the analysis",
            },
        )
        connect("d:D", "v:hypothesis", ">")
        connect("v:hypothesis", "d:B", "-")
        observed: dict[str, str] = {}
        rows = []
        weighted = []
        for item in matrix.items:
            codes = [item.ratings.get(h) or "NA" for h in hyp_ids]
            present = [scale.likelihood[c] for c in codes]
            a_name, o_name = f"A_{item.id}", f"o_{item.id}"
            add(
                f"v:{o_name}",
                NodeKind.VARIABLE,
                {
                    "name": o_name,
                    "role": Role.OBSERVATION.value,
                    "dimensions": [2, 1],
                    "dtype": "integer",
                    "domain": {"type": "categorical", "size": 2, "labels": list(OUTCOMES)},
                    "description": item.label,
                    **({"ach": item.extras} if item.extras else {}),
                },
            )
            add(
                f"d:{a_name}",
                NodeKind.DISTRIBUTION,
                {
                    "name": a_name,
                    "family": "A",
                    "normalization": "column",
                    "shape": [2, n],
                    "values": [present, [1.0 - p for p in present]],
                    "ach_ratings": codes,
                    "ach_inconsistency": [scale.inconsistency[c] for c in codes],
                    "description": f"likelihood of {item.id} under each hypothesis",
                },
            )
            connect("v:hypothesis", f"d:{a_name}", "-")
            connect(f"d:{a_name}", f"v:{o_name}", "-")
            if item.observed != "unknown":
                observed[o_name] = item.observed
                rows.append(present if item.observed == "present" else [1 - p for p in present])
            if item.extras.get("credibility") or item.extras.get("relevance"):
                weighted.append(item.id)
        loss.add(
            LossItem(
                "LOSS-ACH-CALIBRATION",
                LossSeverity.INFO,
                f"ordinal ratings mapped to likelihoods by calibration {scale.name} "
                f"version {scale.version} ({scale.hash})",
                scope="d:A_*",
            )
        )
        loss.add(
            LossItem(
                "LOSS-ACH-INDEPENDENCE",
                LossSeverity.INFO,
                "evidence items are conditionally independent given the hypothesis",
            )
        )
        if weighted:
            loss.add(
                LossItem(
                    "LOSS-ACH-WEIGHTS",
                    LossSeverity.WARN,
                    f"credibility/relevance of {len(weighted)} item(s) kept as attributes, "
                    "not applied to the likelihoods",
                    scope=",".join(weighted),
                )
            )
        for key in matrix.unmapped:
            loss.add(LossItem("LOSS-ACH-UNMAPPED", LossSeverity.INFO, f"field {key!r} not mapped"))
        belief = posterior(prior, rows)
        graph.metadata = {
            "model_name": matrix.title or "ACH matrix",
            "model_kind": "discrete",
            "evidence_observed": observed,
            "posteriors": {"hypothesis": belief},
            "assumptions": {
                "calibration": scale.evidence(),
                "posterior": "exact Bayes; evidence conditionally independent given hypothesis",
                "static": "B is the identity: hypotheses do not change",
            },
            "model_parameters": {"num_hidden_states": n, "num_obs": [2] * len(matrix.items)},
        }
        return graph

    # ------------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            report = belief_report(cir, params.get("observed"))
        except AchError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-ACH-REPORT-ONLY",
                LossSeverity.INFO,
                "posteriors and evidence rankings only; the model is not written",
            )
        )
        lines = io.StringIO()
        writer = csv.writer(lines, lineterminator="\n")
        writer.writerow(["hypothesis", "label", "prior", "posterior", "inconsistency"])
        for h in report["hypotheses"]:
            writer.writerow(
                [
                    _safe_cell(h["id"]),
                    _safe_cell(h["label"]),
                    f"{h['prior']:.6f}",
                    f"{h['posterior']:.6f}",
                    "" if h["inconsistency"] is None else f"{h['inconsistency']:g}",
                ]
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact("ach.report.json", "application/json", canonical_json(report) + b"\n"),
                Artifact("ach.posterior.csv", "text/csv", lines.getvalue()),
            ],
            data={"posterior": [h["posterior"] for h in report["hypotheses"]]},
        ).settle()


def _modalities(cir: CIRGraph, factor: Node) -> list[tuple[Node, Node]]:
    """(A distribution, observation variable) pairs over ``factor`` alone."""
    n = int((factor.get("domain") or {}).get("size") or 0)
    out = []
    for dist in cir.distributions():
        shape = dist.get("shape") or []
        if dist.get("family") != "A" or len(shape) != 2 or shape[1] != n:
            continue
        linked = {e.source for e in cir.in_edges(dist.id)} | {
            e.target for e in cir.out_edges(dist.id)
        }
        if factor.id not in linked or not isinstance(dist.get("values"), list):
            continue
        obs = [
            cir.nodes[x]
            for x in sorted(linked)
            if x in cir.nodes
            and cir.nodes[x].get("role") == Role.OBSERVATION.value
            and (cir.nodes[x].get("domain") or {}).get("size") == shape[0]
        ]
        if obs:
            out.append((dist, obs[0]))
    return out


def belief_report(cir: CIRGraph, observed_param: Any = None) -> dict[str, Any]:
    """Posterior, inconsistency scores and evidence ranking for a one-factor model."""
    factors = [
        n
        for n in cir.variables(Role.HIDDEN_STATE)
        if (n.get("domain") or {}).get("type") == "categorical"
        and isinstance((n.get("domain") or {}).get("size"), int)
    ]
    if len(factors) != 1:
        raise AchError(f"needs exactly one categorical hidden-state factor, found {len(factors)}")
    factor = factors[0]
    n = int(factor.get("domain")["size"])
    labels = [str(x) for x in (factor.get("domain").get("labels") or range(n))]
    d_nodes = [
        d
        for d in cir.distributions()
        if d.get("family") == "D"
        and (d.get("shape") or [None])[0] == n
        and isinstance(d.get("values"), list)
    ]
    prior = [float(x) for x in d_nodes[0].get("values")] if d_nodes else [1.0 / n] * n
    modalities = _modalities(cir, factor)
    if not modalities:
        raise AchError(f"no A modality over factor {factor.get('name')}")
    observed = dict(cir.metadata.get("evidence_observed") or {})
    if isinstance(observed_param, dict):
        observed.update({str(k): str(v) for k, v in observed_param.items()})
    rows = []
    evidence = []
    for dist, obs in modalities:
        a = [[float(x) for x in row] for row in dist.get("values")]
        outcomes = [str(x) for x in (obs.get("domain") or {}).get("labels") or range(len(a))]
        seen = observed.get(str(obs.get("name")))
        if seen is not None and seen not in outcomes:
            raise AchError(f"{obs.get('name')}: observed {seen!r} not in {outcomes}")
        if seen is not None:
            rows.append(a[outcomes.index(seen)])
        evidence.append(
            {
                "id": str(obs.get("name")),
                "label": str(obs.get("description") or obs.get("name")),
                "observed": seen,
                "ratings": dist.get("ach_ratings"),
                "inconsistency": dist.get("ach_inconsistency"),
                "diagnosticity": max(a[0]) / min(a[0]) if min(a[0]) > 0 else None,
                "a": a,
            }
        )
    belief = posterior(prior, rows)
    for item in evidence:
        item["information_gain_bits"] = (
            None
            if item["observed"] is not None
            else round(information_gain(belief, item.pop("a")), 12)
        )
        item.pop("a", None)
    rated = all(isinstance(e["inconsistency"], list) for e in evidence)
    scale = (cir.metadata.get("assumptions") or {}).get("calibration") or {}
    hypotheses = []
    for k, label in enumerate(labels):
        score = None
        if rated:  # ACH: weighted count of inconsistent ratings of the evidence reported present
            score = sum(
                float(e["inconsistency"][k]) for e in evidence if e["observed"] == "present"
            )
        hypotheses.append(
            {
                "id": label,
                "label": str((factor.get("ach_labels") or labels)[k]),
                "prior": prior[k],
                "posterior": belief[k],
                "inconsistency": score,
            }
        )
    to_collect = sorted(
        (e for e in evidence if e["observed"] is None),
        key=lambda e: (-e["information_gain_bits"], e["id"]),
    )
    return {
        "report": "ach.matrix/1",
        "model_name": cir.metadata.get("model_name"),
        "cir": cir.graph_id,
        "factor": str(factor.get("name")),
        "calibration": scale or None,
        "hypotheses": hypotheses,
        "evidence": evidence,
        "suggested_evidence": [e["id"] for e in to_collect],
        "assumptions": "exact Bayes; modalities conditionally independent given the factor; "
        "information gain = mutual information in bits under the posterior",
    }
