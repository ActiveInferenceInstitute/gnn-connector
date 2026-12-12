"""``icd203.lexicon``: categorical beliefs as calibrated estimative language (W5).

Export only. Every probability of a categorical belief is mapped to the one
band of a versioned lexicon table (``data/calibrations/icd203.lexicon.yaml``)
that contains it, and reported with the band's term, alternative term and
printed range next to the number, so the reader gets the vocabulary and keeps
the value. Beliefs come from, in order: the ``beliefs`` option, the model's
``metadata.posteriors`` (``ach.matrix`` writes them), or the ``D`` prior of
each categorical hidden-state factor (reported: a prior is not a posterior).
The table's name, version and hash are attested as the mapping profile.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.cir.graph import CIRGraph, Node, Role
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.core.hashing import canonical_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TABLE = Path(__file__).resolve().parent.parent / "data" / "calibrations" / "icd203.lexicon.yaml"
DECIMALS = 12
SUM_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Band:
    term: str
    alternative: str
    lower: float
    upper: float
    printed: str
    includes: str  # lower, upper or both

    def contains(self, p: float) -> bool:
        above = p >= self.lower if self.includes in ("lower", "both") else p > self.lower
        below = p <= self.upper if self.includes in ("upper", "both") else p < self.upper
        return above and below


@dataclass(frozen=True)
class Lexicon:
    name: str
    version: str
    hash: str
    source: str
    bands: tuple[Band, ...]
    printed_min: float
    printed_max: float

    def band(self, p: float) -> Band:
        value = round(p, DECIMALS)
        hits = [b for b in self.bands if b.contains(value)]
        if len(hits) != 1:  # the table is checked to partition [0, 1] when loaded
            raise ValueError(f"{p} falls in {len(hits)} bands")
        return hits[0]

    def evidence(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version, "hash": self.hash}


def load_lexicon(path: Path = TABLE) -> Lexicon:
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    bands = tuple(
        Band(
            str(b["term"]),
            str(b.get("alternative") or ""),
            float(b["lower"]),
            float(b["upper"]),
            str(b["printed"]),
            str(b["includes"]),
        )
        for b in data["bands"]
    )
    lexicon = Lexicon(
        str(data["lexicon"]),
        str(data["version"]),
        sha256_bytes(raw),
        str(data["source"]),
        bands,
        float(data["printed_min"]),
        float(data["printed_max"]),
    )
    _check_partition(lexicon)
    return lexicon


def _check_partition(lexicon: Lexicon) -> None:
    """Bands must tile [0, 1]: contiguous, and each shared edge owned by one band."""
    bands = lexicon.bands
    if bands[0].lower != 0.0 or bands[-1].upper != 1.0:
        raise ValueError("bands must start at 0 and end at 1")
    if not bands[0].contains(0.0) or not bands[-1].contains(1.0):
        raise ValueError("0 and 1 must be inside the first and last band")
    for left, right in itertools.pairwise(bands):
        if left.upper != right.lower:
            raise ValueError(f"gap or overlap between {left.term} and {right.term}")
        if left.contains(left.upper) == right.contains(right.lower):
            raise ValueError(f"edge {left.upper} must belong to exactly one band")


def _factor_labels(node: Node, size: int) -> list[str]:
    labels = (node.get("domain") or {}).get("labels")
    return (
        [str(x) for x in labels]
        if labels and len(labels) == size
        else [str(i) for i in range(size)]
    )


def beliefs_of(cir: CIRGraph, param: Any) -> tuple[str, dict[str, list[Any]]]:
    """(source, factor name -> probabilities)."""
    if isinstance(param, dict) and param:
        return "option", {str(k): list(v) for k, v in param.items()}
    posteriors = cir.metadata.get("posteriors")
    if isinstance(posteriors, dict) and posteriors:
        return "posterior", {str(k): list(v) for k, v in posteriors.items()}
    out: dict[str, list[Any]] = {}
    for factor in cir.variables(Role.HIDDEN_STATE):
        domain = factor.get("domain") or {}
        if domain.get("type") != "categorical" or not isinstance(domain.get("size"), int):
            continue
        priors = [
            e.source
            for e in cir.in_edges(factor.id)
            if e.source in cir.nodes and cir.nodes[e.source].get("family") == "D"
        ]
        values = cir.nodes[priors[0]].get("values") if priors else None
        if isinstance(values, list) and len(values) == domain["size"]:
            out[str(factor.get("name"))] = values
    return "prior", out


class Icd203LexiconConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        lexicon = load_lexicon()
        source, beliefs = beliefs_of(cir, params.get("beliefs"))
        if params.get("factor"):
            beliefs = {k: v for k, v in beliefs.items() if k == params["factor"]}
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        if source == "prior" and beliefs:
            loss.add(
                LossItem(
                    "LOSS-ICD203-PRIOR-ONLY",
                    LossSeverity.WARN,
                    "the model carries no posterior; prior beliefs (D) are reported",
                )
            )
        factors = {str(n.get("name")): n for n in cir.variables()}
        estimates = []
        for name in sorted(beliefs):
            values = beliefs[name]
            if not values or any(
                isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1
                for p in values
            ):
                loss.add(
                    LossItem(
                        "LOSS-ICD203-NOT-PROBABILITY",
                        LossSeverity.WARN,
                        "values are not probabilities in [0, 1]; not reported",
                        scope=name,
                    )
                )
                continue
            if abs(sum(values) - 1.0) > SUM_TOLERANCE:
                loss.add(
                    LossItem(
                        "LOSS-ICD203-NOT-PROBABILITY",
                        LossSeverity.WARN,
                        f"values sum to {sum(values)!r}, not 1; not reported",
                        scope=name,
                    )
                )
                continue
            node = factors.get(name)
            labels = (
                _factor_labels(node, len(values)) if node else [str(i) for i in range(len(values))]
            )
            described = (node.get("ach_labels") if node else None) or []
            if len(described) != len(values):
                described = labels
            for label, text, p in zip(labels, described, values, strict=True):
                band = lexicon.band(float(p))
                outside = (
                    not lexicon.printed_min <= round(float(p), DECIMALS) <= lexicon.printed_max
                )
                if outside:
                    loss.add(
                        LossItem(
                            "LOSS-ICD203-OUT-OF-RANGE",
                            LossSeverity.INFO,
                            f"{p!r} is outside the printed {lexicon.printed_min:.0%}"
                            f"-{lexicon.printed_max:.0%} range; extreme term used",
                            scope=f"{name}={label}",
                        )
                    )
                estimates.append(
                    {
                        "factor": name,
                        "state": label,
                        **({"description": str(text)} if str(text) != label else {}),
                        "probability": float(p),
                        "term": band.term,
                        "alternative": band.alternative,
                        "range": band.printed,
                        "band": [band.lower, band.upper, band.includes],
                    }
                )
        if not estimates:
            return OperationResult.unsupported(
                "export", self.id, "no categorical belief (posterior or prior) to express"
            )
        loss.add(
            LossItem(
                "LOSS-ICD203-PRECISION",
                LossSeverity.INFO,
                "numbers are binned into estimative terms; the value is kept beside each term",
            )
        )
        report = {
            "report": "icd203.lexicon/1",
            "model_name": cir.metadata.get("model_name"),
            "cir": cir.graph_id,
            "beliefs": source,
            "lexicon": {**lexicon.evidence(), "source": lexicon.source},
            "estimates": estimates,
        }
        lines = [f"# Estimates: {cir.metadata.get('model_name') or 'model'}", ""]
        lines += [
            f"- {e['factor']} = {e.get('description') or e['state']}: "
            f"{e['term']} ({e['alternative']}; "
            f"{e['range']}; p = {e['probability']:.3f})"
            for e in estimates
        ]
        lines += ["", f"Lexicon: {lexicon.name} {lexicon.version} ({lexicon.source})."]
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact("estimates.json", "application/json", canonical_json(report) + b"\n"),
                Artifact("estimates.md", "text/markdown", "\n".join(lines) + "\n"),
            ],
            data={"mapping_profile": lexicon.evidence(), "beliefs": source},
        )
        return result.settle()
