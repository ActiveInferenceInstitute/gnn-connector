"""Backlog scoring (SPEC 25.3, issue #27): ``data/roadmap.yaml`` and its ranked report.

Each entry scores one connector issue: ``score = value x feasibility x
safety_headroom / maintenance``. Safety headroom is 3, 2 or 1 for S0, S1 or S2,
taken from the stricter of the manifest and the issue, so an entry may not
claim more headroom than its manifest's safety class allows. The report ranks
entries (score descending, then issue number) and flags planned manifests with
no entry and entries whose connector has no manifest yet.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.core.schemas import schema_errors
from gnn_connector.registry.manifest import ConnectorManifest

ROADMAP_PATH = Path(__file__).resolve().parents[1] / "data" / "roadmap.yaml"
HEADROOM = {"S0": 3, "S1": 2, "S2": 1, "S3": 0}


@dataclass(frozen=True)
class RoadmapEntry:
    id: str
    issue: int
    value: int
    feasibility: int
    safety_headroom: int
    maintenance: int
    justification: str

    @property
    def score(self) -> Fraction:
        product = self.value * self.feasibility * self.safety_headroom
        return Fraction(product, self.maintenance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "issue": self.issue,
            "score": round(float(self.score), 2),
            "value": self.value,
            "feasibility": self.feasibility,
            "safety_headroom": self.safety_headroom,
            "maintenance": self.maintenance,
            "justification": self.justification,
        }


@dataclass(frozen=True)
class Roadmap:
    scored: str
    entries: tuple[RoadmapEntry, ...]
    source: str = str(ROADMAP_PATH)

    def ranked(self) -> list[RoadmapEntry]:
        return sorted(self.entries, key=lambda e: (-e.score, e.issue))

    def by_id(self) -> dict[str, RoadmapEntry]:
        return {e.id: e for e in self.entries}

    def problems(self, manifests: Iterable[ConnectorManifest]) -> list[str]:
        """Duplicates, planned manifests without an entry, headroom above the safety class."""
        out: list[str] = []
        for key in ("id", "issue"):
            seen: set[Any] = set()
            for entry in self.entries:
                value = getattr(entry, key)
                if value in seen:
                    out.append(f"{key} {value} appears twice")
                seen.add(value)
        entries = self.by_id()
        for manifest in manifests:
            scored = entries.get(manifest.id)
            if scored is None:
                if manifest.status == "planned":
                    out.append(f"planned manifest {manifest.id} has no roadmap entry")
                continue
            allowed = HEADROOM[manifest.safety_class.value]
            if scored.safety_headroom > allowed:
                out.append(
                    f"{manifest.id}: safety_headroom {scored.safety_headroom} exceeds "
                    f"{allowed} for {manifest.safety_class.value}"
                )
        return out

    def report(
        self, manifests: Iterable[ConnectorManifest], limit: int | None = None
    ) -> dict[str, Any]:
        manifests = list(manifests)
        status = {m.id: m.status for m in manifests}
        ranked = []
        for rank, entry in enumerate(self.ranked(), start=1):
            ranked.append({"rank": rank, **entry.to_dict(), "manifest": status.get(entry.id)})
        entries = self.by_id()
        return {
            "scored": self.scored,
            "formula": "value x feasibility x safety_headroom / maintenance",
            "entries": ranked[:limit] if limit else ranked,
            "total": len(ranked),
            "planned_manifests_without_issue": sorted(
                m.id for m in manifests if m.status == "planned" and m.id not in entries
            ),
            "issues_without_manifest": [
                {"id": e.id, "issue": e.issue} for e in self.ranked() if e.id not in status
            ],
            "problems": self.problems(manifests),
        }


class RoadmapError(ValueError):
    pass


def load_roadmap(path: Path = ROADMAP_PATH) -> Roadmap:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    problems = schema_errors("roadmap", data)
    if problems:
        raise RoadmapError(f"{path.name}: " + "; ".join(problems))
    entries = tuple(RoadmapEntry(**entry) for entry in data["entries"])
    return Roadmap(str(data["scored"]), entries, str(path))


def text_table(report: dict[str, Any]) -> str:
    """The ranked list as aligned text (``gnn-connector roadmap --format table``)."""
    lines = [f"{'rank':>4}  {'score':>6}  {'issue':>5}  {'connector':<22} {'manifest':<12} why"]
    for entry in report["entries"]:
        lines.append(
            f"{entry['rank']:>4}  {entry['score']:>6.2f}  #{entry['issue']:<4}  "
            f"{entry['id']:<22} {entry['manifest'] or '-':<12} {entry['justification']}"
        )
    for name in report["planned_manifests_without_issue"]:
        lines.append(f"flag: planned manifest {name} has no roadmap entry")
    lines.append(
        f"{len(report['issues_without_manifest'])} of {report['total']} scored issues have no "
        "manifest yet"
    )
    return "\n".join(lines) + "\n"
