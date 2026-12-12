"""Mermaid ``gantt`` timeline documentation view (``mermaid.gantt``, #109)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.annotations import annotations_of
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.connectors.mermaid import common
from gnn_connector.connectors.mermaid.views import (
    MAX_LINES,
    MEDIA_TYPE,
    _clean_text,
    _mmdc_unavailable,
)
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

_GANTT_TASK = re.compile(r"^(?P<label>[^:]+?)\s*:\s*(?P<meta>.+)$")


@dataclass
class _GanttView:
    title: str
    sections: list[tuple[str, list[str]]]  # (section_name, [task_labels])

    def comparable(self) -> dict[str, Any]:
        return {
            "sections": [
                {"name": name, "tasks": list(tasks)} for name, tasks in self.sections if tasks
            ]
        }


def _gantt_view(cir: CIRGraph, horizon: int | None = None) -> _GanttView:
    title = _clean_text(str(cir.metadata.get("model_name") or "GNN Timeline"))
    # Prefer previously imported gantt timeline metadata when present
    saved = cir.metadata.get("gantt_timeline")
    if isinstance(saved, list) and saved:
        sections = [
            (str(sec["name"]), [str(t) for t in sec.get("tasks") or []])
            for sec in saved
            if isinstance(sec, dict) and sec.get("name")
        ]
        if any(tasks for _, tasks in sections):
            return _GanttView(title, sections)

    # Otherwise check attached plan or trace annotations
    ann_set = annotations_of(cir)
    if ann_set is not None:
        plans = ann_set.of_kind("plan")
        if plans:
            tasks = [f"step_{s['index']}" for s in plans[0].get("steps") or []]
            if tasks:
                return _GanttView(title, [(f"Plan {plans[0]['id']}", tasks)])
        traces = ann_set.of_kind("trace")
        if traces:
            tasks = [f"step_{s['index']}" for s in traces[0].get("steps") or []]
            if tasks:
                return _GanttView(title, [(f"Trace {traces[0]['id']}", tasks)])

    # Default: horizon timesteps over model perception-action cycle
    raw_h = horizon if horizon is not None else cir.metadata.get("num_timesteps")
    steps = min(max(int(raw_h), 1), 12) if isinstance(raw_h, int) else 3
    obs_names = [str(n.get("name")) for n in cir.variables(Role.OBSERVATION)]
    act_names = [str(n.get("name")) for n in cir.variables(Role.ACTION)]
    state_names = [str(n.get("name")) for n in cir.variables(Role.HIDDEN_STATE)]
    sections_out: list[tuple[str, list[str]]] = []
    if state_names:
        sections_out.append(("States", [f"{','.join(state_names)} t{t}" for t in range(steps)]))
    if obs_names:
        sections_out.append(("Observations", [f"{','.join(obs_names)} t{t}" for t in range(steps)]))
    if act_names:
        sections_out.append(("Actions", [f"{','.join(act_names)} t{t}" for t in range(steps)]))
    return _GanttView(title, sections_out)


def _render_gantt(cir: CIRGraph, view: _GanttView, sidecar_hash: str) -> str:
    lines = [
        *common.frontmatter(str(cir.metadata.get("model_name") or "") or None),
        "gantt",
        common.header(cir=cir.graph_id, view="gantt", sidecar=sidecar_hash),
        f"  title {view.title}",
        "  dateFormat YYYY-MM-DD",
    ]
    day = 1
    task_id = 0
    for sec_name, tasks in view.sections:
        if not tasks:
            continue
        lines.append(f"  section {_clean_text(sec_name)}")
        for label in tasks:
            task_id += 1
            start = f"2026-01-{min(day, 28):02d}"
            lines.append(f"    {_clean_text(label)} :t{task_id}, {start}, 1d")
            day += 1
    return "\n".join(lines) + "\n"


@dataclass
class _ParsedGantt:
    title: str | None = None
    sections: list[tuple[str, list[str]]] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)


def _parse_gantt(lines: list[str], file: str) -> _ParsedGantt:
    parsed = _ParsedGantt()
    started = False
    cur_section: str | None = None
    cur_tasks: list[str] = []

    def flush() -> None:
        if cur_section is not None:
            parsed.sections.append((cur_section, list(cur_tasks)))

    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("%%"):
            continue
        if not started:
            if line != "gantt":
                parsed.diagnostics.append(
                    error("GC-MMD-060", "not a Mermaid gantt diagram", span=Span(file, lineno))
                )
                return parsed
            started = True
            continue
        low = line.lower()
        if low.startswith("title "):
            parsed.title = line[6:].strip()
            continue
        if low.startswith(
            (
                "dateformat ",
                "axisformat ",
                "tickinterval ",
                "excludes ",
                "includes ",
                "todaymarker ",
            )
        ):
            continue
        if low.startswith("section "):
            flush()
            cur_section = line[8:].strip() or "Timeline"
            cur_tasks = []
            continue
        task = _GANTT_TASK.match(line)
        if task:
            if cur_section is None:
                cur_section = "Timeline"
                cur_tasks = []
            cur_tasks.append(task.group("label").strip())
            continue
        parsed.diagnostics.append(
            error("GC-MMD-061", f"cannot parse gantt line {line[:80]!r}", span=Span(file, lineno))
        )
    flush()
    if not started:
        parsed.diagnostics.append(error("GC-MMD-060", "not a Mermaid gantt diagram"))
    return parsed


class MermaidGanttConnector(Connector):
    """Mermaid ``gantt`` timeline documentation view (``mermaid.gantt``)."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        horizon = (opts.params if opts else {}).get("horizon")
        view = _gantt_view(cir, int(horizon) if horizon is not None else None)
        if not view.sections:
            return OperationResult.unsupported(
                "export", self.id, "the model has no variables, plans or timeline steps for Gantt"
            )
        side = sidecar.build(cir)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-MMD-GANTT-TENSORS",
                LossSeverity.INFO,
                "Gantt timeline omits generative tensors and edges (kept in the sidecar)",
                recoverable_via="sidecar",
            )
        )
        loss.sidecars.append(sidecar.ref(side))
        text = _render_gantt(cir, view, side.hash)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.gantt.mmd", MEDIA_TYPE, text), side],
            data={
                "sections": len(view.sections),
                "tasks": sum(len(t) for _, t in view.sections),
            },
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        try:
            text = src.text()
        except InputError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        meta, lines, problem = common.read_frontmatter(text)
        if len(lines) > MAX_LINES:
            return OperationResult.refused("import", self.id, [f"more than {MAX_LINES} lines"])
        loss.extend(common.frontmatter_loss(problem))
        loss.extend(common.directive_loss(lines))
        head = common.parse_header(lines)
        parsed = _parse_gantt(lines, src.name)
        if parsed.diagnostics:
            return OperationResult.failed(
                "import", self.id, "not a readable gantt diagram", parsed.diagnostics
            )
        origin = Origin(self.id, src.hash)
        title = str(meta.get("title") or parsed.title or f"{src.name} (gantt)")
        graph = CIRGraph(
            metadata={
                "model_name": title,
                "gantt_timeline": [
                    {"name": sec, "tasks": tasks} for sec, tasks in parsed.sections if tasks
                ],
            }
        )
        # Represent each timeline section as a Process node for graph completeness
        for idx, (sec, tasks) in enumerate(parsed.sections):
            if not tasks:
                continue
            graph.add_node(
                Node(
                    f"p:section_{idx}",
                    NodeKind.PROCESS,
                    origin,
                    {"name": sec, "variant": "timeline", "tasks": list(tasks)},
                )
            )
        loss.add(
            LossItem(
                "LOSS-MMD-GANTT-TENSORS",
                LossSeverity.INFO,
                "Gantt diagrams carry timeline labels only (attach sidecar to restore full CIR)",
                recoverable_via="sidecar",
            )
        )
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return _gantt_view(graph).comparable()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        _, lines, _ = common.read_frontmatter(text)
        parsed = _parse_gantt(lines, artifact.name)
        return _mmdc_unavailable(
            self.id,
            artifact,
            parsed.diagnostics,
            {
                "sections": len(parsed.sections),
                "tasks": sum(len(t) for _, t in parsed.sections),
            },
        )
