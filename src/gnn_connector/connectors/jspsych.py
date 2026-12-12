"""``jspsych.timeline``: jsPsych 8 timelines (a JSON subset) as task models (SPEC 23.10, #127).

Audited against jsPsych 8.4.0 (``packages/jspsych/src/timeline/index.ts`` and the
plugin documentation; ``docs/audits/jspsych.timeline.md``). jsPsych timelines are
JavaScript; this connector reads the JSON subset ``spec/jspsych-timeline.schema.json``
defines: ``type`` is the plugin's ``info.name`` (``html-keyboard-response``), a
timeline-variable reference is the documented call written as text
(``"jsPsych.timelineVariable('arm')"``) and a function is its source text.
JavaScript is never executed: function sources are recognized and reported.

* Trials are the phases (:mod:`.taskmodel`), in timeline order; a timeline with
  repetitions, timeline variables or a loop function repeats its body; a
  conditional timeline may be skipped. A timeline whose children only override
  parameters is one phase whose overridden parameters vary.
* A flat ``choices`` array is a control factor (one per distinct set, ``u_1``,
  ``u_2``...); keyboard trials without choices accept any key (loss).
* Timeline variables referenced by trial parameters, and parameters overridden
  per child, are observation variables ``o_<name>`` with their values.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.taskmodel import TaskDesign, build_task_model, identifier, spaces
from gnn_connector.connectors.trials import cell_text
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import schema_errors

JSPSYCH_VERSION = "8.4.0"
# docs/plugins of jsPsych 8.4.0 (each plugin's info.name)
PLUGINS = frozenset(
    [
        "animation",
        "audio-button-response",
        "audio-keyboard-response",
        "audio-slider-response",
        "browser-check",
        "call-function",
        "canvas-button-response",
        "canvas-keyboard-response",
        "canvas-slider-response",
        "categorize-animation",
        "categorize-html",
        "categorize-image",
        "cloze",
        "external-html",
        "free-sort",
        "fullscreen",
        "html-audio-response",
        "html-button-response",
        "html-keyboard-response",
        "html-slider-response",
        "html-video-response",
        "iat-html",
        "iat-image",
        "image-button-response",
        "image-keyboard-response",
        "image-slider-response",
        "initialize-camera",
        "initialize-microphone",
        "instructions",
        "maxdiff",
        "mirror-camera",
        "preload",
        "reconstruction",
        "resize",
        "same-different-html",
        "same-different-image",
        "serial-reaction-time-mouse",
        "serial-reaction-time",
        "sketchpad",
        "survey-html-form",
        "survey-likert",
        "survey-multi-choice",
        "survey-multi-select",
        "survey-text",
        "survey",
        "video-button-response",
        "video-keyboard-response",
        "video-slider-response",
        "virtual-chinrest",
        "visual-search-circle",
        "webgazer-calibrate",
        "webgazer-init-camera",
        "webgazer-validate",
    ]
)
# timelineDescriptionKeys of jsPsych 8.4.0
TIMELINE_KEYS = frozenset(
    {
        "timeline",
        "timeline_variables",
        "name",
        "repetitions",
        "loop_function",
        "conditional_function",
        "randomize_order",
        "sample",
        "on_timeline_start",
        "on_timeline_finish",
    }
)
CALLBACKS = frozenset(
    {
        "on_start",
        "on_load",
        "on_finish",
        "on_timeline_start",
        "on_timeline_finish",
        "conditional_function",
        "loop_function",
    }
)
RESPONDING = re.compile(r"(-response|^survey|^categorize-|^same-different-|^cloze$|^maxdiff$)")
_VARIABLE = re.compile(r"""^\s*jsPsych\.timelineVariable\(\s*(['"])([A-Za-z_$][\w$]*)\1\s*\)\s*$""")
_FUNCTION = re.compile(
    r"^\s*(async\s+)?(function\b|\([^()]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>|class\b)", re.DOTALL
)
MAX_NODES = 10_000
MAX_DEPTH = 64


class JsPsychError(ValueError):
    def __init__(self, message: str, code: str = "GC-JSPSYCH-001") -> None:
        super().__init__(message)
        self.code = code


def is_function(value: Any) -> bool:
    return isinstance(value, str) and bool(_FUNCTION.match(value))


def variable_ref(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    match = _VARIABLE.match(value)
    return match.group(2) if match else None


@dataclass
class Block:
    """Phases a flow fragment can start and end in; ``nullable`` when it can be skipped."""

    entries: set[int] = field(default_factory=set)
    exits: set[int] = field(default_factory=set)
    nullable: bool = True


class _Builder:
    def __init__(self) -> None:
        self.phases: list[str] = []
        self.info: list[dict[str, Any]] = []
        self.edges: set[tuple[int, int]] = set()
        self.controls: dict[tuple[str, ...], str] = {}
        self.modalities: dict[str, list[str]] = {}
        self.losses: dict[str, tuple[LossSeverity, str, set[str]]] = {}
        self.unused: dict[str, str] = {}  # variable -> where it was defined
        self.rows: dict[str, list[Mapping[str, Any]]] = {}  # timeline label -> variable rows
        self.nodes = 0

    def lose(self, code: str, severity: LossSeverity, detail: str, scope: str) -> None:
        self.losses.setdefault(code, (severity, detail, set()))[2].add(scope)

    # ------------------------------------------------------------- flow
    def seq(self, blocks: Iterable[Block]) -> Block:
        out = Block()
        for block in blocks:
            for a in out.exits:
                for b in block.entries:
                    self.edges.add((a, b))
            if out.nullable:
                out.entries |= block.entries
            out.exits = out.exits | block.exits if block.nullable else set(block.exits)
            out.nullable = out.nullable and block.nullable
        return out

    def loop(self, block: Block) -> None:
        for a in block.exits:
            for b in block.entries:
                self.edges.add((a, b))

    # ------------------------------------------------------------ nodes
    def array(
        self, items: Sequence[Any], path: str, inherited: dict[str, Any], scope: dict[str, str]
    ) -> Block:
        blocks = []
        for index, item in enumerate(items):
            where = f"{path}.{index}" if path else str(index)
            if isinstance(item, list):
                blocks.append(self.array(item, where, inherited, scope))
            else:
                blocks.append(self.node(item, where, inherited, scope))
        return self.seq(blocks)

    def node(
        self, node: Mapping[str, Any], path: str, inherited: dict[str, Any], scope: dict[str, str]
    ) -> Block:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise JsPsychError(f"more than {MAX_NODES} timeline nodes (GC-PRF-001)")
        if path.count(".") > MAX_DEPTH:
            raise JsPsychError(f"timelines nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        name = node.get("name")
        label = f"{path}[{name}]" if isinstance(name, str) and "timeline" in node else path
        for key in sorted(CALLBACKS & set(node)):
            self.lose(
                "LOSS-JSPSYCH-FUNCTION",
                LossSeverity.WARN,
                "functions and callbacks are never evaluated",
                f"{label}.{key}",
            )
        if "timeline" not in node:
            return self.trial({**inherited, **node}, path, scope, {})
        shared = {k: v for k, v in node.items() if k not in TIMELINE_KEYS}
        merged = {**inherited, **shared}
        rows = node.get("timeline_variables") or []
        inner_scope = dict(scope)
        for row in rows:
            for variable in row:
                inner_scope[str(variable)] = label
                self.unused.setdefault(str(variable), label)
        self.rows[label] = rows
        children = node["timeline"]
        override = bool(children) and all(
            isinstance(c, Mapping) and not ({"type", "timeline"} & set(c)) for c in children
        )
        if override:  # children only override parameters: one phase, varying parameters
            varying = {  # a child without the key shows the inherited value
                key: [c[key] if key in c else merged.get(key) for c in children]
                for key in sorted({k for c in children for k in c})
            }
            block = self.trial(merged, label, inner_scope, varying)
        else:
            block = self.array(children, label, merged, inner_scope)
        repetitions = node.get("repetitions")
        if (
            (isinstance(repetitions, int) and repetitions > 1)
            or len(rows) > 1
            or "loop_function" in node
            or (override and len(children) > 1)
        ):
            self.loop(block)
        if (
            repetitions not in (None, 1)
            or rows
            or node.get("sample")
            or node.get("randomize_order")
            or (override and len(children) > 1)
        ):
            self.lose(
                "LOSS-JSPSYCH-LOOP-COUNT",
                LossSeverity.INFO,
                "repetitions, timeline-variable rows, sampling and order are not counted",
                label,
            )
        if "conditional_function" in node or repetitions == 0:
            block.nullable = True
        return block

    def trial(
        self,
        fields: Mapping[str, Any],
        path: str,
        scope: dict[str, str],
        varying: dict[str, list[Any]],
    ) -> Block:
        plugin = fields.get("type")
        if not isinstance(plugin, str):
            raise JsPsychError(f"trial {path} has no plugin type", "GC-JSPSYCH-002")
        if plugin not in PLUGINS:
            self.lose(
                "LOSS-JSPSYCH-UNKNOWN-PLUGIN",
                LossSeverity.INFO,
                f"plugins outside jsPsych {JSPSYCH_VERSION}'s list: parameters read generically",
                f"{path}:{plugin}",
            )
        index = len(self.phases)
        name = f"{path}:{plugin}"
        self.phases.append(name)
        entry: dict[str, Any] = {"name": name, "kind": "trial", "plugin": plugin}
        for key, value in sorted(fields.items()):
            if key in CALLBACKS or key == "type":
                continue
            where = f"{path}.{key}"
            if is_function(value):
                self.lose(
                    "LOSS-JSPSYCH-FUNCTION",
                    LossSeverity.WARN,
                    "functions and callbacks are never evaluated",
                    where,
                )
                continue
            if key == "data":
                refs = sorted({r for r in _refs(value) if r in scope})
                if refs:
                    entry["data_variables"] = refs
                    for ref in refs:
                        self.unused.pop(ref, None)
                continue
            if key == "choices":
                self._choices(value, plugin, where, entry)
                continue
            reference = variable_ref(value)
            if reference is not None:
                ref = reference
                if ref in scope:
                    self._modality(ref, self._variable_values(scope[ref], ref), entry, key)
                    self.unused.pop(ref, None)
                else:
                    self.lose(
                        "LOSS-JSPSYCH-UNDEFINED-VARIABLE",
                        LossSeverity.WARN,
                        "references to timeline variables no enclosing timeline defines",
                        where,
                    )
        for key, values in varying.items():
            if key == "choices" or key in CALLBACKS:
                continue
            literal = [v for v in values if not is_function(v) and variable_ref(v) is None]
            if any(is_function(v) for v in values):
                self.lose(
                    "LOSS-JSPSYCH-FUNCTION",
                    LossSeverity.WARN,
                    "functions and callbacks are never evaluated",
                    f"{path}.{key}",
                )
            texts = [
                t for t in (cell_text(v) for v in literal if not isinstance(v, (dict, list))) if t
            ]
            if len(set(texts)) > 1:
                self._modality(key, texts, entry, key)
        if "choices" not in fields and "choices" not in varying:
            self._choices(None, plugin, f"{path}.choices", entry)
        self.lose(
            "LOSS-JSPSYCH-PRESENTATION",
            LossSeverity.INFO,
            "timing, prompts and other presentation parameters are not modeled",
            "trials",
        )
        self.info.append(entry)
        return Block({index}, {index}, False)

    def _variable_values(self, label: str, variable: str) -> list[str]:
        rows = self.rows.get(label, [])
        return [t for t in (cell_text(r.get(variable)) for r in rows) if t is not None]

    def _modality(self, name: str, values: list[str], entry: dict[str, Any], param: str) -> None:
        variable = f"o_{identifier(name)}"
        known = self.modalities.setdefault(variable, [])
        known.extend(v for v in dict.fromkeys(values) if v not in known)
        entry.setdefault("stimuli", {}).setdefault(param, []).append(variable)

    def _choices(self, value: Any, plugin: str, where: str, entry: dict[str, Any]) -> None:
        if value == "NO_KEYS":
            return
        if (
            isinstance(value, list)
            and value
            and all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in value)
        ):
            key = tuple(dict.fromkeys(str(cell_text(v)) for v in value))
            if key not in self.controls:
                self.controls[key] = f"u_{len(self.controls) + 1}"
            entry.setdefault("responses", []).append(self.controls[key])
            return
        if value is None and not plugin.endswith("-keyboard-response"):
            if RESPONDING.search(plugin):
                self.lose(
                    "LOSS-JSPSYCH-RESPONSE-UNMAPPED",
                    LossSeverity.WARN,
                    "responses other than a flat choices list are not control factors",
                    where,
                )
            return
        if value is None or value == "ALL_KEYS":
            self.lose(
                "LOSS-JSPSYCH-ANY-KEY",
                LossSeverity.WARN,
                "keyboard trials that accept any key have no finite action space",
                where,
            )
            return
        self.lose(
            "LOSS-JSPSYCH-RESPONSE-UNMAPPED",
            LossSeverity.WARN,
            "responses other than a flat choices list are not control factors",
            where,
        )


def _refs(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _refs(item)
    else:
        ref = variable_ref(value)
        if ref is not None:
            yield ref


def _depth(value: Any, limit: int) -> int:
    """Nesting depth of JSON containers, stopping past ``limit``."""
    depth, frontier = 0, [value]
    while frontier and depth <= limit:
        nested: list[Any] = []
        for item in frontier:
            if isinstance(item, Mapping):
                nested.extend(item.values())
            elif isinstance(item, list):
                nested.extend(item)
        frontier = nested
        depth += 1 if nested else 0
    return depth


class JspsychTimelineConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            document = json.loads(src.text())
        except (ValueError, RecursionError) as exc:
            return self._fail(src, f"not JSON: {str(exc)[:200]}")
        if _depth(document, 4 * MAX_DEPTH) > 4 * MAX_DEPTH:
            return self._fail(src, f"JSON nested deeper than {4 * MAX_DEPTH} (GC-PRF-001)")
        problems = schema_errors("jspsych-timeline", document)
        if problems:
            return self._fail(src, "outside the accepted subset: " + "; ".join(problems[:5]))
        builder = _Builder()
        try:
            if isinstance(document, list):
                whole = builder.array(document, "", {}, {})
            else:
                whole = builder.node(document, "0", {}, {})
        except JsPsychError as exc:
            return self._fail(src, str(exc), exc.code)
        if not builder.phases:
            return self._fail(src, "the timeline holds no trial", "GC-JSPSYCH-002")
        for variable, where in sorted(builder.unused.items()):
            builder.lose(
                "LOSS-JSPSYCH-VARIABLE-UNUSED",
                LossSeverity.INFO,
                "timeline variables no trial parameter shows (they may feed functions)",
                f"{where}.{variable}",
            )
        successors: dict[int, list[int]] = {}
        for a, b in sorted(builder.edges):
            successors.setdefault(a, []).append(b)
        design = TaskDesign(
            name=f"{src.name} (jsPsych)",
            phases=builder.phases,
            successors=successors,
            controls={name: list(values) for values, name in builder.controls.items()},
            modalities=builder.modalities,
            phase_info=builder.info,
            source={"builder": "jsPsych", "version": JSPSYCH_VERSION, "file": src.name},
            final=sorted(whole.exits),
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        for code, (severity, detail, scopes) in sorted(builder.losses.items()):
            loss.add(LossItem(code, severity, detail, scope=",".join(sorted(scopes))))
        graph = build_task_model(design, Origin(self.id, src.hash))
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={"spaces": spaces(graph), "phases": len(design.phases)},
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _fail(self, src: Source, reason: str, code: str = "GC-JSPSYCH-001") -> OperationResult:
        return OperationResult.failed(
            "import", self.id, reason, [error(code, reason, span=Span(src.name))]
        )
