"""``psychopy.experiment``: PsychoPy Builder ``.psyexp`` designs as task models (SPEC 23.10, #126).

Audited against PsychoPy 2026.2.5 (``psychopy/experiment/experiment.xsd`` and the
component definitions; ``docs/audits/psychopy.experiment.md``). The XML is read
with defusedxml; nothing in it is executed: code components, ``$`` expressions
and the loops' cached ``conditions`` literals are never evaluated.

* Routines in the flow are the phases (:mod:`.taskmodel`): the flow order gives
  ``B``; a loop's last routine repeats the loop or leaves it.
* Keyboard (``allowedKeys``), mouse (``clickable``) and slider (``labels`` or
  ``ticks``) components are control factors ``u_<component>`` whose values are
  the allowed responses; static quoted lists only.
* A stimulus parameter that is exactly ``$column`` of the enclosing loop's
  conditions file (CSV; from ``conditions`` or below ``base_dir``) is an
  observation variable ``o_<column>`` whose values are the column's values.
* Code components, other ``$`` expressions, staircases, ``skipIf``, XLSX
  conditions, timing and settings are loss.
"""

from __future__ import annotations

import csv
import io
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.taskmodel import TaskDesign, build_task_model, identifier, spaces
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

ROOT = "PsychoPy2experiment"
ROUTINE_TAGS = ("Routine", "EyetrackerCalibrationRoutine", "EyetrackerValidationRoutine")
RESPONSES = ("KeyboardComponent", "MouseComponent", "SliderComponent")
UNMAPPED_RESPONSES = frozenset(
    {
        "ButtonComponent",
        "cedrusButtonBoxComponent",
        "ioLabsButtonBoxComponent",
        "MicrophoneComponent",
        "CameraComponent",
        "FormComponent",
        "RatingScaleComponent",
        "joystickComponent",
        "joyButtonsComponent",
        "ButtonBoxComponent",
    }
)
SKIPPED = frozenset({"RoutineSettingsComponent", "CodeComponent", "StaticComponent"})
MAX_ROWS = 10_000
MAX_COLUMNS = 256
_COLUMN = re.compile(r"^\$\s*([A-Za-z_][A-Za-z0-9_]*)\s*$")
_ITEM = re.compile(r"""^\s*(?:'([^'\\]*)'|"([^"\\]*)"|(-?[0-9]+(?:\.[0-9]+)?))\s*$""")


class PsychoPyError(ValueError):
    def __init__(self, message: str, code: str = "GC-PSYCHOPY-001") -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Component:
    tag: str
    name: str
    values: dict[str, str]  # Param name -> val

    @property
    def disabled(self) -> bool:
        return self.values.get("disabled", "False").strip() == "True"


@dataclass
class Loop:
    name: str
    kind: str  # TrialHandler | StairHandler | MultiStairHandler
    values: dict[str, str]  # Param name -> val
    body: list[int] = field(default_factory=list)  # flow occurrences inside


@dataclass
class Experiment:
    version: str
    settings: dict[str, str]
    routines: dict[str, list[Component]]
    standalone: set[str]
    occurrences: list[str]  # routine names in flow order
    loops: list[Loop]
    elements: int


def _params(element: Element) -> dict[str, str]:
    return {
        str(p.get("name")): str(p.get("val", ""))
        for p in xmlsafe.children(element, "Param")
        if p.get("name") is not None
    }


def parse_psyexp(data: bytes) -> Experiment:
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        raise PsychoPyError(str(exc)) from exc
    if xmlsafe.local(root.tag) != ROOT:
        raise PsychoPyError(f"root element is {xmlsafe.local(root.tag)!r}, not {ROOT}")
    settings_el = xmlsafe.child(root, "Settings")
    routines_el = xmlsafe.child(root, "Routines")
    flow_el = xmlsafe.child(root, "Flow")
    if routines_el is None or flow_el is None:
        raise PsychoPyError("a .psyexp has Routines and a Flow")
    routines: dict[str, list[Component]] = {}
    standalone: set[str] = set()
    names: set[str] = set()
    for element in routines_el:
        tag = xmlsafe.local(element.tag)
        name = element.get("name")
        if tag not in ROUTINE_TAGS or not name:
            raise PsychoPyError(f"unexpected <{tag}> in Routines")
        if name in routines:
            raise PsychoPyError(f"routine {name!r} defined twice", "GC-PSYCHOPY-002")
        if tag != "Routine":
            standalone.add(name)
        components = []
        for child in element:
            child_name = child.get("name")
            if not child_name:
                raise PsychoPyError(f"routine {name}: a component without a name")
            ctag = xmlsafe.local(child.tag)
            if ctag == "Param":
                continue  # standalone routines carry params directly
            if ctag != "RoutineSettingsComponent":
                if child_name in names:
                    raise PsychoPyError(
                        f"component name {child_name!r} is not unique", "GC-PSYCHOPY-002"
                    )
                names.add(child_name)
            components.append(Component(ctag, child_name, _params(child)))
        routines[name] = components
    occurrences: list[str] = []
    loops: list[Loop] = []
    open_loops: list[Loop] = []
    for element in flow_el:
        tag = xmlsafe.local(element.tag)
        name = str(element.get("name") or "")
        if tag in ROUTINE_TAGS:
            if name not in routines:
                raise PsychoPyError(f"flow names an unknown routine {name!r}", "GC-PSYCHOPY-002")
            for loop in open_loops:
                loop.body.append(len(occurrences))
            occurrences.append(name)
        elif tag == "LoopInitiator":
            loop = Loop(name, str(element.get("loopType") or ""), _params(element))
            if loop.kind not in ("TrialHandler", "StairHandler", "MultiStairHandler"):
                raise PsychoPyError(f"loop {name!r}: unknown loopType {loop.kind!r}")
            if any(other.name == name for other in loops):
                raise PsychoPyError(f"loop {name!r} defined twice", "GC-PSYCHOPY-002")
            loops.append(loop)
            open_loops.append(loop)
        elif tag == "LoopTerminator":
            if not open_loops or open_loops[-1].name != name:
                raise PsychoPyError(
                    f"loop terminator {name!r} closes no open loop", "GC-PSYCHOPY-002"
                )
            open_loops.pop()
        else:
            raise PsychoPyError(f"unexpected <{tag}> in the Flow")
    if open_loops:
        raise PsychoPyError(f"loop {open_loops[-1].name!r} is never closed", "GC-PSYCHOPY-002")
    if not occurrences:
        raise PsychoPyError("the flow holds no routine", "GC-PSYCHOPY-002")
    return Experiment(
        version=str(root.get("version") or ""),
        settings=_params(settings_el) if settings_el is not None else {},
        routines=routines,
        standalone=standalone,
        occurrences=occurrences,
        loops=loops,
        elements=sum(1 for _ in root.iter()),
    )


def static_list(text: str) -> list[str] | None:
    """A static list of quoted strings or numbers (``'left','right'``, ``["a"]``); else None."""
    body = text.strip()
    if body[:1] in "[(" and body[-1:] in "])":
        body = body[1:-1]
    if not body.strip():
        return []
    items = body.split(",")
    if not items[-1].strip():
        items = items[:-1]  # a trailing comma
    out = []
    for item in items:
        match = _ITEM.match(item)
        if match is None:
            return None
        out.append(next(g for g in match.groups() if g is not None))
    return out


def read_conditions(data: bytes, name: str) -> dict[str, list[str]]:
    """Column -> distinct non-empty values in order of first appearance."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PsychoPyError(f"{name}: not UTF-8", "GC-PSYCHOPY-003") from exc
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error as exc:
        raise PsychoPyError(f"{name}: {exc}", "GC-PSYCHOPY-003") from exc
    if not rows or not any(c.strip() for c in rows[0]):
        raise PsychoPyError(f"{name}: no header row", "GC-PSYCHOPY-003")
    header = [c.strip() for c in rows[0]]
    if len(header) > MAX_COLUMNS or len(rows) - 1 > MAX_ROWS:
        raise PsychoPyError(
            f"{name}: more than {MAX_ROWS} rows or {MAX_COLUMNS} columns (GC-PRF-001)"
        )
    out: dict[str, list[str]] = {c: [] for c in header if c}
    for row in rows[1:]:
        for column, cell in zip(header, row, strict=False):
            value = cell.strip()
            if column and value and value not in out[column]:
                out[column].append(value)
    return out


class PsychopyExperimentConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            exp = parse_psyexp(src.data)
        except PsychoPyError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        losses: dict[str, tuple[LossSeverity, str, set[str]]] = {}

        def lose(code: str, severity: LossSeverity, detail: str, scope: str) -> None:
            entry = losses.setdefault(code, (severity, detail, set()))
            entry[2].add(scope)

        try:
            conditions = self._conditions(exp, params, lose)
        except PsychoPyError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        design = self._design(exp, conditions, lose, src.name)
        for code, (severity, detail, scopes) in sorted(losses.items()):
            loss.add(LossItem(code, severity, detail, scope=",".join(sorted(scopes)) or None))
        graph = build_task_model(design, Origin(self.id, src.hash))
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={"spaces": spaces(graph), "phases": len(design.phases), "loops": len(exp.loops)},
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()

    # ---------------------------------------------------------- conditions
    def _conditions(
        self, exp: Experiment, params: Mapping[str, Any], lose: Any
    ) -> dict[str, dict[str, list[str]]]:
        """Loop name -> its conditions columns (empty when none could be read)."""
        given = params.get("conditions") or {}
        base = params.get("base_dir")
        out: dict[str, dict[str, list[str]]] = {}
        for loop in exp.loops:
            out[loop.name] = {}
            if loop.kind != "TrialHandler":
                lose(
                    "LOSS-PSYCHOPY-STAIRCASE",
                    LossSeverity.WARN,
                    "staircase rules are not modeled; the loop's phases repeat",
                    loop.name,
                )
                continue
            if loop.values.get("Selected rows", "").strip():
                lose(
                    "LOSS-PSYCHOPY-SELECTED-ROWS",
                    LossSeverity.INFO,
                    "row selections are not applied; every row's values are kept",
                    loop.name,
                )
            name = loop.values.get("conditionsFile", "").strip()
            if not name:
                continue
            if name.startswith("$"):
                lose(
                    "LOSS-PSYCHOPY-DYNAMIC",
                    LossSeverity.WARN,
                    "$ expressions are never evaluated",
                    f"{loop.name}.conditionsFile",
                )
                continue
            if name.lower().endswith((".xlsx", ".xls")):
                lose(
                    "LOSS-PSYCHOPY-XLSX",
                    LossSeverity.WARN,
                    "Excel conditions files are not read (CSV only)",
                    name,
                )
                continue
            data = self._file(name, given, base)
            if data is None:
                lose(
                    "LOSS-PSYCHOPY-CONDITIONS-MISSING",
                    LossSeverity.WARN,
                    "conditions file not provided (conditions or base_dir)",
                    name,
                )
                continue
            out[loop.name] = read_conditions(data, name)
        return out

    def _file(self, name: str, given: Mapping[str, Any], base: Any) -> bytes | None:
        if name in given:
            value = given[name]
            return value.encode("utf-8") if isinstance(value, str) else bytes(value)
        if base is None:
            return None
        root = Path(os.path.realpath(base))
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise PsychoPyError(f"conditions file {name!r} is outside base_dir", "GC-PSYCHOPY-003")
        path = Path(os.path.realpath(root / name))
        try:
            path.relative_to(root)
        except ValueError:
            raise PsychoPyError(
                f"conditions file {name!r} is outside base_dir", "GC-PSYCHOPY-003"
            ) from None
        if not path.is_file():
            return None
        if path.stat().st_size > 16 * 1024 * 1024:
            raise PsychoPyError(f"{name}: larger than 16 MiB (GC-PRF-001)", "GC-PSYCHOPY-003")
        return path.read_bytes()

    # -------------------------------------------------------------- design
    def _design(
        self,
        exp: Experiment,
        conditions: dict[str, dict[str, list[str]]],
        lose: Any,
        name: str,
    ) -> TaskDesign:
        phases = list(dict.fromkeys(exp.occurrences))
        index = {p: i for i, p in enumerate(phases)}
        successors: dict[int, list[int]] = {}
        for k in range(len(exp.occurrences) - 1):
            successors.setdefault(index[exp.occurrences[k]], []).append(
                index[exp.occurrences[k + 1]]
            )
        for loop in exp.loops:
            if loop.body:
                last, first = exp.occurrences[loop.body[-1]], exp.occurrences[loop.body[0]]
                successors.setdefault(index[last], []).append(index[first])
                if loop.values.get("nReps", "").strip() not in ("", "1"):
                    lose(
                        "LOSS-PSYCHOPY-LOOP-COUNT",
                        LossSeverity.INFO,
                        "repetition counts (nReps, rows) are not modeled",
                        loop.name,
                    )
        scope: dict[str, list[str]] = {p: [] for p in phases}  # routine -> loops around it
        for loop in exp.loops:
            for k in loop.body:
                scope[exp.occurrences[k]].append(loop.name)
        controls: dict[str, list[str]] = {}
        modalities: dict[str, list[str]] = {}
        info: list[dict[str, Any]] = []
        used_columns: set[tuple[str, str]] = set()
        for phase in phases:
            entry: dict[str, Any] = {"name": phase, "kind": "routine", "loops": scope[phase]}
            if phase in exp.standalone:
                entry["kind"] = "standalone"
                lose(
                    "LOSS-PSYCHOPY-STANDALONE",
                    LossSeverity.INFO,
                    "standalone routines (eyetracker calibration) are phases without content",
                    phase,
                )
            columns = {c: loop for loop in scope[phase] for c in conditions.get(loop, {})}
            for component in exp.routines[phase]:
                self._component(
                    component, phase, columns, conditions, entry, controls, modalities, lose
                )
                used_columns.update(entry.pop("_used", set()))
            info.append(entry)
        for loop_name, table in conditions.items():
            unused = sorted(c for c in table if (loop_name, c) not in used_columns)
            for column in unused:
                lose(
                    "LOSS-PSYCHOPY-CONDITION-UNUSED",
                    LossSeverity.INFO,
                    "conditions columns no stimulus shows (they may feed code)",
                    f"{loop_name}.{column}",
                )
        lose(
            "LOSS-PSYCHOPY-TIMING",
            LossSeverity.INFO,
            "component start and stop times are not modeled; phases are untimed",
            "components",
        )
        lose(
            "LOSS-PSYCHOPY-SETTINGS",
            LossSeverity.INFO,
            "experiment settings (window, monitor, data files, info dialog) are not modeled",
            "Settings",
        )
        return TaskDesign(
            name=exp.settings.get("expName") or f"{name} (PsychoPy)",
            phases=phases,
            successors=successors,
            controls=controls,
            modalities=modalities,
            phase_info=info,
            source={"builder": "PsychoPy Builder", "version": exp.version, "file": name},
            final=[index[exp.occurrences[-1]]],
        )

    def _component(
        self,
        component: Component,
        phase: str,
        columns: dict[str, str],
        conditions: dict[str, dict[str, list[str]]],
        entry: dict[str, Any],
        controls: dict[str, list[str]],
        modalities: dict[str, list[str]],
        lose: Any,
    ) -> None:
        where = f"{phase}.{component.name}"
        if component.disabled:
            lose(
                "LOSS-PSYCHOPY-DISABLED",
                LossSeverity.INFO,
                "disabled components are skipped",
                where,
            )
            return
        if component.tag == "CodeComponent":
            lose(
                "LOSS-PSYCHOPY-CODE",
                LossSeverity.WARN,
                "code components are never executed; their effects are not modeled",
                where,
            )
            return
        if component.tag == "RoutineSettingsComponent":
            if component.values.get("skipIf", "").strip():
                lose(
                    "LOSS-PSYCHOPY-SKIP-IF",
                    LossSeverity.WARN,
                    "conditional skipping (skipIf) is not modeled",
                    phase,
                )
            return
        if component.tag in UNMAPPED_RESPONSES:
            lose(
                "LOSS-PSYCHOPY-RESPONSE-UNMAPPED",
                LossSeverity.WARN,
                "responses other than keyboard, mouse and slider are not control factors",
                where,
            )
            return
        if component.tag in RESPONSES:
            values = self._responses(component, where, lose)
            if values is not None:
                variable = f"u_{identifier(component.name)}"
                controls[variable] = values
                entry.setdefault("responses", []).append(variable)
                answer = _COLUMN.match(component.values.get("correctAns", ""))
                if answer and answer.group(1) in columns:
                    entry.setdefault("correct_answers", {})[variable] = answer.group(1)
            return
        for param, value in sorted(component.values.items()):
            text = value.strip()
            if not text.startswith("$"):
                continue
            match = _COLUMN.match(text)
            if match and match.group(1) in columns:
                column = match.group(1)
                loop = columns[column]
                variable = f"o_{identifier(column)}"
                values = modalities.setdefault(variable, [])
                values.extend(v for v in conditions[loop][column] if v not in values)
                entry.setdefault("stimuli", {}).setdefault(component.name, []).append(variable)
                entry.setdefault("_used", set()).add((loop, column))
            else:
                lose(
                    "LOSS-PSYCHOPY-DYNAMIC",
                    LossSeverity.WARN,
                    "$ expressions that are not a conditions column are never evaluated",
                    f"{where}.{param}",
                )

    def _responses(self, component: Component, where: str, lose: Any) -> list[str] | None:
        fields = component.values
        if component.tag == "KeyboardComponent":
            raw = fields.get("allowedKeys", "")
        elif component.tag == "MouseComponent":
            raw = fields.get("clickable", "")
            if not raw.strip():
                return ["click"]
        else:  # slider
            raw = fields.get("labels", "").strip() or fields.get("ticks", "")
            if fields.get("granularity", "0").strip() not in ("", "0", "0.0", "1"):
                lose(
                    "LOSS-PSYCHOPY-SLIDER-GRANULARITY",
                    LossSeverity.INFO,
                    "slider positions between labels are not values of the control factor",
                    where,
                )
        if raw.strip().startswith("$"):
            values = None
        else:
            values = static_list(raw)
            if values is None and component.tag == "MouseComponent":
                values = [v.strip() for v in raw.split(",") if v.strip()] or None
        if not values:
            lose(
                "LOSS-PSYCHOPY-DYNAMIC",
                LossSeverity.WARN,
                "response sets that are empty (any key) or computed are not modeled",
                where,
            )
            return None
        return list(dict.fromkeys(values))
