"""``plantuml.state``: PlantUML state diagrams <-> one factor's transitions (SPEC 23.3, W1).

Same model view and conventions as ``mermaid.stateDiagram`` (shared through
:mod:`gnn_connector.connectors.statechart`), in PlantUML syntax::

    @startuml
    ' gnn-connector cir=sha256:... factor=s sidecar=sha256:...
    title Lab Incubation Agent
    state "Idle" as S0
    [*] --> S0
    S0 --> S1 : a=incubate
    @enduml

Arrows may carry a direction or style (``-down->``, ``-[#red]->``, ``->``).
Composite states (``state X {``) and their concurrent regions (``--``, ``||``)
become gated child factors (:mod:`gnn_connector.cir.statechart`); history
(``[H]``, ``X[H*]``), ``entry``/``exit``/``do`` behaviours, guards and effects
are reported as loss. Colors, stereotypes (``<<choice>>``), ``skinparam``
blocks, notes, block comments (``/' ... '/``) and preprocessor lines
(``!theme``) are skipped and reported.
"""

from __future__ import annotations

import re
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.statechart import Statechart, action_ids, state_ids, view_loss
from gnn_connector.cir.validate import validate
from gnn_connector.cir.views import SelectionError, transition_view
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/vnd.plantuml"
COMMENT = "'"
_ARROW = r"-+(?:\[[^\]]*\])?(?:up|down|left|right|u|d|l|r)?-*>"
_TRANSITION = re.compile(
    rf"^(?P<a>\[\*\]|[\w.]+)\s*{_ARROW}\s*"
    r"(?P<b>\[\*\]|(?P<owner>[\w.]+)?\[H(?P<deep>\*)?\]|[\w.]+)\s*(?::\s*(?P<label>.*))?$"
)
_COMPOSITE = re.compile(
    r'^state\s+(?:"(?P<desc>[^"]*)"\s+as\s+)?(?P<id>[\w.]+)(?:\s*(?:<<[^>]*>>|#[\w#]+))*\s*\{$'
)
_ALIAS = re.compile(r'^state\s+"(?P<desc>[^"]*)"\s+as\s+(?P<id>[\w.]+)\s*(?::\s*(?P<more>.+))?$')
_BARE = re.compile(r"^state\s+(?P<id>[\w.]+)\s*(?::\s*(?P<desc>.+))?$")
_DECORATION = re.compile(r"\s*(?:<<[^>]*>>|##?(?:\[[^\]]*\])?[\w#]+)")  # stereotypes, colors
_PSEUDO = re.compile(r"<<\s*(choice|fork|join|start|end|history\*?|entryPoint|exitPoint)\s*>>")
_START = re.compile(r"^@startuml\b")
_END = re.compile(r"^@enduml\b")
_DESC = re.compile(r"^(?P<id>[\w.]+)\s*:\s*(?P<desc>.+)$")


class PlantUmlStateConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        try:
            view = transition_view(cir, (opts.params if opts else {}).get("factor"))
        except SelectionError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        loss = view_loss(cir, view, self.id)
        ids, actions = state_ids(view), action_ids(view)
        side = sidecar.build(cir)
        action_var = next((n for n in cir.variables() if n.get("role") == "action"), None)
        lines = [
            "@startuml",
            f"{COMMENT} "
            + sidecar.header_fields(
                cir=cir.graph_id,
                factor=view.factor,
                b=view.b_name,
                d=view.d_name,
                action=str(action_var.get("name")) if action_var else None,
                actions=",".join(actions),
                sidecar=side.hash,
            ),
        ]
        if cir.metadata.get("model_name"):
            lines.append(f"title {cir.metadata['model_name']}")
        labels = view.state_labels
        for index, ident in enumerate(ids):
            text = labels[index] if labels else f"state {index}"
            lines.append(f'state "{text.replace(chr(34), chr(39))}" as {ident}')
        lines += [f"[*] --> {ids[i]}" for i in view.initial or []]
        lines += [f"{ids[j]} --> {ids[i]} : a={actions[a]}" for j, i, a in view.transitions]
        lines += [f"{ids[i]} --> [*]" for i in view.terminal]
        lines.append("@enduml")
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.puml", MEDIA_TYPE, "\n".join(lines) + "\n"), side],
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        raw = src.text().splitlines()
        head = sidecar.parse_header(raw, COMMENT)
        lines = [ln.strip() for ln in raw]
        first = next((i for i, ln in enumerate(lines) if _START.match(ln)), None)
        last = next((i for i, ln in enumerate(lines) if _END.match(ln) and i > (first or 0)), None)
        if first is None or last is None:
            return OperationResult.failed("import", self.id, "not a PlantUML @startuml document")
        parsed = Statechart()
        blocks: list[bool] = []  # open braces: True for a composite state, False when flattened
        title = lines[first][len("@startuml") :].strip() or None  # @startuml NAME
        skipped: dict[str, int] = {}
        mode = ""  # inside a "note", "comment" or "skinparam" block

        def skip(kind: str) -> None:
            skipped[kind] = skipped.get(kind, 0) + 1

        for number, line in enumerate(lines[first + 1 : last], start=first + 2):
            if mode:
                ended = {
                    "note": line.startswith("end note") or line == "endnote",
                    "comment": line.endswith("'/"),
                    "skinparam": line == "}",
                }[mode]
                mode = "" if ended else mode
                continue
            if line.startswith("/'"):
                mode = "" if line.endswith("'/") and len(line) > 3 else "comment"
                skip("comment")
                continue
            if not line or line.startswith(COMMENT):
                continue
            if line.startswith("note "):
                mode = "" if ":" in line or re.match(r'^note\s+"', line) else "note"
                skip("note")
                continue
            if line.startswith("skinparam"):
                mode = "skinparam" if line.endswith("{") else ""
                skip("skinparam")
                continue
            if line.startswith("!") or line.startswith(("hide ", "show ", "scale ")):
                skip("directive")
                continue
            if line.startswith(("title ", "left to right", "top to bottom")):
                title = line[6:].strip() if line.startswith("title ") else title
                continue
            if composite := _COMPOSITE.match(line):
                parsed.open(composite.group("id"))
                if composite.group("desc"):
                    parsed.describe(composite.group("id"), composite.group("desc"))
                blocks.append(True)
                continue
            if line.startswith("state ") and line.endswith("{"):
                loss.add(
                    LossItem(
                        "LOSS-PUML-COMPOSITE",
                        LossSeverity.WARN,
                        f"line {number}: composite state flattened",
                    )
                )
                blocks.append(False)
                continue
            if line == "}" and blocks and blocks.pop():
                parsed.close()
                continue
            if line in ("--", "||") and blocks and blocks[-1] and parsed.split():
                continue
            if line in ("}", "--", "||"):
                if line != "}":
                    loss.add(
                        LossItem(
                            "LOSS-PUML-CONCURRENCY",
                            LossSeverity.WARN,
                            f"line {number}: concurrent region flattened",
                        )
                    )
                continue
            plain = _DECORATION.sub("", line) if line.startswith("state ") else line
            if plain != line:
                skip("color or stereotype")
            if line.startswith("state ") and (pseudo := _PSEUDO.search(line)):
                loss.add(
                    LossItem(
                        "LOSS-PUML-PSEUDOSTATE",
                        LossSeverity.WARN,
                        f"line {number}: <<{pseudo.group(1)}>> read as an ordinary state",
                    )
                )
            if match := _ALIAS.match(plain):
                more = match.group("more")
                parsed.descriptions[parsed.state(match.group("id"))] = match.group("desc")
                if more:
                    skip("state description")
            elif match := _BARE.match(plain):
                parsed.state(match.group("id"))
                if match.group("desc"):
                    parsed.describe(match.group("id"), match.group("desc"))
            elif match := _TRANSITION.match(line):
                target: str | None = match.group("b")
                if "[H" in str(target):
                    target = parsed.history(match.group("owner"), bool(match.group("deep")))
                if target is not None:
                    parsed.transition(
                        match.group("a"), target, (match.group("label") or "").strip()
                    )
            elif match := _DESC.match(line):
                parsed.describe(match.group("id"), match.group("desc"))
            else:
                result.diagnostics.append(
                    error(
                        "GC-PUML-001",
                        f"cannot parse {line!r}",
                        span=Span(file=src.name, line=number),
                    )
                )
        for kind, count in sorted(skipped.items()):
            loss.add(LossItem("LOSS-PUML-STYLE", LossSeverity.INFO, f"{count} {kind} line(s)"))
        if not parsed.states:
            return OperationResult.failed("import", self.id, "no states", result.diagnostics)
        graph = parsed.build(head, title or f"{src.name} (PlantUML)", Origin(self.id, src.hash))
        loss.extend(parsed.loss)
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            return transition_view(graph).comparable()
        except SelectionError as exc:
            return {"error": str(exc)}
