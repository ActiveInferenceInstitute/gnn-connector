"""``mermaid.stateDiagram``: one hidden-state factor's transition support (SPEC 23.3).

Export: states are the values of a categorical hidden-state factor; every
nonzero ``B[next, previous, action]`` becomes ``Sprev --> Snext: a=<action>``;
the support of ``D`` becomes ``[*] --> S``. Import (the SPEC mapping): each
state is a factor value; each labeled transition a nonzero B entry for that
action; unlabeled transitions use the action ``noop``. Probabilities are not
representable (L1 is the support); :mod:`gnn_connector.cir.builders` applies the
shared conventions (uniform over targets, implicit stay). Composite states
(``state X { ... }``) and their ``--`` regions become child factors gated by
their parent (:mod:`gnn_connector.cir.statechart`); export shows the top
factor. With the exported sidecar, import restores the full model (L2).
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
from gnn_connector.connectors.mermaid import common
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/vnd.mermaid"
_TRANSITION = re.compile(
    r"^(?P<a>\[\*\]|[\w.-]+)\s*-->\s*(?P<b>\[\*\]|[\w.-]+)\s*(?::\s*(?P<label>.*))?$"
)
_STATE_ALIAS = re.compile(r'^state\s+"(?P<desc>[^"]*)"\s+as\s+(?P<id>[\w.-]+)\s*$')
_STATE_DESC = re.compile(r"^(?P<id>[\w.-]+)\s*:\s*(?P<desc>.+)$")
_STEREOTYPE = re.compile(r"^state\s+(?P<id>[\w.-]+)\s*<<\w+>>\s*$")  # <<choice>>, <<fork>>
_COMPOSITE = re.compile(r'^state\s+(?:"(?P<desc>[^"]*)"\s+as\s+)?(?P<id>[\w.-]+)\s*\{$')
_CLASS = re.compile(r":::[\w-]+")

# Backwards-compatible names: these lived here before cir.views existed.
__all__ = ["MermaidStateConnector", "SelectionError", "transition_view"]


class MermaidStateConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        factor = (opts.params if opts else {}).get("factor")
        try:
            view = transition_view(cir, factor)
        except SelectionError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        loss = view_loss(cir, view, self.id)
        ids, actions = state_ids(view), action_ids(view)
        side = sidecar.build(cir)
        action_var = next((n for n in cir.variables() if n.get("role") == "action"), None)
        lines = [
            *common.frontmatter(cir.metadata.get("model_name")),
            "stateDiagram-v2",
            common.header(
                cir=cir.graph_id,
                factor=view.factor,
                b=view.b_name,
                d=view.d_name,
                action=str(action_var.get("name")) if action_var else None,
                actions=",".join(actions),
                sidecar=side.hash,
            ),
        ]
        labels = view.state_labels
        for index, ident in enumerate(ids):  # declare in index order: import keeps it
            if labels and ident != labels[index]:
                lines.append(f'  state "{labels[index]}" as {ident}')
            else:
                lines.append(f"  {ident} : {labels[index] if labels else f'state {index}'}")
        lines += [f"  [*] --> {ids[i]}" for i in view.initial or []]
        lines += [f"  {ids[j]} --> {ids[i]}: a={actions[a]}" for j, i, a in view.transitions]
        lines += [f"  {ids[i]} --> [*]" for i in view.terminal]
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.state.mmd", MEDIA_TYPE, "\n".join(lines) + "\n"), side],
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        meta, lines, problem = common.read_frontmatter(src.text())
        loss.extend(common.frontmatter_loss(problem))
        loss.extend(common.directive_loss(lines))
        head = common.parse_header(lines)
        body = [ln.split("%%", 1)[0].strip() for ln in lines]
        body = [ln for ln in body if ln]
        if not body or body[0] not in ("stateDiagram-v2", "stateDiagram"):
            return OperationResult.failed("import", self.id, "not a Mermaid state diagram")
        parsed = parse_state_lines(body[1:], src.name, loss, result)
        if not parsed.states:
            return OperationResult.failed(
                "import", self.id, "state diagram declares no states", result.diagnostics
            )
        graph = parsed.build(
            head, meta.get("title") or f"{src.name} (state diagram)", Origin(self.id, src.hash)
        )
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


def parse_state_lines(
    lines: list[str], file: str, loss: LossReport, result: OperationResult
) -> Statechart:
    """Composite states (``state X {``) and their ``--`` regions nest (cir.statechart)."""
    parsed = Statechart()
    in_note = False
    blocks: list[bool] = []  # open braces: True for a composite state, False when flattened
    for number, line in enumerate(lines, start=2):
        if in_note:
            in_note = line != "end note"
            continue
        if line.startswith("note ") and ":" not in line:
            in_note = True
            loss.add(LossItem("LOSS-MMD-STYLE", LossSeverity.INFO, f"line {number}: note"))
            continue
        if _CLASS.search(line):
            loss.add(LossItem("LOSS-MMD-STYLE", LossSeverity.INFO, f"line {number}: :::"))
            line = _CLASS.sub("", line).strip()
        stereotype = _STEREOTYPE.match(line)
        if stereotype:
            parsed.state(stereotype.group("id"))
            loss.add(
                LossItem(
                    "LOSS-MMD-PSEUDOSTATE",
                    LossSeverity.WARN,
                    f"line {number}: {line[6:].strip()} read as an ordinary state",
                )
            )
            continue
        composite = _COMPOSITE.match(line)
        if composite:
            parsed.open(composite.group("id"))
            if composite.group("desc"):
                parsed.describe(composite.group("id"), composite.group("desc"))
            blocks.append(True)
            continue
        if line.startswith("state ") and line.endswith("{"):
            loss.add(LossItem("LOSS-MMD-COMPOSITE", LossSeverity.WARN, f"line {number}: flattened"))
            blocks.append(False)
            continue
        if line == "}" and blocks and blocks.pop():
            parsed.close()
            continue
        if line == "--" and blocks and blocks[-1] and parsed.split():
            continue
        if line in ("}", "--") or line.startswith(("note", "direction", "classDef", "class ")):
            concurrency = line == "--"
            loss.add(
                LossItem(
                    "LOSS-MMD-CONCURRENCY" if concurrency else "LOSS-MMD-STYLE",
                    LossSeverity.WARN if concurrency else LossSeverity.INFO,
                    f"line {number}: {line[:40]}",
                )
            )
            continue
        alias = _STATE_ALIAS.match(line)
        if alias:
            parsed.descriptions[parsed.state(alias.group("id"))] = alias.group("desc")
            continue
        match = _TRANSITION.match(line)
        if match:
            parsed.transition(
                match.group("a"), match.group("b"), (match.group("label") or "").strip()
            )
            continue
        described = _STATE_DESC.match(line)
        if described:
            parsed.describe(described.group("id"), described.group("desc"))
            continue
        result.diagnostics.append(
            error("GC-MMD-020", f"cannot parse {line!r}", span=Span(file=file, line=number))
        )
    return parsed
