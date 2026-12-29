"""``sysml.v2.text``: SysML v2 textual notation, import of state machines and structure, export
of a factor's transition support with belief annotations.

Import reads the subset of :mod:`connectors.sysml.text` and maps it through
:func:`connectors.sysml.model.to_cir` (statechart service for the selected
state machine, parts as agents, attributes as observations, connections as
edges). Export writes one categorical hidden-state factor as a ``state def``:
its values as states, every nonzero ``B[next, previous, action]`` as
``transition first P accept A then N;`` (the actions declared as ``attribute
def`` signals, in action order), the support of ``D`` as ``entry; then S;``,
terminal states as ``then done``, and a belief over the states (``beliefs``
option, else ``D``) as ``@Belief { probabilities = (...); }`` metadata, which
this reader reads back into ``metadata.sysml.beliefs``. Round trips compare the
transition view (L1: sizes and supports, as for the other state notations).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.graph import CIRGraph, EdgeKind, Origin
from gnn_connector.cir.statechart import action_ids, state_ids, view_loss
from gnn_connector.cir.validate import UNSPECIFIED, validate
from gnn_connector.cir.views import SelectionError, TransitionView, select_factor, transition_view
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sysml.model import to_cir
from gnn_connector.connectors.sysml.text import SysmlError, belief_vector, read_text
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/x-sysml"
_BASIC = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Reserved words of the SysML v2 and KerML grammars (quoted string literals of the KEBNF).
KEYWORDS = frozenset(
    {
        "about", "abstract", "accept", "action", "actor", "after", "alias", "all", "allocate",
        "allocation", "analysis", "and", "as", "assert", "assign", "assoc", "assume", "assumption",
        "at", "attribute", "behavior", "bind", "binding", "bool", "by", "calc", "case", "chains",
        "class", "classifier", "comment", "composite", "concern", "conjugate", "conjugates",
        "conjugation", "connect", "connection", "connector", "const", "constant", "constraint",
        "crosses", "datatype", "decide", "def", "default", "defined", "dependency", "derived",
        "differences", "disjoining", "disjoint", "do", "doc", "done", "effect", "else", "end",
        "entry", "enum", "event", "exhibit", "exit", "expose", "expr", "false", "feature",
        "featured", "featuring", "filter", "first", "flow", "for", "fork", "frame", "from",
        "function", "guard", "hastype", "if", "implies", "import", "in", "include", "individual",
        "inout", "interaction", "interface", "intersects", "inv", "inverse", "inverting", "istype",
        "item", "join", "language", "library", "locale", "loop", "member", "merge", "message",
        "meta", "metaclass", "metadata", "multiplicity", "namespace", "new", "nonunique", "not",
        "null", "objective", "occurrence", "of", "or", "ordered", "out", "package", "parallel",
        "part", "perform", "port", "portion", "predicate", "private", "protected", "public",
        "redefines", "redefinition", "ref", "references", "render", "rendering", "rep", "require",
        "requirement", "return", "satisfy", "send", "snapshot", "specialization", "specializes",
        "stakeholder", "standard", "state", "step", "struct", "subclassifier", "subject", "subset",
        "subsets", "subtype", "succession", "terminate", "then", "timeslice", "to", "transition",
        "trigger", "true", "type", "typed", "typing", "unions", "until", "use", "var", "variant",
        "variation", "verification", "verify", "via", "view", "viewpoint", "when", "while", "xor",
    }
)  # fmt: skip


def name(text: str) -> str:
    """A SysML name: basic when possible, else an unrestricted ``'...'`` name."""
    if _BASIC.match(text) and text not in KEYWORDS:
        return text
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _view_and_prior(
    graph: CIRGraph, factor: str | None = None
) -> tuple[TransitionView, list[float] | None]:
    # Entry states and the annotation must use the same D, even when the
    # annotation is overridden by a posterior. Check the edges, not just names.
    state, _, prior = select_factor(graph, factor)
    inputs = {e.source for e in graph.in_edges(state.id, EdgeKind.DEPENDS_ON)}
    inputs.update(
        e.target for e in graph.out_edges(state.id, EdgeKind.DEPENDS_ON) if not e.get("directed")
    )
    for node in graph.distributions():
        if (
            node.id in inputs
            and node.get("family") == "D"
            and node is not prior
            and node.get("values") not in (None, UNSPECIFIED)
        ):
            raise ValueError(f"wired prior {node.id} does not match the D for {state.get('name')}")
    probabilities = None
    if prior is not None and prior.get("values") not in (None, UNSPECIFIED):
        probabilities = belief_vector(
            prior.get("values"), state.get("domain")["size"], f"prior {prior.get('name')}"
        )
    return transition_view(graph, factor), probabilities


class SysmlTextConnector(Connector):
    """Import and export of the SysML v2 textual notation (``sysml.v2.text.yaml``)."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            text = src.text()
            model = read_text(text, src.name)
        except SysmlError as exc:
            span = Span(src.name, line=exc.line)
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=span)]
            )
        except ValueError as exc:  # not UTF-8
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SYSML-001", str(exc))]
            )
        if not model.parts and not any(m.root.children for m in model.machines):
            return OperationResult.unsupported(
                "import", self.id, "no part or state machine with states"
            )
        try:
            graph, items, data = to_cir(
                model, Origin(self.id, src.hash), self.id, params.get("state_machine")
            )
        except KeyError as exc:
            message = str(exc.args[0])
            return OperationResult.failed(
                "import", self.id, message, [error("GC-SYSML-003", message)]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"), items)
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], cir=graph, loss=loss, data=data
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            view, prior = _view_and_prior(cir, params.get("factor"))
            beliefs, source = self._beliefs(prior, view, params)
        except SelectionError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        except (TypeError, ValueError, OverflowError) as exc:
            return OperationResult.failed(
                "export", self.id, str(exc), [error("GC-SYSML-004", str(exc))]
            )
        loss = view_loss(cir, view, self.id)
        ids, actions = state_ids(view), action_ids(view)
        # The reader interprets these state names as syntax even when quoted.
        ids = [f"S{i}" if s in {"done", "def", "parallel"} else s for i, s in enumerate(ids)]
        if len(set(ids)) != len(ids):
            ids = [f"S{i}" for i in range(view.n_states)]
        title = str(cir.metadata.get("model_name") or "GNN model")
        lines = [
            f"package {name(title)} {{",
            f"    doc /* Exported by gnn-connector {self.id} from CIR {cir.graph_id}: the "
            f"transition support of hidden-state factor {view.factor} (actions are accepted "
            "signals) and a belief over its states as Belief metadata. */",
            "",
        ]
        lines += [f"    attribute def {name(a)};" for a in actions]
        lines += [
            "",
            "    metadata def Belief {",
            "        attribute probabilities : ScalarValues::Real[*];",
            "        attribute source : ScalarValues::String;",
            "    }",
            "",
            f"    state def {name(view.factor)} {{",
        ]
        if beliefs is not None:
            values = ", ".join(repr(p) for p in beliefs)
            lines.append(f'        @Belief {{ probabilities = ({values}); source = "{source}"; }}')
        lines += [f"        entry; then {name(ids[i])};" for i in view.initial or []]
        labels = view.state_labels
        for index, ident in enumerate(ids):
            label = labels[index] if labels else None
            if label is not None and label != ident:
                comment = label.replace("*/", "* /")
                lines.append(f"        state {name(ident)} {{ doc /* {comment} */ }}")
            else:
                lines.append(f"        state {name(ident)};")
        lines += [
            f"        transition first {name(ids[j])} accept {name(actions[a])} "
            f"then {name(ids[i])};"
            for j, i, a in view.transitions
        ]
        lines += [f"        transition first {name(ids[i])} then done;" for i in view.terminal]
        lines += ["    }", "}", ""]
        if beliefs is None:
            loss.add(
                LossItem(
                    "LOSS-SYSML-NO-BELIEF",
                    LossSeverity.INFO,
                    "no belief given and no prior D values: no Belief annotation written",
                    scope=view.factor,
                )
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.sysml", MEDIA_TYPE, "\n".join(lines))],
            data={"factor": view.factor, "states": view.n_states, "actions": view.n_actions},
        ).settle()

    def _beliefs(
        self, prior: list[float] | None, view: TransitionView, params: dict[str, Any]
    ) -> tuple[list[float] | None, str]:
        given = params.get("beliefs")
        if given is None:
            given = {}
        if not isinstance(given, Mapping):
            raise ValueError("beliefs must map factors to probability vectors")
        if view.factor in given:
            posterior = belief_vector(
                given[view.factor], view.n_states, f"beliefs for {view.factor}"
            )
            return posterior, "posterior (beliefs option)"
        return prior, f"prior {view.d_name}" if prior is not None else ""

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            view, _ = _view_and_prior(graph)
            return view.comparable()
        except (TypeError, ValueError, OverflowError) as exc:
            return {"error": str(exc)}
