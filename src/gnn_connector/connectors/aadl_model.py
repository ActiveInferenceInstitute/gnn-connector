"""``aadl.model``: AADL (SAE AS5506) component modes as discrete models (import; SPEC 23.6).

Reads AADL textual packages (the grammar of OSATE's ``Aadl2.xtext``) far enough
to find component types and implementations, their ``features``,
``subcomponents`` and ``modes`` sections, and nothing further: every other
section (prototypes, flows, connections, properties, calls) is skipped token by
token and reported, and annex text (``{** ... **}``) is never interpreted.

The selected component's modes become the hidden-state factor of a
statechart (:mod:`gnn_connector.cir.statechart`):

* ``m: initial mode;`` and ``m: mode;`` are states; the initial mode is ``D``;
* ``[t:] a -[ p, q ]-> b;`` is a transition under each trigger (a port
  ``p``, ``sub.p``, ``self.e`` or ``processor.p``), the triggers being the
  action values;
* an implementation has the modes of its type and its own;
* subcomponents become ``Agent`` nodes contained in the component's agent, with
  their category, classifier and ``in modes`` clause as attributes (the
  component hierarchy); their own modes are not modeled
  (``LOSS-AADL-SUBCOMPONENT-MODES``: import them with ``component``).

AADL keywords and identifiers are case-insensitive; labels keep the case of
their declaration.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.chartview import projection
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.statechart import Statechart
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

MAX_TOKENS = 2_000_000  # GC-PRF-001
MAX_MODES = 2_000
CATEGORIES = (
    "thread group",
    "subprogram group",
    "virtual processor",
    "virtual bus",
    "system",
    "process",
    "thread",
    "subprogram",
    "data",
    "processor",
    "memory",
    "bus",
    "device",
    "abstract",
)
SECTIONS = {
    "prototypes",
    "features",
    "flows",
    "modes",
    "properties",
    "subcomponents",
    "connections",
    "calls",
    "annex",
    "requires",
    "internal",
    "processor",
}
_TOKEN = re.compile(
    r"""(?P<annex>\{\*\*.*?\*\*\})
      |(?P<comment>--[^\n]*)
      |(?P<string>"(?:[^"\\]|\\.)*")
      |(?P<arrow>-\[|\]->|=>|\+=>|::)
      |(?P<word>[A-Za-z_][A-Za-z0-9_]*)
      |(?P<number>[0-9][0-9_.]*(?:[eE][+-]?[0-9]+)?)
      |(?P<space>\s+)
      |(?P<punct>[^\sA-Za-z0-9_])""",
    re.VERBOSE | re.DOTALL,
)


class AadlError(ValueError):
    pass


@dataclass
class Tok:
    kind: str
    text: str
    line: int

    @property
    def low(self) -> str:
        return self.text.lower()


def tokenize(text: str) -> tuple[list[Tok], int]:
    """Tokens without comments; annex texts become single ``annex`` tokens. Returns (tokens,
    number of annex texts)."""
    tokens: list[Tok] = []
    line, annexes, position = 1, 0, 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:  # pragma: no cover - the punct branch matches any character
            raise AadlError(f"line {line}: cannot read {text[position]!r}")
        kind = str(match.lastgroup)
        value = match.group()
        if kind == "annex":
            annexes += 1
        if kind not in ("comment", "space"):
            tokens.append(Tok(kind, value, line))
            if len(tokens) > MAX_TOKENS:
                raise AadlError(f"more than {MAX_TOKENS} tokens (GC-PRF-001)")
        line += value.count("\n")
        position = match.end()
    if text.count("{**") != annexes:
        raise AadlError("an annex text {** is not closed by **}")
    return tokens, annexes


@dataclass
class ModeDecl:
    name: str
    initial: bool
    line: int


@dataclass
class TransitionDecl:
    name: str | None
    source: str
    triggers: list[str]
    target: str
    line: int


@dataclass
class SubcomponentDecl:
    name: str
    category: str
    classifier: str | None
    in_modes: list[str]


@dataclass
class Classifier:
    category: str
    name: str  # Type, or Type.impl
    implementation: bool
    line: int
    modes: list[ModeDecl] = field(default_factory=list)
    transitions: list[TransitionDecl] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    subcomponents: list[SubcomponentDecl] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)  # section -> count
    requires_modes: bool = False
    extends: str | None = None


@dataclass
class Package:
    name: str
    classifiers: list[Classifier]
    annexes: int
    imports: list[str]


class _Parser:
    def __init__(self, tokens: list[Tok]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self, offset: int = 0) -> Tok | None:
        index = self.i + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def next(self) -> Tok:
        token = self.peek()
        if token is None:
            raise AadlError("unexpected end of the package")
        self.i += 1
        return token

    def expect(self, text: str) -> Tok:
        token = self.next()
        if token.low != text:
            raise AadlError(f"line {token.line}: expected {text!r}, found {token.text!r}")
        return token

    def at(self, *words: str) -> bool:
        return all((t := self.peek(k)) is not None and t.low == w for k, w in enumerate(words))

    def qualified(self) -> str:
        """``A::B::C`` or ``T.impl`` names."""
        parts = [self.next().text]
        while self.peek() is not None and self.peek().text in ("::", "."):  # type: ignore[union-attr]
            parts.append(self.next().text)
            parts.append(self.next().text)
        return "".join(parts)

    # -- package -------------------------------------------------------------
    def package(self, annexes: int) -> Package:
        self.expect("package")
        name = self.qualified()
        imports: list[str] = []
        classifiers: list[Classifier] = []
        while not self.at("end"):
            token = self.peek()
            if token is None:
                raise AadlError(f"package {name} has no 'end {name};'")
            if token.low in ("public", "private"):
                self.next()
            elif token.low == "with":
                self.next()
                while not self.at(";"):
                    imports.append(self.qualified())
                    if self.at(","):
                        self.next()
                self.expect(";")
            elif self.at("properties"):
                self._skip_until_end_of_package()
                break
            else:
                category = self._category()
                if category is None:
                    raise AadlError(f"line {token.line}: unexpected {token.text!r}")
                classifiers.append(self._classifier(category))
        self.expect("end")
        self.qualified()
        self.expect(";")
        return Package(name, classifiers, annexes, imports)

    def _skip_until_end_of_package(self) -> None:
        while self.peek() is not None and not self.at("end"):
            self.next()

    def _category(self) -> str | None:
        for category in CATEGORIES:
            words = category.split()
            if self.at(*words):
                for _ in words:
                    self.next()
                return category
        if self.at("feature", "group"):
            self.next()
            self.next()
            return "feature group"
        return None

    # -- classifiers -----------------------------------------------------------
    def _classifier(self, category: str) -> Classifier:
        implementation = False
        if self.at("implementation"):
            self.next()
            implementation = True
        start = self.next()
        name = start.text
        if implementation:
            self.expect(".")
            name += "." + self.next().text
        classifier = Classifier(category, name, implementation, start.line)
        if self.at("extends"):
            self.next()
            classifier.extends = self.qualified()
        while not self.at("end"):
            token = self.peek()
            if token is None:
                raise AadlError(f"{name}: no 'end {name};'")
            section = token.low
            if section == "modes":
                self.next()
                self._modes(classifier)
            elif section == "requires" and self.at("requires", "modes"):
                self.next()
                self.next()
                classifier.requires_modes = True
                self._modes(classifier)
            elif section == "features":
                self.next()
                self._features(classifier)
            elif section == "subcomponents":
                self.next()
                self._subcomponents(classifier)
            elif token.kind == "annex" or section == "annex":
                self._skip_statement(classifier, "annex")
            else:
                self.next()
                self._skip_section(classifier, section)
        self.expect("end")
        self.qualified()
        self.expect(";")
        return classifier

    def _section_ends(self) -> bool:
        token = self.peek()
        return (
            token is None
            or token.low == "end"
            or (
                token.low in SECTIONS and (self.peek(1) is None or self.peek(1).text != ":")  # type: ignore[union-attr]
            )
        )

    def _skip_section(self, classifier: Classifier, section: str) -> None:
        count = 0
        while not self._section_ends():
            self._skip_statement(classifier, None)
            count += 1
        if count:
            classifier.skipped[section] = classifier.skipped.get(section, 0) + count

    def _skip_statement(self, classifier: Classifier, section: str | None) -> None:
        depth = 0
        while True:
            token = self.next()
            if token.text in ("{", "("):
                depth += 1
            elif token.text in ("}", ")"):
                depth -= 1
            elif token.text == ";" and depth <= 0:
                break
        if section:
            classifier.skipped[section] = classifier.skipped.get(section, 0) + 1

    def _none(self) -> bool:
        if self.at("none", ";"):
            self.next()
            self.next()
            return True
        return False

    def _features(self, classifier: Classifier) -> None:
        if self._none():
            return
        while not self._section_ends():
            name = self.next().text
            classifier.features.append(name)
            self._skip_statement(classifier, None)

    def _subcomponents(self, classifier: Classifier) -> None:
        if self._none():
            return
        while not self._section_ends():
            name = self.next().text
            self.expect(":")
            category = self._category()
            if category is None:
                token = self.peek()
                raise AadlError(
                    f"line {token.line if token else '?'}: subcomponent {name} category"
                )
            reference = None
            if not self.at(";") and not self.at("in") and not self.at("{"):
                reference = self.qualified()
            in_modes: list[str] = []
            depth = 0
            while True:
                token = self.next()
                if token.low == "in" and self.at("modes") and depth == 0:
                    self.next()
                    self.expect("(")
                    while not self.at(")"):
                        word = self.next()
                        if word.kind == "word":
                            in_modes.append(word.text)
                    self.expect(")")
                    continue
                if token.text in ("{", "("):
                    depth += 1
                elif token.text in ("}", ")"):
                    depth -= 1
                elif token.text == ";" and depth <= 0:
                    break
            classifier.subcomponents.append(SubcomponentDecl(name, category, reference, in_modes))

    def _modes(self, classifier: Classifier) -> None:
        if self._none():
            return
        while not self._section_ends():
            first = self.next()
            if self.at(":") and (self.at(":", "initial", "mode") or self.at(":", "mode")):
                self.next()
                initial = False
                if self.at("initial"):
                    self.next()
                    initial = True
                self.expect("mode")
                if self.at("{"):
                    self._skip_statement(classifier, "mode properties")
                else:
                    self.expect(";")
                classifier.modes.append(ModeDecl(first.text, initial, first.line))
                if len(classifier.modes) > MAX_MODES:
                    raise AadlError(f"more than {MAX_MODES} modes (GC-PRF-001)")
                continue
            name = None
            source = first
            if self.at(":"):
                self.next()
                name, source = first.text, self.next()
            self.expect("-[")
            triggers = []
            while True:
                parts = [self.next().text]
                while self.at("."):
                    self.next()
                    parts.append(self.next().text)
                triggers.append(".".join(parts))
                if self.at(","):
                    self.next()
                    continue
                break
            self.expect("]->")
            target = self.next()
            if self.at("{"):
                self._skip_statement(classifier, "transition properties")
            else:
                self.expect(";")
            classifier.transitions.append(
                TransitionDecl(name, source.text, triggers, target.text, source.line)
            )


def parse_aadl(text: str) -> Package:
    tokens, annexes = tokenize(text)
    return _Parser(tokens).package(annexes)


class AadlModelConnector(Connector):
    """Implements the directions declared in ``aadl.model.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params: dict[str, Any] = dict(opts.params) if opts else {}
        try:
            package = parse_aadl(src.text())
        except (AadlError, ValueError) as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-AADL-001", str(exc), span=Span(src.name))]
            )
        by_name = {c.name.lower(): c for c in package.classifiers}
        chosen = self._choose(package, by_name, params.get("component"))
        if isinstance(chosen, OperationResult):
            return chosen
        classifier, type_ = chosen
        modes = [*(type_.modes if type_ else []), *classifier.modes]
        transitions = [*(type_.transitions if type_ else []), *classifier.transitions]
        if not modes:
            return OperationResult.unsupported(
                "import", self.id, f"{classifier.name} declares no modes (nothing to model)"
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        chart = Statechart()
        known = {m.name.lower(): m.name for m in modes}
        for mode in modes:
            chart.state(mode.name)
        starts = [m.name for m in modes if m.initial]
        if len(starts) != 1:
            result.diagnostics.append(
                error("GC-AADL-003", f"{classifier.name}: {len(starts)} initial modes (one needed)")
            )
        for start in starts:
            chart.transition("[*]", start, "")
        for t in transitions:
            source, target = known.get(t.source.lower()), known.get(t.target.lower())
            if source is None or target is None:
                result.diagnostics.append(
                    error(
                        "GC-AADL-004",
                        f"line {t.line}: transition {t.source} -> {t.target} "
                        "names an undeclared mode",
                        span=Span(src.name, line=t.line),
                    )
                )
                continue
            for trigger in t.triggers:
                chart.transition(source, target, f"a={trigger}")
        if any(d.severity.value == "error" for d in result.diagnostics):
            result.outcome = Outcome.FAILED
            result.reasons.append("the mode state machine is not well formed")
            return result
        graph = chart.build({}, f"{package.name}::{classifier.name}", Origin(self.id, src.hash))
        self._hierarchy(graph, package, classifier, Origin(self.id, src.hash, "hierarchy"))
        graph.metadata["aadl"] = {
            "package": package.name,
            "component": classifier.name,
            "category": classifier.category,
            "features": [*(type_.features if type_ else []), *classifier.features],
            "requires_modes": bool((type_ and type_.requires_modes) or classifier.requires_modes),
        }
        loss.extend(self._loss(package, classifier, type_, by_name))
        loss.extend(chart.loss)
        result.data["aadl"] = {
            "component": classifier.name,
            "modes": len(modes),
            "transitions": len(transitions),
            "classifiers": [c.name for c in package.classifiers],
        }
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def _choose(
        self, package: Package, by_name: dict[str, Classifier], wanted: str | None
    ) -> tuple[Classifier, Classifier | None] | OperationResult:
        def type_of(classifier: Classifier) -> Classifier | None:
            if not classifier.implementation:
                return None
            return by_name.get(classifier.name.split(".", 1)[0].lower())

        if wanted is not None:
            found = by_name.get(wanted.lower())
            if found is None:
                return OperationResult.failed(
                    "import", self.id, f"no component {wanted!r} in package {package.name}"
                )
            return found, type_of(found)

        def rank(item: tuple[int, Classifier]) -> tuple[bool, bool, int]:
            index, candidate = item
            parent = type_of(candidate)
            moving = bool(candidate.transitions or (parent and parent.transitions))
            return (not moving, not candidate.implementation, index)

        for _, candidate in sorted(enumerate(package.classifiers), key=rank):
            parent = type_of(candidate)
            if candidate.modes or (parent is not None and parent.modes):
                return candidate, parent
        return OperationResult.unsupported(
            "import", self.id, f"no component of package {package.name} declares modes"
        )

    @staticmethod
    def _hierarchy(
        graph: CIRGraph, package: Package, classifier: Classifier, origin: Origin
    ) -> None:
        root = f"agent:{classifier.name}"
        graph.add_node(
            Node(
                root,
                NodeKind.AGENT,
                origin,
                {"name": classifier.name, "category": classifier.category, "variant": "aadl"},
            )
        )
        for sub in classifier.subcomponents:
            node = f"agent:{classifier.name}.{sub.name}"
            graph.add_node(
                Node(
                    node,
                    NodeKind.AGENT,
                    origin,
                    {
                        "name": sub.name,
                        "category": sub.category,
                        "variant": "aadl",
                        **({"classifier": sub.classifier} if sub.classifier else {}),
                        **({"in_modes": sub.in_modes} if sub.in_modes else {}),
                    },
                )
            )
            graph.add_edge(Edge(root, node, EdgeKind.CONTAINS, origin))

    def _loss(
        self,
        package: Package,
        classifier: Classifier,
        type_: Classifier | None,
        by_name: dict[str, Classifier],
    ) -> list[LossItem]:
        items: list[LossItem] = []
        skipped: dict[str, int] = {}
        for owner in (type_, classifier):
            for section, count in (owner.skipped if owner else {}).items():
                skipped[section] = skipped.get(section, 0) + count
        for section, count in sorted(skipped.items()):
            code = "LOSS-AADL-ANNEX" if section == "annex" else "LOSS-AADL-SECTION"
            items.append(
                LossItem(code, LossSeverity.INFO, f"{count} {section} item(s) of {classifier.name}")
            )
        if package.annexes and "annex" not in skipped:
            items.append(
                LossItem(
                    "LOSS-AADL-ANNEX",
                    LossSeverity.INFO,
                    f"{package.annexes} annex text(s) in the package, never interpreted",
                )
            )
        moded = [
            s.name
            for s in classifier.subcomponents
            if s.classifier is not None
            and (
                (sub := by_name.get(s.classifier.split("::")[-1].lower())) is not None
                and (sub.modes or (by_name.get(sub.name.split(".")[0].lower()) or sub).modes)
            )
        ]
        if moded:
            items.append(
                LossItem(
                    "LOSS-AADL-SUBCOMPONENT-MODES",
                    LossSeverity.WARN,
                    f"modes of subcomponent(s) {', '.join(moded)} not modeled; import each with "
                    "component=<classifier>",
                    scope=classifier.name,
                )
            )
        if any(s.in_modes for s in classifier.subcomponents):
            items.append(
                LossItem(
                    "LOSS-AADL-IN-MODES",
                    LossSeverity.INFO,
                    "subcomponent 'in modes' clauses kept as agent attributes, not as gating",
                )
            )
        if classifier.extends or (type_ is not None and type_.extends):
            items.append(
                LossItem(
                    "LOSS-AADL-EXTENDS",
                    LossSeverity.WARN,
                    "extended classifiers are not resolved; inherited modes are missing",
                )
            )
        others = [c.name for c in package.classifiers if c is not classifier and c is not type_]
        if others:
            items.append(
                LossItem(
                    "LOSS-AADL-CLASSIFIERS",
                    LossSeverity.INFO,
                    f"{len(others)} other classifier(s) not imported: {', '.join(others[:20])}",
                )
            )
        return items

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return projection(graph)
