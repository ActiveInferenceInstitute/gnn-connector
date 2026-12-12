"""PNML XML -> :class:`PnmlNet` (ISO/IEC 15909-2, place/transition nets).

XML is parsed with ``defusedxml`` with DTDs, entities and external references
forbidden (GC-SAF-010), exactly like BPMN: XXE and entity-expansion inputs are
refused, not sanitized. Pages are flattened (reference places and transitions
resolve to their targets); layout, other tools' ``toolspecific`` content and
unknown elements are dropped and reported. The ``gnn-connector`` header lives
in a net-level ``<toolspecific tool="gnn-connector">``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir import sidecar
from gnn_connector.connectors.pnml.net import PTNET, Arc, Place, PnmlNet, Transition, is_silent_name
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.loss import LossItem, LossSeverity

MAX_ELEMENTS = 100_000  # GC-PRF-001
PROM_INVISIBLE = "$invisible$"


class PnmlError(ValueError):
    pass


@dataclass
class ParsedPnml:
    net: PnmlNet
    header: sidecar.Header = field(default_factory=sidecar.Header)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    loss: list[LossItem] = field(default_factory=list)


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(element: Element, child: str) -> str | None:
    """``<child><text>...</text></child>`` (PNML's label convention)."""
    for node in element:
        if local(node.tag) == child:
            for inner in node:
                if local(inner.tag) == "text":
                    return (inner.text or "").strip()
            return None
    return None


class _Reader:
    def __init__(self, file: str) -> None:
        self.file = file
        self.out = ParsedPnml(PnmlNet())
        self.aliases: dict[str, str] = {}
        self.ids: set[str] = set()
        self.layout = False
        self.tools: set[str] = set()
        self.pages = 0

    def problem(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(error(code, message, span=Span(file=self.file, path=path)))

    def lose(self, code: str, severity: LossSeverity, detail: str, scope: str | None) -> None:
        self.out.loss.append(LossItem(code, severity, detail, scope=scope))

    def unmapped(self, tag: str, scope: str | None) -> None:
        self.lose("LOSS-PNML-UNMAPPED-ELEMENT", LossSeverity.INFO, f"{tag} not mapped", scope)

    def claim(self, ident: str | None, tag: str) -> str | None:
        if not ident:
            self.problem("GC-PNML-002", f"{tag} without an id")
            return None
        if ident in self.ids:
            self.problem("GC-PNML-002", f"duplicate id {ident!r}", ident)
            return None
        self.ids.add(ident)
        return ident

    def number(self, raw: str | None, owner: str, what: str, minimum: int) -> int | None:
        if raw is None:
            return None
        try:
            value = int(raw.strip())
        except ValueError:
            value = minimum - 1
        if value < minimum:
            self.problem("GC-PNML-003", f"{owner}: {what} {raw!r} is not an integer >= {minimum}")
            return None
        return value

    def extras(self, element: Element, owner: str, known: set[str]) -> tuple[bool, str | None]:
        """Report layout, other tools and unknown children; (ProM invisible, arc type)."""
        invisible, arc_type = False, None
        for child in element:
            tag = local(child.tag)
            if tag in known:
                continue
            if tag == "graphics":
                self.layout = True
            elif tag == "toolspecific":
                tool = str(child.get("tool"))
                if tool == "ProM" and child.get("activity") == PROM_INVISIBLE:
                    invisible = True
                elif tool != sidecar.HEADER_TAG:
                    self.tools.add(tool)
            elif tag == "type":  # non-standard arc types (inhibitor, reset, read)
                arc_type = child.get("value") or (child.text or "").strip()
            else:
                self.lose(
                    "LOSS-PNML-UNMAPPED-ELEMENT", LossSeverity.INFO, f"{tag} not mapped", owner
                )
        return invisible, arc_type

    def page(self, first: Element) -> None:
        pending = deque([first])  # nested pages, iteratively: deep nesting cannot overflow
        while pending:
            self.pages += 1
            self._page(pending.popleft(), pending)

    def _page(self, element: Element, pending: deque[Element]) -> None:
        for child in element:
            tag = local(child.tag)
            ident = child.get("id")
            if tag == "place":
                if self.claim(ident, tag) is None:
                    continue
                self.extras(child, str(ident), {"name", "initialMarking"})
                initial = self.number(
                    _text(child, "initialMarking"), str(ident), "initial marking", 0
                )
                self.out.net.places.append(Place(str(ident), _text(child, "name"), initial or 0))
            elif tag == "transition":
                if self.claim(ident, tag) is None:
                    continue
                invisible, _ = self.extras(child, str(ident), {"name"})
                name = _text(child, "name")
                silent = invisible or is_silent_name(name)
                self.out.net.transitions.append(Transition(str(ident), name, silent))
            elif tag == "arc":
                if self.claim(ident, tag) is None:
                    continue
                _, arc_type = self.extras(child, str(ident), {"inscription"})
                if arc_type not in (None, "normal"):
                    self.lose(
                        "LOSS-PNML-ARC-TYPE",
                        LossSeverity.ERROR,
                        f"{arc_type} arcs are not place/transition semantics",
                        str(ident),
                    )
                weight = self.number(_text(child, "inscription"), str(ident), "inscription", 1)
                self.out.net.arcs.append(
                    Arc(str(ident), str(child.get("source")), str(child.get("target")), weight or 1)
                )
            elif tag in ("referencePlace", "referenceTransition"):
                if self.claim(ident, tag) is not None and child.get("ref"):
                    self.aliases[str(ident)] = str(child.get("ref"))
            elif tag == "page":
                self.claim(ident, tag)
                pending.append(child)
            elif tag in ("graphics",):
                self.layout = True
            elif tag == "toolspecific":
                if child.get("tool") != sidecar.HEADER_TAG:
                    self.tools.add(str(child.get("tool")))
            elif tag != "name":
                self.lose(
                    "LOSS-PNML-UNMAPPED-ELEMENT", LossSeverity.INFO, f"{tag} not mapped", ident
                )

    def resolve(self, ident: str) -> str:
        seen = {ident}
        while ident in self.aliases:
            ident = self.aliases[ident]
            if ident in seen:
                self.problem("GC-PNML-004", f"reference cycle through {ident!r}", ident)
                return ident
            seen.add(ident)
        return ident

    def check_arcs(self) -> None:
        net = self.out.net
        places = {p.id for p in net.places}
        transitions = {t.id for t in net.transitions}
        kept = []
        for arc in net.arcs:
            arc.source, arc.target = self.resolve(arc.source), self.resolve(arc.target)
            ends = {arc.source, arc.target}
            if not ends <= places | transitions:
                missing = sorted(ends - places - transitions)
                self.problem("GC-PNML-004", f"arc {arc.id} references missing {missing}", arc.id)
                continue
            if (arc.source in places) == (arc.target in places):
                self.problem(
                    "GC-PNML-005", f"arc {arc.id} must join a place and a transition", arc.id
                )
                continue
            kept.append(arc)
        net.arcs = kept


def parse_pnml(data: bytes, file: str = "<pnml>") -> ParsedPnml:
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise PnmlError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise PnmlError(f"malformed XML: {exc}") from exc
    if local(root.tag) != "pnml":
        raise PnmlError("root element is not pnml")
    if sum(1 for _ in root.iter()) > MAX_ELEMENTS:
        raise PnmlError(f"more than {MAX_ELEMENTS} elements (GC-PRF-001)")
    nets = [child for child in root if local(child.tag) == "net"]
    if not nets:
        raise PnmlError("no net element")
    reader = _Reader(file)
    out = reader.out
    if len(nets) > 1:
        reader.lose(
            "LOSS-PNML-EXTRA-NETS",
            LossSeverity.WARN,
            f"{len(nets) - 1} further net(s) ignored",
            ",".join(str(n.get("id")) for n in nets[1:]),
        )
    element = nets[0]
    out.net.id = element.get("id") or "net1"
    reader.ids.add(out.net.id)
    out.net.name = _text(element, "name")
    out.net.type = element.get("type")
    if out.net.type != PTNET:
        reader.lose(
            "LOSS-PNML-NET-TYPE",
            LossSeverity.WARN,
            f"net type {out.net.type!r} read as a place/transition net",
            out.net.id,
        )
    for child in element:
        tag = local(child.tag)
        if tag == "page":
            reader.claim(child.get("id"), tag)
            reader.page(child)
        elif tag == "toolspecific" and child.get("tool") == sidecar.HEADER_TAG:
            out.header = sidecar.decode_header("".join(child.itertext()))
        elif tag == "toolspecific":
            reader.tools.add(str(child.get("tool")))
        elif tag == "graphics":
            reader.layout = True
        elif tag != "name":
            reader.unmapped(tag, None)
    reader.check_arcs()
    if reader.pages > 1 or reader.aliases:
        reader.lose(
            "LOSS-PNML-PAGES",
            LossSeverity.INFO,
            f"{reader.pages} page(s) and {len(reader.aliases)} reference node(s) flattened",
            None,
        )
    if reader.layout:
        reader.lose("LOSS-LAYOUT", LossSeverity.INFO, "graphics (layout) discarded", None)
    for tool in sorted(reader.tools):
        reader.lose(
            "LOSS-PNML-TOOLSPECIFIC", LossSeverity.INFO, f"{tool} tool-specific data dropped", None
        )
    return out
