""":class:`gnn_connector.cir.chartview.ChartView` -> SCXML 1.0 (core module only).

The top factor's states are top-level states; a state with one child region
is a compound ``<state>`` whose ``initial`` names the region's initial state,
a state with several regions a ``<parallel>`` with one wrapping ``<state>``
per region. Every nonzero transition entry while the parent is active becomes
a ``<transition event=... target=...>``, except a stay that is a state's only
outcome under an action, which SCXML expresses by having no transition (the
event is discarded). A terminal state without transitions is a ``<final>``.

What SCXML cannot express goes into ``gnn-connector`` extension attributes,
which SCXML processors ignore (the schema allows attributes of other
namespaces): several or no initial states (``gc:initial``, while ``initial``
names the first one), a terminal state with transitions (``gc:terminal``),
the alternatives of a nondeterministic transition (``gc:branch``; an SCXML
processor takes the first, by document order) and labels that are not XML
names (``gc:label``). No datamodel and no executable content are written.
"""

from __future__ import annotations

import re
from xml.etree.ElementTree import Element, SubElement, indent, register_namespace, tostring

from gnn_connector.cir.chartview import ChartView, region_names, state_names
from gnn_connector.connectors.scxml.parse import GC_NS, SCXML_NS

register_namespace("", SCXML_NS)
register_namespace("gc", GC_NS)
_NMTOKEN = re.compile(r"[^\w.:-]+")


def _q(name: str) -> str:
    return f"{{{SCXML_NS}}}{name}"


def _gc(name: str) -> str:
    return f"{{{GC_NS}}}{name}"


class _Writer:
    def __init__(self, view: ChartView) -> None:
        self.view = view
        self.ids = state_names(view)
        self.wrappers = region_names(view, self.ids)
        self.events = view.event_names()

    def initial(self, element: Element, region: int, top: bool) -> None:
        view = self.view.regions[region]
        ids = self.ids[region]
        support = view.initial
        if support is None:
            if top:
                element.set(_gc("initial"), "")
            return
        if support:
            element.set("initial", ids[support[0]])
        if len(support) != 1:
            element.set(_gc("initial"), " ".join(ids[i] for i in support))

    def region(self, parent: Element, region: int) -> None:
        view = self.view.regions[region]
        ids = self.ids[region]
        targets = view.targets()
        for state, label in enumerate(view.labels):
            children = self.view.children(region, state)
            moves = [
                (a, nexts)
                for (j, a), nexts in sorted(targets.items(), key=lambda kv: (kv[0][1], kv[0][0]))
                if j == state and nexts != [state]
            ]
            terminal = state in view.terminal
            if len(children) > 1:
                element = SubElement(parent, _q("parallel"), {"id": ids[state]})
            elif terminal and not moves and not children:
                element = SubElement(parent, _q("final"), {"id": ids[state]})
            else:
                element = SubElement(parent, _q("state"), {"id": ids[state]})
                if terminal:
                    element.set(_gc("terminal"), "true")
            if label != ids[state]:
                element.set(_gc("label"), label)
            if len(children) == 1:
                self.initial(element, children[0], False)
            for action, nexts in moves:
                event = self.events[action]
                for number, nxt in enumerate(nexts, start=1):
                    attrs = {"event": event}
                    if nxt != state:
                        attrs["target"] = ids[nxt]
                    if len(nexts) > 1:
                        attrs[_gc("branch")] = f"{number}/{len(nexts)}"
                    SubElement(element, _q("transition"), attrs)
            if len(children) == 1:
                self.region(element, children[0])
            for child in children if len(children) > 1 else []:
                wrapper = SubElement(element, _q("state"), {"id": self.wrappers[child]})
                self.initial(wrapper, child, False)
                self.region(wrapper, child)


def write_scxml(view: ChartView, title: str | None, header: dict[str, str]) -> str:
    root = Element(_q("scxml"), {"version": "1.0"})
    name = _NMTOKEN.sub("_", title or "").strip("_")
    if name:
        root.set("name", name)
    writer = _Writer(view)
    writer.initial(root, 0, True)
    SubElement(root, _gc("cir"), header)
    writer.region(root, 0)
    indent(root)
    return tostring(root, encoding="unicode", xml_declaration=True) + "\n"
