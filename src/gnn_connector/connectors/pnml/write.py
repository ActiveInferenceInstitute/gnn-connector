""":class:`PnmlNet` -> PNML XML (ISO/IEC 15909-2, 2009 grammar, place/transition net).

One page, labels as ``<name><text>``, initial markings and arc inscriptions
only where they differ from the defaults (0 tokens, weight 1). A silent
transition whose name does not read as silent carries ProM's
``$invisible$`` marker, which the reader understands. The ``gnn-connector``
header goes into a net-level ``<toolspecific tool="gnn-connector">``.
"""

from __future__ import annotations

from xml.etree.ElementTree import Element, SubElement, indent, tostring

from gnn_connector.cir import sidecar
from gnn_connector.connectors.pnml.net import PTNET, PnmlNet, is_silent_name

PNML_NS = "http://www.pnml.org/version-2009/grammar/pnml"


def _label(parent: Element, tag: str, text: str) -> None:
    SubElement(SubElement(parent, tag), "text").text = text


def write_pnml(net: PnmlNet, header: str | None = None) -> str:
    root = Element("pnml", {"xmlns": PNML_NS})
    element = SubElement(root, "net", {"id": net.id, "type": net.type or PTNET})
    if net.name:
        _label(element, "name", net.name)
    if header:
        tool = SubElement(
            element, "toolspecific", {"tool": sidecar.HEADER_TAG, "version": sidecar.HEADER_VERSION}
        )
        tool.text = header
    used = {net.id, *(p.id for p in net.places), *(t.id for t in net.transitions)}
    page_id = f"{net.id}_page"
    while page_id in used or page_id in {a.id for a in net.arcs}:
        page_id = "_" + page_id
    page = SubElement(element, "page", {"id": page_id})
    for place in net.places:
        node = SubElement(page, "place", {"id": place.id})
        if place.name is not None:
            _label(node, "name", place.name)
        if place.initial:
            _label(node, "initialMarking", str(place.initial))
    for transition in net.transitions:
        node = SubElement(page, "transition", {"id": transition.id})
        if transition.name is not None:
            _label(node, "name", transition.name)
        if transition.silent and not is_silent_name(transition.name):
            SubElement(node, "toolspecific", {"tool": "ProM", "version": "6.4"}).set(
                "activity", "$invisible$"
            )
    for arc in net.arcs:
        node = SubElement(page, "arc", {"id": arc.id, "source": arc.source, "target": arc.target})
        if arc.weight != 1:
            _label(node, "inscription", str(arc.weight))
    indent(root)
    return tostring(root, encoding="unicode", xml_declaration=True) + "\n"
