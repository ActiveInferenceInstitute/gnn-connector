"""Safe XML reading shared by the XML connectors (GC-SAF-010, GC-PRF-001).

Every XML connector parses through :func:`parse`: ``defusedxml`` with DTDs,
entity declarations and external references forbidden, so XXE and
entity-expansion inputs are refused, not sanitized; documents with more than
``max_elements`` elements are refused too. Callers turn :class:`XmlError` into
a ``failed`` result with their own diagnostic code.
"""

from __future__ import annotations

from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

MAX_ELEMENTS = 100_000  # GC-PRF-001


class XmlError(ValueError):
    """Unsafe, malformed or oversized XML."""


def parse(data: bytes, *, max_elements: int = MAX_ELEMENTS) -> Element:
    try:
        root: Element = fromstring(
            data, forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except DefusedXmlException as exc:
        raise XmlError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise XmlError(f"malformed XML: {exc}") from exc
    if sum(1 for _ in root.iter()) > max_elements:
        raise XmlError(f"more than {max_elements} elements (GC-PRF-001)")
    return root


def local(tag: str) -> str:
    """``{namespace}name`` -> ``name``."""
    return tag.rsplit("}", 1)[-1]


def namespace(tag: str) -> str | None:
    return tag[1:].split("}", 1)[0] if tag.startswith("{") else None


def children(element: Element, name: str) -> list[Element]:
    """Direct children with local name ``name`` (any namespace)."""
    return [child for child in element if local(child.tag) == name]


def child(element: Element, name: str) -> Element | None:
    found = children(element, name)
    return found[0] if found else None


def child_text(element: Element, name: str) -> str | None:
    """The stripped text of the first child named ``name``, or None."""
    node = child(element, name)
    return None if node is None else (node.text or "").strip()
