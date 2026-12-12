"""Safe XML for the systems-biology connectors (GC-SAF-010, GC-PRF-001).

``defusedxml`` with DTDs, entity declarations and external references
forbidden: XXE and entity-expansion inputs are refused, never sanitized. The
byte size and the element count are capped before any mapping runs.
"""

from __future__ import annotations

from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

MAX_BYTES = 16 * 1024 * 1024
MAX_ELEMENTS = 200_000


class XmlError(ValueError):
    """Unsafe, malformed or oversized XML."""


def parse(data: bytes, *, max_bytes: int = MAX_BYTES, max_elements: int = MAX_ELEMENTS) -> Element:
    if len(data) > max_bytes:
        raise XmlError(f"document is {len(data)} bytes; cap is {max_bytes} (GC-PRF-001)")
    try:
        root: Element = fromstring(
            data, forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except DefusedXmlException as exc:
        raise XmlError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise XmlError(f"malformed XML: {exc}") from exc
    for count, _ in enumerate(root.iter(), start=1):
        if count > max_elements:
            raise XmlError(f"more than {max_elements} elements (GC-PRF-001)")
    return root


def local(tag: str) -> str:
    """``{namespace}name`` -> ``name``."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def namespace(tag: str) -> str:
    return tag[1:].split("}", 1)[0] if isinstance(tag, str) and tag.startswith("{") else ""


def children(element: Element, name: str) -> list[Element]:
    return [c for c in element if local(c.tag) == name]


def child(element: Element, name: str) -> Element | None:
    return next((c for c in element if local(c.tag) == name), None)


def listed(element: Element, wrapper: str, name: str) -> list[Element]:
    """``<wrapper><name/>...</wrapper>`` children of ``element``."""
    holder = child(element, wrapper)
    return children(holder, name) if holder is not None else []


def flag(value: str | None, default: bool | None = None) -> bool | None:
    """XML Schema boolean."""
    if value is None:
        return default
    text = value.strip()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise XmlError(f"not a boolean: {value!r}")


def number(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        out = float(value.strip())
    except ValueError as exc:
        raise XmlError(f"not a number: {value!r}") from exc
    return out
