"""Reading STIX 2.1 bundles: JSON, validation against the vendored OASIS schemas, versions.

A bundle's objects are validated one by one against the schema of their type
(:mod:`connectors.stix.schemas`); invalid objects are dropped with an error
diagnostic. Objects of types without an OASIS schema (``x-...`` custom
objects, such as ATT&CK's ``x-mitre-tactic``) are kept unvalidated and
counted. Several versions of one object (same ``id``) keep the latest
``modified``. References between objects are resolved by callers.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.connectors.stix.schemas import object_errors, schema_for
from gnn_connector.core.diagnostics import Diagnostic, Span, error

MAX_OBJECTS = 1_000_000  # GC-PRF-001


class BundleError(ValueError):
    pass


@dataclass
class Bundle:
    objects: dict[str, dict[str, Any]]  # by id, in first-appearance order
    problems: list[Diagnostic] = field(default_factory=list)
    custom: Counter[str] = field(default_factory=Counter)
    superseded: int = 0
    bundle_id: str | None = None

    def of_type(self, *types: str) -> list[dict[str, Any]]:
        return [o for o in self.objects.values() if o.get("type") in types]

    def relationships(self, source: str, kind: str) -> list[dict[str, Any]]:
        return [
            r
            for r in self.of_type("relationship")
            if r.get("source_ref") == source and r.get("relationship_type") == kind
        ]


def read_bundle(data: bytes, name: str = "", *, validate: bool = True, code: str) -> Bundle:
    """Raises :class:`BundleError` when the input is not a STIX bundle at all."""
    try:
        document = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise BundleError(f"not JSON: {str(exc)[:120]}") from None
    except RecursionError:
        raise BundleError("JSON nested too deeply") from None
    if not isinstance(document, dict) or document.get("type") != "bundle":
        raise BundleError("not a STIX bundle (type is not 'bundle')")
    objects = document.get("objects", [])
    if not isinstance(objects, list):
        raise BundleError("bundle objects is not an array")
    if len(objects) > MAX_OBJECTS:
        raise BundleError(f"more than {MAX_OBJECTS} objects (GC-PRF-001)")
    out = Bundle({}, bundle_id=document.get("id") if isinstance(document.get("id"), str) else None)
    for index, obj in enumerate(objects):
        span = Span(file=name, path=f"objects[{index}]")
        if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
            out.problems.append(error(f"{code}-002", "object without a type", span=span))
            continue
        ident = obj.get("id")
        if not isinstance(ident, str) or not ident.startswith(obj["type"] + "--"):
            out.problems.append(error(f"{code}-002", f"bad id {ident!r}", span=span))
            continue
        key = schema_for(obj["type"])
        if key is None:
            out.custom[obj["type"]] += 1
        elif validate:
            problems = object_errors(obj, key)
            if problems:
                out.problems.append(
                    error(f"{code}-002", f"{ident}: " + "; ".join(problems[:3]), span=span)
                )
                continue
        previous = out.objects.get(ident)
        if previous is not None:
            out.superseded += 1
            if str(previous.get("modified", "")) >= str(obj.get("modified", "")):
                continue
        out.objects[ident] = obj
    return out


def external_id(obj: dict[str, Any], source: str | None = None) -> str | None:
    """The first ``external_id`` of the object's external references (of ``source``)."""
    for ref in obj.get("external_references") or []:
        if not isinstance(ref, dict) or not ref.get("external_id"):
            continue
        if source is None or ref.get("source_name") == source:
            return str(ref["external_id"])
    return None


def label_of(obj: dict[str, Any], label_by: str = "name") -> str:
    if label_by == "external_id":
        found = external_id(obj)
        if found:
            return found
    return str(obj.get("name") or obj.get("id"))
