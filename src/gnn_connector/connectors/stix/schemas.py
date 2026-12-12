"""The vendored OASIS STIX 2.1 JSON schemas as one self-contained JSON Schema.

``data/schemas/stix2.1/`` holds the OASIS CTI TC's schemas unchanged
(BSD-3-Clause, ``README.md`` names the commit). They reference each other by
relative file names (``../common/core.json``) and by local pointers
(``#/definitions/...``). Rather than resolve references over the network or
through a separate resolver library, every file becomes an entry of one
``$defs`` table and every ``$ref`` is rewritten to a pointer into it, so
``jsonschema`` validates offline with nothing but the vendored files.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2] / "data" / "schemas" / "stix2.1"
FOLDERS = ("common", "sdos", "sros", "observables")


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _rewrite(node: Any, here: str) -> Any:
    """Every ``$ref`` of the file ``here`` (``sdos/x.json``) as a pointer into ``$defs``."""
    if isinstance(node, list):
        return [_rewrite(item, here) for item in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key in ("$id", "$schema"):
            continue
        if key == "$ref" and isinstance(value, str):
            target, _, fragment = value.partition("#")
            if target:
                joined = PurePosixPath(here).parent / target
                parts: list[str] = []
                for part in joined.parts:
                    if part == "..":
                        parts.pop()
                    elif part != ".":
                        parts.append(part)
                target = "/".join(parts)
            else:
                target = here
            out[key] = f"#/$defs/{_escape(target)}{fragment}"
        else:
            out[key] = _rewrite(value, here)
    return out


@cache
def definitions() -> dict[str, Any]:
    defs = {}
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).glob("*.json")):
            key = f"{folder}/{path.name}"
            defs[key] = _rewrite(json.loads(path.read_text(encoding="utf-8")), key)
    return defs


def schema_for(stix_type: str) -> str | None:
    """The vendored schema file of a STIX object type, if there is one."""
    for folder in ("sdos", "sros", "observables"):
        if (ROOT / folder / f"{stix_type}.json").is_file():
            return f"{folder}/{stix_type}.json"
    if stix_type in ("marking-definition", "language-content", "extension-definition"):
        return f"common/{stix_type}.json"
    return None


@cache
def validator(key: str) -> Draft202012Validator:
    defs = definitions()
    if key not in defs:
        raise KeyError(f"no vendored STIX schema {key!r}")
    return Draft202012Validator({"$defs": defs, "$ref": f"#/$defs/{_escape(key)}"})


def object_errors(obj: dict[str, Any], key: str) -> list[str]:
    """Schema violations of one STIX object against its vendored schema, sorted."""
    return sorted(
        f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message[:160]}"
        for e in validator(key).iter_errors(obj)
    )
