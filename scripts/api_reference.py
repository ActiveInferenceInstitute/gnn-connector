# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Generate or check the Python reference without running connector operations."""

from __future__ import annotations

import argparse
import inspect
import re
from pathlib import Path
from types import FunctionType
from typing import Any

import gnn_connector
from gnn_connector.interfaces import api

OUTPUT = Path(__file__).resolve().parents[1] / "docs/api.md"


def signature(name: str, obj: Any) -> str:
    """Wrap only between parameters, keeping annotations and defaults intact."""
    sig = inspect.signature(obj)
    label = f"{name}{sig}"
    if len(label) <= 88:
        return label
    parts = []
    keyword_only = False
    positional_only = sum(p.kind == p.POSITIONAL_ONLY for p in sig.parameters.values())
    for p in sig.parameters.values():
        if p.kind == p.KEYWORD_ONLY and not keyword_only:
            parts.append("*")
        keyword_only |= p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL)
        parts.append(str(p))
        if p.kind == p.POSITIONAL_ONLY and len(parts) == positional_only:
            parts.append("/")
    suffix = str(sig.replace(parameters=[]))[1:]
    return name + "(\n    " + ",\n    ".join(parts) + ",\n" + suffix


def entry(name: str, obj: Any) -> str:
    doc = inspect.getdoc(obj)
    if not doc:
        raise ValueError(f"Missing public docstring for {name}")
    doc = re.sub(r":(?:func|class|meth):`([^`]+)`", r"`\1`", doc).replace("``", "`")
    if isinstance(obj, property):
        return f"### `{name}`\n\n{doc}"
    heading = "###" if "." in name else "##"
    return f"{heading} `{name}`\n\n```python\n{signature(name, obj)}\n```\n\n{doc}"


def render() -> str:
    """Use the declared export list and resolve callables on the stable API module."""
    sections = [
        "# Python API reference",
        "Use the interface module for all calls, including `api.registry()`. "
        "The package also has a submodule named `gnn_connector.registry`.",
        "```python\nfrom gnn_connector.interfaces import api\n\n"
        'result = api.describe("dot.graph")\nprint(result.outcome.value)\n```',
        "The [measured gallery](gallery.md) shows how to interpret a conversion. "
        "Run `./run.sh api-docs --write` in the source checkout to regenerate this page "
        "from public signatures and docstrings.",
    ]
    for name in sorted(gnn_connector.__all__):
        if name.startswith("_"):
            continue
        obj = getattr(api, name)
        sections.append(entry(name, obj))
        if inspect.isclass(obj):
            for member, value in sorted(vars(obj).items()):
                if not member.startswith("_") and isinstance(
                    value, (property, classmethod, staticmethod, FunctionType)
                ):
                    sections.append(entry(f"{name}.{member}", getattr(obj, member)))
    sections.append(
        "## Out-of-line tensors (CLI)\n\n"
        "`gnn-connector import ID SRC --cir OUT.json --tensors-out-of-line` moves large "
        "tensors from the CIR JSON into a content-addressed NPY store beside it. For "
        "`model.cir.json`, the store directory is `model.cir.tensors/`, named by the "
        'document\'s top-level `"tensors"` entry (`{"store": "npy", "path": "<dir>"}`). '
        "Each moved rectangular all-`int` or all-`float` tensor is replaced by "
        '`{"$tensor": "sha256:<hex>", "shape": [...], "dtype": "float64"|"int64", '
        '"store": "npy"}`, with its NPY 1.0 little-endian C-order bytes at '
        "`<store>/<hex>.npy` and `<hex>` the SHA-256 of that file. Mixed, boolean, "
        "symbolic and ragged values stay inline. `--tensor-min-elements N` (default 64) "
        "sets the minimum number of elements to move. Out-of-line storage leaves "
        "`graph_id` unchanged: loading a document verifies each blob's hash and restores "
        "the inline tensors before building the graph."
    )
    return "\n\n".join(sections) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update docs/api.md")
    args = parser.parse_args()
    text = render()
    if args.write:
        OUTPUT.write_text(text, encoding="utf-8")
    elif not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != text:
        print("Stale docs/api.md. Run ./run.sh api-docs --write")
        return 1
    print("Python API reference verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
