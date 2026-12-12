"""libSEDML probe. Runs INSIDE the pinned ``sedml`` tool environment only.

Contract: the standard library plus ``libsedml`` from ``.tools/sedml``; never
imports ``gnn_connector``. Run as ``python -I child.py request.json`` in a
lease; prints one JSON document (``gnn-connector/sedml-tool/v1``): the level,
version and every error libSEDML's reader reports for the document (required
attributes, attribute types, undefined elements in the SED-ML namespace).
libSEDML's Python API has no separate consistency check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gnn-connector/sedml-tool/v1"


def main(argv: list[str]) -> int:
    import libsedml

    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    document = libsedml.readSedMLFromString(Path(request["document"]).read_text(encoding="utf-8"))
    errors: list[dict[str, Any]] = []
    for index in range(document.getNumErrors()):
        error = document.getError(index)
        errors.append(
            {
                "id": int(error.getErrorId()),
                "severity": str(error.getSeverityAsString()).lower(),
                "line": int(error.getLine()),
                "message": " ".join(str(error.getMessage()).split()),
            }
        )
    out = {
        "schema": SCHEMA,
        "libsedml": libsedml.getLibSEDMLDottedVersion(),
        "level": int(document.getLevel()),
        "version": int(document.getVersion()),
        "errors": errors,
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
