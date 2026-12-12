"""pySBOL3 probe. Runs INSIDE the pinned ``sbol`` tool environment only.

Contract: the standard library plus ``sbol3`` (and its rdflib/pySHACL
dependencies) from ``.tools/sbol``; never imports ``gnn_connector``. Run as
``python -I child.py request.json`` in a lease; prints one JSON document
(``gnn-connector/sbol-tool/v1``): pySBOL3's validation report (errors and
warnings) for the document and, when asked, the document as sorted N-Triples
(how Turtle and JSON-LD reach the connector, which parses N-Triples itself).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gnn-connector/sbol-tool/v1"


def main(argv: list[str]) -> int:
    import sbol3

    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    formats = {
        "rdfxml": sbol3.RDF_XML,
        "ntriples": sbol3.NTRIPLES,
        "turtle": sbol3.TURTLE,
        "jsonld": sbol3.JSONLD,
    }
    out: dict[str, Any] = {"schema": SCHEMA, "sbol3": sbol3.__version__}
    document = sbol3.Document()
    try:
        document.read(request["document"], file_format=formats[request["format"]])
    except Exception as exc:
        out["read_error"] = " ".join(f"{type(exc).__name__}: {exc}".split())
        print(json.dumps(out, sort_keys=True))
        return 0
    report = document.validate()
    out["errors"] = sorted(" ".join(str(e).split()) for e in report.errors)
    out["warnings"] = sorted(" ".join(str(w).split()) for w in report.warnings)
    out["objects"] = len(document.objects)
    if request.get("ntriples"):
        out["ntriples"] = document.write_string(sbol3.SORTED_NTRIPLES)
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
