"""RDF reader and SHACL validator run inside the pinned ``rdf`` tool environment.

Runs as ``python -I rdf_tool.py <command> ...`` in a lease (never in the
GNN-Connector process): rdflib parses, pySHACL validates. Prints one JSON
document. Exit 0 with the result, 3 with ``{"refused": ...}`` for input it
will not read, 2 with ``{"error": ...}`` for input it cannot read.

Commands:

* ``ntriples DATA FORMAT``: the graph as sorted N-Triples with canonical
  blank-node labels (``rdflib.compare.to_canonical_graph``), so the output
  depends only on the graph;
* ``validate DATA FORMAT SHAPES [JSONLD]``: pySHACL validation of DATA against
  the SHACL shapes (no inference), and, with JSONLD, whether DATA is
  isomorphic to the RDF graph of that JSON-LD document.

FORMAT is ``turtle``, ``nt`` or ``xml`` (RDF/XML). JSON-LD is read only for the
comparison, and only with an inline context (remote contexts are refused).
"""

import json
import os
import sys

MAX_BYTES = 32 * 1024 * 1024
FORMATS = {"turtle", "nt", "xml"}
EXIT_ERROR = 2
EXIT_REFUSED = 3


def emit(document, status=0):
    sys.stdout.write(json.dumps(document, sort_keys=True, ensure_ascii=False))
    sys.stdout.write("\n")
    sys.exit(status)


def read_bytes(name):
    if os.path.getsize(name) > MAX_BYTES:
        emit({"refused": f"{name} is larger than {MAX_BYTES} bytes"}, EXIT_REFUSED)
    with open(name, "rb") as handle:
        return handle.read()


def load(name, fmt):
    from rdflib import Graph

    if fmt not in FORMATS:
        emit({"refused": f"format {fmt!r} is not one of {sorted(FORMATS)}"}, EXIT_REFUSED)
    data = read_bytes(name)
    graph = Graph()
    try:
        graph.parse(data=data, format=fmt)
    except Exception as exc:  # rdflib raises many parser-specific types
        emit({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}, EXIT_ERROR)
    return graph


def load_jsonld(name):
    from rdflib import Graph

    data = read_bytes(name)
    try:
        document = json.loads(data)
    except ValueError as exc:
        emit({"error": f"JSON-LD is not JSON: {exc}"}, EXIT_ERROR)
    context = document.get("@context") if isinstance(document, dict) else None
    if not isinstance(context, dict):
        emit({"refused": "only JSON-LD with an inline @context object is read"}, EXIT_REFUSED)
    graph = Graph()
    try:
        graph.parse(data=data, format="json-ld")
    except Exception as exc:
        emit({"error": f"{type(exc).__name__}: {str(exc)[:300]}"}, EXIT_ERROR)
    return graph


def ntriples(graph):
    from rdflib.compare import to_canonical_graph

    canonical = to_canonical_graph(graph)
    lines = canonical.serialize(format="nt").splitlines()
    return "".join(line + "\n" for line in sorted(set(line for line in lines if line.strip())))


def command_ntriples(args):
    graph = load(args[0], args[1])
    emit({"triples": len(graph), "ntriples": ntriples(graph)})


def term_text(term):
    return None if term is None else str(term)


def command_validate(args):
    from pyshacl import validate
    from rdflib import Graph
    from rdflib.compare import isomorphic
    from rdflib.namespace import SH

    data = load(args[0], args[1])
    shapes = load(args[2], "turtle")
    conforms, report, _ = validate(
        data, shacl_graph=shapes, inference="none", abort_on_first=False, meta_shacl=False
    )
    results = []
    for result in report.subjects(predicate=None, object=SH.ValidationResult):
        if not isinstance(report, Graph):  # pragma: no cover - pyshacl returns a Graph
            break
        results.append(
            {
                "focus": term_text(report.value(result, SH.focusNode)),
                "path": term_text(report.value(result, SH.resultPath)),
                "severity": term_text(report.value(result, SH.resultSeverity)),
                "constraint": term_text(report.value(result, SH.sourceConstraintComponent)),
                "shape": term_text(report.value(result, SH.sourceShape)),
                "message": term_text(report.value(result, SH.resultMessage)),
                "value": term_text(report.value(result, SH.value)),
            }
        )
    results.sort(key=lambda r: json.dumps(r, sort_keys=True))
    out = {"conforms": bool(conforms), "results": results, "triples": len(data)}
    if len(args) > 3:
        out["isomorphic"] = bool(isomorphic(data, load_jsonld(args[3])))
    emit(out)


def main(argv):
    commands = {"ntriples": (command_ntriples, 2), "validate": (command_validate, 3)}
    if not argv or argv[0] not in commands or len(argv) - 1 < commands[argv[0]][1]:
        emit({"error": f"usage: rdf_tool.py {'|'.join(sorted(commands))} ..."}, EXIT_ERROR)
    command, _ = commands[argv[0]]
    command(argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
