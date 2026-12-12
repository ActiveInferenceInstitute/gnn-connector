"""Verify two installed, digest-pinned reference engines on repository-original models."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from gnn_connector import export, import_
from gnn_connector.core.config import DEFAULTS

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "docs/manuscript/reference-readers.json"
PILOT_HASH = "67c914092f4520ba98548b285c5a9a8bc08f92a0aeec7b763e12a574e91f9ff7"
NEO4J_HASH = "6a9b55d20b8898a4378157448dc4eea3dec55923d4004ea0993df78f5e03bf9c"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_java(
    source: str, classpath: str, args: list[str], expected_code: int = 0
) -> dict[str, list[str]]:
    java = shutil.which("java")
    if java is None:
        raise RuntimeError("Install a Java 21 JDK to run the independent readers.")
    result = subprocess.run(
        [java, "-Xmx220m", "-cp", classpath, str(ROOT / "scripts/reference" / source), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if result.returncode != expected_code:
        raise RuntimeError(f"{source} exited {result.returncode}: {result.stderr[-3000:]}")
    if expected_code and "syntax error at line" not in result.stderr:
        raise ValueError("The negative model must be rejected by the SysML grammar.")
    rows: dict[str, list[str]] = defaultdict(list)
    for line in result.stdout.splitlines():
        label, separator, value = line.partition("\t")
        if separator:
            rows[label].append(value)
    return dict(rows)


def check_pilot(jar: Path, scratch: Path) -> dict[str, Any]:
    if digest(jar) != PILOT_HASH:
        raise ValueError("Expected the pinned OMG SysML Pilot 0.63.1 kernel jar.")
    source = ROOT / "examples/sysml/vehicle.sysml"
    imported = import_("sysml.v2.text", source, config=DEFAULTS)
    if imported.cir is None or not imported.outcome.succeeded:
        raise ValueError(f"Fixture import failed: {imported.reasons}")
    exported = export("sysml.v2.text", imported.cir, config=DEFAULTS)
    if not exported.outcome.succeeded or len(exported.artifacts) != 1:
        raise ValueError(f"Fixture export failed: {exported.reasons}")
    written = scratch / "vehicle-export.sysml"
    written.write_bytes(exported.artifacts[0].data)
    before = run_java("SysmlSyntax.java", str(jar), [str(source)])
    after = run_java("SysmlSyntax.java", str(jar), [str(written)])
    # The input includes nested cruising/braking states. The exporter projects
    # the four top-level states and expands the support of the transition tensor.
    if before != {"STATES": ["braking,cruising,driving,fault,off,ready"], "TRANSITIONS": ["8"]}:
        raise ValueError(f"Unexpected source syntax tree: {before}")
    if after != {"STATES": ["driving,fault,off,ready"], "TRANSITIONS": ["28"]}:
        raise ValueError(f"Unexpected exported syntax tree: {after}")
    corrupt = scratch / "missing-close.sysml"
    corrupt.write_text(written.read_text().rstrip().removesuffix("}"), encoding="utf-8")
    run_java("SysmlSyntax.java", str(jar), [str(corrupt)], expected_code=2)
    return {
        "reference": "OMG SysML v2 Pilot kernel 0.63.1",
        "jar_sha256": PILOT_HASH,
        "input": str(source.relative_to(ROOT)),
        "input_sha256": digest(source),
        "export_sha256": digest(written),
        "source_parse": before,
        "export_parse": after,
        "negative": "missing closing brace rejected",
        "scope": "Xtext syntax and owned state/transition counts",
    }


def check_neo4j(libraries: Path, scratch: Path) -> dict[str, Any]:
    jars = sorted(libraries.glob("*.jar"))
    contents = "".join(f"{jar.name} {digest(jar)}\n" for jar in jars).encode()
    if hashlib.sha256(contents).hexdigest() != NEO4J_HASH:
        raise ValueError("Expected the exact Neo4j Community 5.26.0 library directory.")
    source = ROOT / "tests/corpus/tools/networkx_style_lab.graphml"
    imported = import_("graphml.graph", source, config=DEFAULTS)
    graph = imported.cir
    if graph is None or not imported.outcome.succeeded:
        raise ValueError(f"Fixture import failed: {imported.reasons}")
    exported = export("neo4j.cypher", graph, config=DEFAULTS)
    if not exported.outcome.succeeded or len(exported.artifacts) != 1:
        raise ValueError(f"Fixture export failed: {exported.reasons}")
    written = scratch / "model.cypher"
    written.write_bytes(exported.artifacts[0].data)
    actual = run_java(
        "CypherGraph.java", str(libraries / "*"), [str(written), str(scratch / "database"), "2"]
    )
    expected = {
        "GRAPH": [graph.graph_id],
        "NODE": sorted(f"{n.id}|{n.kind.value}" for n in graph.nodes.values()),
        "EDGE": sorted(f"{e.source}|{e.kind.value.upper()}|{e.target}" for e in graph.edges),
        "NEGATIVE": ["rejected"],
    }
    if actual != expected:
        raise ValueError(f"Independent database readback disagreed with the CIR: {actual}")
    return {
        "reference": "Neo4j Community 5.26.0",
        "libraries_sha256": NEO4J_HASH,
        "libraries": len(jars),
        "input": str(source.relative_to(ROOT)),
        "input_sha256": digest(source),
        "export_sha256": digest(written),
        "merge_runs": 2,
        "readback": actual,
        "scope": "graph ID, typed vertices, directed relationship triples and idempotent MERGE",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-jar", type=Path, required=True)
    parser.add_argument("--neo4j-lib", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="update the tracked reference receipt")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        result = {
            "schema": "gnn-connector-reference-readers/v1",
            "sysml": check_pilot(args.pilot_jar.resolve(), scratch),
            "cypher": check_neo4j(args.neo4j_lib.resolve(), scratch),
        }
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.write:
        RECEIPT.write_text(encoded, encoding="utf-8")
    elif RECEIPT.read_text(encoding="utf-8") != encoded:
        raise ValueError("Reference results differ from the committed receipt.")
    print("SysML Pilot parse and embedded Neo4j database readback verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
