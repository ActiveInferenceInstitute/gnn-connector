"""Refresh or verify the published native round-trip and resource-bound examples."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from gnn_connector import export, import_, roundtrip
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.outcomes import Outcome

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/corpus/tools"
PAPER = ROOT / "docs/manuscript"


def measure() -> tuple[dict[str, Any], dict[str, str | int]]:
    cases = {}
    for connector, name in (
        ("graphml.graph", "networkx_style_lab.graphml"),
        ("dot.graph", "graphviz_appendix_e.dot"),
    ):
        path = CORPUS / name
        result = roundtrip(connector, path, config=DEFAULTS)
        if not result.outcome.succeeded or not result.data.get("pass"):
            raise ValueError(f"{name}: round trip failed: {result.reasons}")
        stages = result.data["stages"]
        cases[connector] = {
            "fixture": path.relative_to(ROOT).as_posix(),
            "input": result.inputs,
            "outcome": result.outcome.value,
            "level": result.data["level_achieved"],
            "differences": result.data["differences"],
            "stages": [
                {
                    "operation": stage["operation"],
                    "outcome": stage["outcome"],
                    "loss": stage["loss"]["items"],
                    "artifacts": stage["artifacts"],
                }
                for stage in stages
            ],
        }

    graph = import_("graphml.graph", CORPUS / "networkx_style_lab.graphml", config=DEFAULTS)
    if graph.cir is None:
        raise ValueError(f"GraphML import failed: {graph.reasons}")
    constrained = deepcopy(DEFAULTS)
    constrained["limits"]["max_nodes"] = 1
    result = export("dot.graph", graph.cir, config=constrained)
    if result.outcome is not Outcome.REFUSED or result.artifacts:
        raise ValueError("the resource-bound export must be refused before producing artifacts")
    refusal = {
        "operation": result.operation,
        "connector": result.connector,
        "model": graph.cir.graph_id,
        "max_nodes": constrained["limits"]["max_nodes"],
        "estimate": result.data["admission"]["resource_estimate"],
        "outcome": result.outcome.value,
        "reasons": result.reasons,
        "artifacts": [a.ref() for a in result.artifacts],
    }
    receipt = {"schema": "connector-manuscript-evidence/v1", "cases": cases, "refusal": refusal}
    dot = cases["dot.graph"]
    graphml = cases["graphml.graph"]
    variables = {
        "GRAPHML_LEVEL": graphml["level"],
        "GRAPHML_LOSSES": sum(len(s["loss"]) for s in graphml["stages"]),
        "GRAPHML_DIFFERENCES": len(graphml["differences"]),
        "DOT_LEVEL": dot["level"],
        "DOT_FIRST_CODES": ", ".join(sorted({i["code"] for i in dot["stages"][0]["loss"]})),
        "DOT_DIFFERENCES": len(dot["differences"]),
        "NODE_LIMIT": refusal["max_nodes"],
        "NODE_ESTIMATE": refusal["estimate"]["nodes"],
        "REFUSED_ARTIFACTS": len(refusal["artifacts"]),
    }
    return receipt, variables


def gallery(receipt: dict[str, Any]) -> str:
    """Build the gallery only from measured operations and their stage-level loss."""
    lines = [
        "# Measured connector gallery",
        "",
        "These native examples run through import, export and reimport. "
        "The comparison covers the structural projection of each fixture. "
        "Losses are listed at the stage where they occurred.",
        "",
        "| Connector and input | Fidelity | Projection differences | Stage losses |",
        "| --- | --- | ---: | --- |",
    ]
    for name, case in sorted(receipt["cases"].items()):
        losses = [
            f"{i}. {stage['operation']}: {item['code']}"
            for i, stage in enumerate(case["stages"], start=1)
            for item in stage["loss"]
        ]
        fixture = case["fixture"]
        lines.append(
            f"| [`{name}`](../{fixture}) | {case['level']} | "
            f"{len(case['differences'])} | {'<br>'.join(losses) or 'None recorded'} |"
        )
    limit = receipt["refusal"]
    lines.extend(
        [
            "",
            f"The resource check estimated {limit['estimate']['nodes']} nodes against "
            f"a limit of {limit['max_nodes']}. The result was `{limit['outcome']}` "
            f"with {len(limit['artifacts'])} emitted artifacts.",
            "",
            "The [machine-readable receipt](manuscript/evidence.json) includes "
            "input hashes, artifact hashes and individual stage outcomes. "
            "Run `./run.sh paper-evidence` in a source checkout to repeat the comparison.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the committed measurements")
    args = parser.parse_args()
    receipt, variables = measure()
    stale = []
    outputs = {
        PAPER / "evidence.json": json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False)
        + "\n",
        PAPER / "variables.json": json.dumps(
            variables, sort_keys=True, indent=2, ensure_ascii=False
        )
        + "\n",
        ROOT / "docs/gallery.md": gallery(receipt),
    }
    for path, text in outputs.items():
        if args.write:
            path.write_text(text, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(str(path.relative_to(ROOT)))
    if stale:
        print("Stale manuscript measurements: " + ", ".join(stale))
        return 1
    print("Manuscript round trips and admission evidence verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
