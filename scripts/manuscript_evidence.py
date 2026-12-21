"""Refresh or verify the published native round-trip and resource-bound examples."""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from gnn_connector import export, import_, roundtrip
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.outcomes import Outcome
from gnn_connector.gnn_bridge.reader import ENV_VAR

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


def example(name: str, case: dict[str, Any]) -> list[str]:
    """Show the imported graph and a separate, unvalidated GNN export."""
    fixture = ROOT / case["fixture"]
    loaded = import_(name, fixture, config=DEFAULTS)
    graph = loaded.cir
    if not loaded.outcome.succeeded or graph is None or loaded.inputs != case["input"]:
        raise ValueError(f"Cannot reproduce the measured import of {fixture.name}")
    emitted = export("gnn.model", graph, config=DEFAULTS)
    if not emitted.outcome.succeeded or not emitted.artifacts or emitted.loss is None:
        raise ValueError(f"Cannot emit GNN for {fixture.name}: {emitted.reasons}")
    (artifact,) = emitted.artifacts
    if not isinstance(artifact.content, str):
        raise ValueError("Expected GNN Markdown")
    lines = [
        "",
        f"## `{name}`",
        "",
        f"Input [{fixture.name}](../{case['fixture']}) · "
        f"{len(graph.nodes)} nodes and {len(graph.edges)} edges in the "
        "connector intermediate representation (CIR).",
        "",
        f"CIR identifier `{graph.graph_id}`",
        "",
        "| CIR node | Kind | Role | Dimensions |",
        "| --- | --- | --- | --- |",
    ]
    for node in graph.nodes.values():
        dims = " × ".join(map(str, node.attrs.get("dimensions", [])))
        lines.append(
            f"| `{node.id}` | {node.kind.value} | {node.attrs.get('role') or '—'} | {dims or '—'} |"
        )
    lines.extend(
        [
            "",
            "### Native round trip",
            "",
            "| Step | Outcome | Recorded losses |",
            "| --- | --- | --- |",
        ]
    )
    for i, stage in enumerate(case["stages"], start=1):
        losses = "<br>".join(f"`{item['code']}` {item['detail']}" for item in stage["loss"])
        lines.append(
            f"| {i}. {stage['operation']} | {stage['outcome']} | {losses or 'None recorded'} |"
        )
    lines.extend(
        [
            "",
            f"The {case['level']} structural comparison found "
            f"{len(case['differences'])} differences.",
            "",
            "### GNN export from the imported CIR",
            "",
            f"The separate `gnn.model` export returned `{emitted.outcome.value}`. "
            "The excerpt below comes from its Markdown artifact.",
            "",
        ]
    )
    for loss in emitted.loss.items:
        lines.append(f"- `{loss.code}` {loss.detail} (`{loss.scope}`)")
    for missing in graph.metadata.get("completion_required", []):
        lines.append(f"- Missing from the input — {missing}.")
    _, heading, body = artifact.content.partition("## StateSpaceBlock\n")
    excerpt, end, _ = body.partition("## Time\n")
    if not heading or not end:
        raise ValueError("Expected a state space and time section in the GNN export")
    lines.extend(
        [
            "",
            "```text",
            heading + excerpt.rstrip(),
            "```",
            "",
            f"Full Markdown artifact digest `{artifact.ref()['hash']}`",
        ]
    )
    return lines


def gallery(receipt: dict[str, Any]) -> str:
    """Keep native round trips separate from optional GNN model emission."""
    lines = [
        "# Measured connector gallery",
        "",
        "Browse the [connector gallery index](gallery-index.md) for the BPMN, SysML and "
        "bandit examples, export checks, reference readers and unmeasured connectors.",
        "",
        "The [Python API](api.md) imports each fixture, exports it in the same format and "
        "imports the result again. L1 compares graph structure. A passing comparison can "
        "still lose layout information.",
        "",
        "A second experiment exports the initial graph to GNN Markdown with the reader "
        "disabled. These excerpts show incomplete models. Neither example establishes "
        "that a GNN reader accepts the result or that it can run.",
    ]
    for name, case in sorted(receipt["cases"].items()):
        lines.extend(example(name, case))
    limit = receipt["refusal"]
    lines.extend(
        [
            "",
            "## Resource limit",
            "",
            f"The GraphML-to-DOT check estimated {limit['estimate']['nodes']} nodes against "
            f"a limit of {limit['max_nodes']}. The result was `{limit['outcome']}` "
            f"with {len(limit['artifacts'])} emitted artifacts.",
            "",
            "The [native receipt](manuscript/evidence.json) records input hashes, artifact "
            "hashes and individual stage outcomes for the round trips. "
            "Run `./run.sh paper-evidence` in a source checkout to repeat both experiments.",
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
    # Keep the gallery independent of optional locally installed GNN readers.
    os.environ[ENV_VAR] = "none"
    raise SystemExit(main())
