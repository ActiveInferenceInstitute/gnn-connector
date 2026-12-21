# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Replay public examples and distinguish file checks from engine results."""

from __future__ import annotations

import argparse
import base64
import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from gnn_connector import __version__, admit, export, import_, roundtrip, validate_target
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import content_hash, sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.gnn_bridge.emit import emit_gnn
from gnn_connector.gnn_bridge.reader import ENV_VAR, gnn_identity, locate_interpreter
from gnn_connector.runtime.tools import check_name

if TYPE_CHECKING or __package__:
    from . import gallery_optional
    from .gallery_artifacts import write_artifacts
    from .gallery_examples import measure_examples
    from .gallery_index import BANDIT, retained_records, update
else:
    import gallery_optional
    from gallery_artifacts import write_artifacts
    from gallery_examples import measure_examples
    from gallery_index import BANDIT, retained_records, update

ROOT = Path(__file__).resolve().parents[1]
NATIVE = {
    "dot.graph": "tests/corpus/tools/graphviz_appendix_e.dot",
    "graphml.graph": "tests/corpus/tools/networkx_style_lab.graphml",
    "bpmn.process": "examples/bpmn/order_to_cash.bpmn",
    "sysml.v2.text": "examples/sysml/vehicle.sysml",
}
MODELICA = "examples/modelica/Tank.mo"
PARCEL = "tests/corpus/tools/parcel.pnml"


def _reader() -> tuple[str, dict[str, str]]:
    pin_file = ROOT / ".github/gnn-pin.json"
    if not pin_file.is_file():
        raise ValueError("gallery --gnn requires a source checkout with .github/gnn-pin.json")
    pin = json.loads(pin_file.read_bytes())
    reader = locate_interpreter(ROOT)
    identity = gnn_identity(reader.python) if reader else None
    expected = {"version": pin["tag"].removeprefix("v"), "commit": pin["commit"]}
    if not reader or not identity or any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("gallery --gnn requires the pinned reader from ./run.sh gnn-env")
    return reader.python, expected


class Models:
    """Optional files, graphs and loss reports, keyed by their measured digests."""

    def __init__(self, report: dict[str, Any], include: bool) -> None:
        self.include = include
        self.files: dict[str, Any] = {}
        self.cir: dict[str, Any] = {}
        self.loss_reports: dict[str, Any] = {}
        if include:
            report["models"] = {
                "files": self.files,
                "cir": self.cir,
                "loss_reports": self.loss_reports,
            }

    def loss(self, report: dict[str, Any]) -> dict[str, Any]:
        digest = content_hash(report)
        if self.include:
            self.loss_reports[digest] = report
        return {"loss_report": digest, "loss_codes": [item["code"] for item in report["items"]]}

    def graph(self, graph: CIRGraph) -> None:
        # Keep hashed content. Run provenance can contain machine-local paths.
        if self.include:
            self.cir[graph.graph_id] = {"graph_id": graph.graph_id, **graph.content()}

    def reimport(self, result: OperationResult, params: dict[str, str] | None = None) -> None:
        """The round trip returns only the final graph ID. Re-read the same primary artifact."""
        if not self.include:
            return
        primary = result.artifacts[0]
        with TemporaryDirectory() as directory:
            path = Path(directory) / check_name(primary.name)
            path.write_bytes(primary.data)
            loaded = import_(result.connector, path, params=params, config=DEFAULTS)
        last = result.data["stages"][-1]
        if (
            loaded.cir is None
            or loaded.cir.graph_id != last["cir_graph_id"]
            or loaded.outcome.value != last["outcome"]
            or loaded.loss is None
            or loaded.loss.to_dict() != last["loss"]
        ):
            raise ValueError(f"{primary.name} did not reproduce the final import")
        self.graph(loaded.cir)

    def file(self, data: bytes) -> None:
        if not self.include:
            return
        try:
            encoding, body = "utf-8", data.decode()
        except UnicodeDecodeError:
            encoding, body = "base64", base64.b64encode(data).decode("ascii")
        self.files[sha256_bytes(data)] = {"encoding": encoding, "data": body}

    def source(self, fixture: str, result: OperationResult) -> dict[str, Any]:
        path = ROOT / fixture
        data = path.read_bytes()
        graph = result.cir
        if not result.outcome.succeeded or graph is None or result.loss is None:
            raise ValueError(f"{fixture} import failed: {result.reasons}")
        if result.inputs != [{"name": path.name, "hash": sha256_bytes(data)}]:
            raise ValueError(f"Unexpected input for {fixture}")
        self.file(data)
        self.graph(graph)
        return {
            "fixture": fixture,
            "input": result.inputs,
            "cir": {
                "graph_id": graph.graph_id,
                "nodes": len(graph.nodes),
                "edges": len(graph.edges),
            },
            "import": result.outcome.value,
            **self.loss(result.loss.to_dict()),
        }

    def artifacts(self, result: OperationResult) -> list[dict[str, str]]:
        if not result.outcome.succeeded or not result.artifacts:
            raise ValueError(f"{result.connector} produced no valid model: {result.reasons}")
        for artifact in result.artifacts:
            self.file(artifact.data)
        return [artifact.ref() for artifact in result.artifacts]

    def emission(self, result: OperationResult, outcome_key: str = "outcome") -> dict[str, Any]:
        artifacts = self.artifacts(result)
        if result.loss is None:
            raise ValueError(f"{result.connector} export has no loss report")
        return {
            outcome_key: result.outcome.value,
            "artifacts": artifacts,
            **self.loss(result.loss.to_dict()),
        }


def _comparison(result: OperationResult, models: Models) -> dict[str, Any]:
    return {
        "outcome": result.outcome.value,
        "pass": result.data["pass"],
        "level": result.data["level_achieved"],
        "differences": result.data["differences"],
        "stages": [
            {
                "operation": stage["operation"],
                "outcome": stage["outcome"],
                **models.loss(stage["loss"]),
                "artifacts": stage["artifacts"],
                **({"cir_graph_id": stage["cir_graph_id"]} if "cir_graph_id" in stage else {}),
            }
            for stage in result.data["stages"]
        ],
    }


def _uses_reader(tools: list[dict[str, Any]], reader: dict[str, str]) -> bool:
    return bool(tools) and all(
        t.get("name") == "gnn" and reader.items() <= t.items() for t in tools
    )


def _roundtrip(report: dict[str, Any], models: Models, connector: str, fixture: str) -> CIRGraph:
    bandit = connector == "jani.model"
    path = ROOT / fixture
    loaded: OperationResult = import_("gnn.model" if bandit else connector, path, config=DEFAULTS)
    case = models.source(fixture, loaded)
    graph = loaded.cir
    assert graph is not None
    if bandit:
        reader = report["reader"]
        if not loaded.data.get("gnn_validated") or not _uses_reader(loaded.tools, reader):
            raise ValueError("Bandit import lacks validation by the selected pinned reader")
        case["gnn_validated"] = True
    # The path keeps the reader version and commit visible to round-trip admission.
    result = roundtrip(connector, path, config=DEFAULTS)
    if not result.outcome.succeeded or not result.data.get("pass"):
        raise ValueError(f"{connector} round trip failed: {result.reasons}")
    stages = result.data["stages"]
    if result.inputs != loaded.inputs:
        raise ValueError(f"{connector} round trip used different input bytes")
    if bandit:
        # A GNN round trip starts at export. Verify our separate CIR import against its bytes.
        replay = export(connector, graph, config=DEFAULTS)
        if not replay.outcome.succeeded or replay.artifacts != result.artifacts:
            raise ValueError("The captured bandit graph did not reproduce the JANI model")
    elif (
        stages[0]["cir_graph_id"] != graph.graph_id
        or content_hash(stages[0]["loss"]) != case["loss_report"]
        or stages[0]["outcome"] != case["import"]
    ):
        raise ValueError(f"{connector} round trip differed from the captured import")
    models.artifacts(result)
    models.reimport(result)
    report["roundtrips"][connector] = {**case, **_comparison(result, models)}
    if bandit:
        checked = validate_target(connector, result.artifact("model.jani"), config=DEFAULTS)
        comparison = checked.data.get("comparison", {})
        if (
            checked.outcome is not Outcome.OK
            or not comparison.get("exact")
            or not comparison.get("equal")
        ):
            raise ValueError(f"JANI transition check failed: {checked.reasons}")
        report["targets"][connector] = {
            "outcome": checked.outcome.value,
            "input": checked.inputs,
            "comparison": comparison,
        }
    else:
        emitted = export("gnn.model", graph, config=DEFAULTS)
        diagnostics = [d.code for d in emitted.diagnostics]
        if (
            emitted.tools
            or emitted.outcome is not Outcome.OK_WITH_WARNINGS
            or "GC-GNN-020" not in diagnostics
        ):
            raise ValueError(f"Expected an unvalidated GNN projection of {fixture}")
        report["roundtrips"][connector]["gnn_export"] = {
            **models.emission(emitted),
            "diagnostics": diagnostics,
            "completion_required": graph.metadata.get("completion_required", []),
            "unspecified": [
                line[2:].partition(":")[0]
                for line in emitted.artifact("model.gnn.md").data.decode().splitlines()
                if line.startswith("# ")
                and line.endswith(": unspecified (completion required before execution)")
            ],
        }
    return graph


def _reader_cases(report: dict[str, Any], models: Models) -> dict[str, Any]:
    """Contrast a preserved and a lossy serialization, then check a render without executing it."""
    bandit = report["roundtrips"]["jani.model"]
    reader = report["reader"]
    formats = {}
    for fmt, expected in (("json", Outcome.OK), ("lean", Outcome.FAILED)):
        params = {"format": fmt}
        result = roundtrip("gnn.format", ROOT / BANDIT, params=params, config=DEFAULTS)
        if result.outcome is not expected or result.inputs != bandit["input"]:
            raise ValueError(f"Unexpected {fmt} comparison for the bandit")
        first, restored = result.data["stages"]
        (artifact,) = result.artifacts
        if (
            not all(_uses_reader(stage["tools"], reader) for stage in (first, restored))
            or first["artifacts"] != [artifact.ref()]
            or restored["inputs"] != [{"name": artifact.name, "hash": artifact.hash}]
            or not restored["data"].get("gnn_validated")
        ):
            raise ValueError(f"Unverified {fmt} artifact or reader")
        # A failed comparison can still have a valid export and import. Preserve both.
        models.file(artifact.data)
        models.reimport(result, params)
        formats[fmt] = {
            **_comparison(result, models),
            "deterministic": first["data"]["deterministic"],
            "gnn_validated": restored["data"]["gnn_validated"],
            "reimported": restored["inputs"],
        }

    rendered = export("gnn.render", ROOT / BANDIT, params={"framework": "stan"}, config=DEFAULTS)
    if (
        rendered.outcome is not Outcome.OK
        or rendered.inputs != bandit["input"]
        or rendered.cir is None
        or rendered.cir.graph_id != bandit["cir"]["graph_id"]
        or not _uses_reader(rendered.tools, reader)
        or not rendered.data.get("receipt_matches_artifacts")
    ):
        raise ValueError("Unverified Stan render or reader")
    source = emit_gnn(rendered.cir).encode()
    receipt = json.loads(rendered.artifact("render_receipt.json").data)
    identity = receipt["file_results"]["<input>/model.gnn.md"]["source_identity"]
    if "sha256:" + identity["sha256"] != sha256_bytes(source):
        raise ValueError("The Stan render receipt describes a different source")
    models.file(source)
    return {
        "input": bandit["input"],
        "gnn.format": formats,
        "gnn.render": {
            **models.emission(rendered),
            "framework": rendered.data["framework"],
            "source": {"name": "model.gnn.md", "hash": sha256_bytes(source)},
            "receipt_matches_artifacts": rendered.data["receipt_matches_artifacts"],
        },
    }


def _targets(report: dict[str, Any], models: Models, graphs: dict[str, CIRGraph]) -> None:
    for connector, source, artifact, params in (
        ("eventb.machine", "sysml.v2.text", "VehicleExample.zip", {}),
        (
            "tapaal.net",
            "bpmn.process",
            "model.xml",
            {"durations": [{"transition": "Timer_restock", "min": 1, "max": 3}], "deadline": 48},
        ),
    ):
        emitted = export(connector, graphs[source], params=params, config=DEFAULTS)
        exported = models.emission(emitted, "export")
        selected = emitted.artifact(artifact)
        checked = validate_target(connector, selected, config=DEFAULTS)
        if checked.inputs != [selected.ref()]:
            raise ValueError(f"{connector} checked a different artifact")
        if connector == "tapaal.net":
            valid = checked.outcome is Outcome.UNAVAILABLE and checked.data.get("structure_valid")
        else:
            valid = checked.outcome is Outcome.OK
        if not valid:
            raise ValueError(f"{connector} structure check failed: {checked.reasons}")
        report["targets"][connector] = {
            "source": source,
            "params": params,
            **exported,
            "input": checked.inputs,
            "outcome": checked.outcome.value,
            "structure_valid": valid,
            "structure": checked.data["structure"],
            "scope": checked.data.get("tool") or "structural checks only",
            "reasons": checked.reasons,
        }

    for connector, source in (
        ("neo4j.cypher", "graphml.graph"),
        ("prism.export", "sysml.v2.text"),
        ("mermaid.stateDiagram", "sysml.v2.text"),
        ("dot.graph", "bpmn.process"),
    ):
        emitted = export(connector, graphs[source], config=DEFAULTS)
        case = {"source": source, **models.emission(emitted)}
        if connector == "prism.export":
            model = emitted.artifact("model.prism")
            checked = validate_target(connector, model, config=DEFAULTS)
            if checked.outcome is not Outcome.UNAVAILABLE or checked.inputs != [model.ref()]:
                raise ValueError("PRISM validation should be unavailable with the tool disabled")
            case["validation"] = checked.outcome.value
            case["input"] = checked.inputs
            case["reasons"] = checked.reasons
        report["exports"][connector] = case


def _parcel(models: Models) -> dict[str, Any]:
    loaded = import_("pnml.petri", ROOT / PARCEL, config=DEFAULTS)
    case = models.source(PARCEL, loaded)
    assert loaded.cir is not None
    case["exports"] = []
    for deadline in (1, 2):
        params = {
            "deadline": deadline,
            "durations": [{"transition": "deliver", "min": 2, "max": 2}],
        }
        emitted = export("tapaal.net", loaded.cir, params=params, config=DEFAULTS)
        if emitted.tools or "query_results" in emitted.data:
            raise ValueError("Expected a plain TAPAAL export without solver results")
        case["exports"].append({"params": params, **models.emission(emitted, "export")})
    return case


def _controls(report: dict[str, Any], models: Models, graph: CIRGraph) -> None:
    limited = deepcopy(DEFAULTS)
    limited["limits"]["max_nodes"] = 1
    refusal = export("dot.graph", graph, config=limited)
    if refusal.outcome is not Outcome.REFUSED or refusal.artifacts:
        raise ValueError("The node limit must refuse the export before emitting files")
    disabled = admit("storm.check", "export", config=DEFAULTS)
    unsupported = admit(
        "storm.check", "export", params={"format": "jani", "model_type": "pomdp"}, config=DEFAULTS
    )
    if (
        disabled.outcome is not Outcome.UNAVAILABLE
        or unsupported.outcome is not Outcome.UNSUPPORTED
    ):
        raise ValueError("Unexpected Storm admission with tools disabled")
    report["controls"] = {
        "dot.graph": {
            "source": "graphml.graph",
            "model": graph.graph_id,
            "operation": refusal.operation,
            "reasons": refusal.reasons,
            "max_nodes": limited["limits"]["max_nodes"],
            "estimate": refusal.data["admission"]["resource_estimate"]["nodes"],
            "outcome": refusal.outcome.value,
            "artifacts": [],
        },
        "storm.check": {
            "disabled": disabled.outcome.value,
            "disabled_reasons": disabled.reasons,
            "jani_pomdp": unsupported.outcome.value,
            "jani_pomdp_reasons": unsupported.reasons,
        },
    }

    source = ROOT / MODELICA
    missing = import_("modelica.linearize", source, config=DEFAULTS)
    params = {"structure_only": True}
    schema = import_("modelica.linearize", source, params=params, config=DEFAULTS)
    if (
        missing.outcome is not Outcome.UNAVAILABLE
        or missing.cir is not None
        or missing.inputs != schema.inputs
        or schema.tools
        or missing.tools
    ):
        raise ValueError("Unexpected OpenModelica result with the compiler disabled")
    report["modelica"] = {
        **models.source(MODELICA, schema),
        "params": params,
        "linearization": missing.outcome.value,
        "reasons": missing.reasons,
    }


def measure(*, gnn: bool = False, include_models: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {
        "connector_version": __version__,
        "retained_records": retained_records(ROOT),
        "roundtrips": {},
        "targets": {},
        "exports": {},
    }
    models = Models(report, include_models)
    if gnn:
        python, report["reader"] = _reader()
        # Import through the interpreter we just identified, even from another directory.
        with patch.dict(os.environ, {ENV_VAR: python}):
            _roundtrip(report, models, "jani.model", BANDIT)
            report["reader_cases"] = _reader_cases(report, models)
    # Do not invoke a locally configured compiler, solver or reader during native replay.
    disabled = {
        ENV_VAR: "none",
        "GNN_CONNECTOR_MODELICA": "none",
        "GNN_CONNECTOR_PRISM": "none",
        "GNN_CONNECTOR_STORM": "none",
        "GNN_CONNECTOR_STORM_POMDP": "none",
        "GNN_CONNECTOR_TAPAAL": "none",
    }
    with patch.dict(os.environ, disabled):
        graphs = {key: _roundtrip(report, models, key, path) for key, path in NATIVE.items()}
        _targets(report, models, graphs)
        report["parcel"] = _parcel(models)
        _controls(report, models, graphs["graphml.graph"])
        report.update(measure_examples(ROOT, models, graphs["bpmn.process"]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--gnn", action="store_true", help="include pinned JANI, format and Stan export checks"
    )
    selection.add_argument(
        "--optional",
        choices=[*gallery_optional.SCRIPTS, "all"],
        help="run only the selected example with a separately provisioned Python tool",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--include-models",
        action="store_true",
        help="include file bytes, CIR content and loss reports",
    )
    mode.add_argument(
        "--artifacts",
        type=Path,
        metavar="DIR",
        help="save offline gallery files in a new directory outside the source tree",
    )
    mode.add_argument("--check", action="store_true", help="verify the gallery index and evidence")
    mode.add_argument(
        "--write", action="store_true", help="refresh the gallery index and evidence with --gnn"
    )
    args = parser.parse_args()
    if args.write and not args.gnn:
        parser.error("--write requires --gnn to refresh the pinned reader evidence")
    if args.artifacts and (args.gnn or args.optional):
        parser.error("--artifacts is for the native gallery only")
    try:
        if args.optional:
            report = {"connector_version": __version__}
            models = Models(report, args.include_models)
            cases = gallery_optional.measure(args.optional, models)
            if args.check:
                retained = gallery_optional.read_record(ROOT)
                expected = (
                    retained if args.optional == "all" else {args.optional: retained[args.optional]}
                )
                if content_hash(cases) != content_hash(expected):
                    raise ValueError("Optional measurements differ from the retained record")
                print(f"Verified optional gallery measurements for {', '.join(cases)}.")
            else:
                print(json.dumps({**report, "cases": cases}, indent=2, sort_keys=True))
            return
        report = measure(gnn=args.gnn, include_models=args.include_models or bool(args.artifacts))
        if args.artifacts:
            models = report.pop("models")
            update(ROOT, report)
            write_artifacts(ROOT, args.artifacts, report, models)
            print("Saved native gallery artifacts. See manifest.json for sources and checksums.")
        elif args.write or args.check:
            update(ROOT, report, write=args.write)
            reader = "pinned reader replay" if args.gnn else "retained reader evidence only"
            print(f"Gallery {'updated' if args.write else 'verified'} ({reader}).")
        else:
            print(json.dumps(report, indent=2, sort_keys=True))
    except (KeyError, OSError, ValueError) as exc:
        if args.artifacts and isinstance(exc, OSError) and exc.strerror:
            parser.exit(1, f"Gallery file error ({exc.strerror})\n")
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
