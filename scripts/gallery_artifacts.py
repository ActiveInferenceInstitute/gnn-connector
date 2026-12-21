# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Materialize the verified native gallery, keeping each file with its evidence."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from gnn_connector import export
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import content_hash, pretty_json, sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.gnn_bridge.reader import ENV_VAR
from gnn_connector.runtime.tools import check_name

if TYPE_CHECKING or __package__:
    from . import gallery_optional
else:
    import gallery_optional


def _supplement(graph: CIRGraph) -> tuple[dict[str, Any], bytes | None, dict[str, Any] | None]:
    """Project an existing local source graph without asking a reader to validate it."""
    source_id = graph.graph_id
    with patch.dict(os.environ, {ENV_VAR: "none"}):
        result = export("gnn.model", graph, config=DEFAULTS)
    if result.tools or "gnn_validation" in result.data:
        raise ValueError("Unexpected reader in offline projection")
    diagnostics = [item.code for item in result.diagnostics]
    loss = result.loss.to_dict() if result.loss is not None else None
    emission = {
        "outcome": result.outcome.value,
        "diagnostics": diagnostics,
        "completion_required": graph.metadata.get("completion_required", []),
        "artifacts": [a.ref() for a in result.artifacts],
    }
    if loss is not None:
        emission["loss_report"] = content_hash(loss)
        emission["loss_codes"] = [item["code"] for item in loss["items"]]
    if not result.outcome.succeeded:
        if result.artifacts:
            raise ValueError("Unexpected output from an unsuccessful projection")
        emission["reasons"] = result.reasons
        return emission, None, loss
    if (
        result.outcome is not Outcome.OK_WITH_WARNINGS
        or "GC-GNN-020" not in diagnostics
        or result.cir is None
        or result.cir.graph_id != source_id
        or len(result.artifacts) != 1
        or loss is None
    ):
        raise ValueError("Expected an unvalidated projection of the measured source")
    data = result.artifact("model.gnn.md").data
    emission["unspecified"] = [
        line[2:].partition(":")[0]
        for line in data.decode().splitlines()
        if line.startswith("# ")
        and line.endswith(": unspecified (completion required before execution)")
    ]
    return emission, data, loss


class _Bundle:
    """Resolve the same digest tables as --include-models before creating any files."""

    def __init__(self, models: dict[str, Any]) -> None:
        self.models = models
        self.files: dict[str, bytes] = {}

    def add(self, path: str, data: bytes) -> str:
        if path in self.files:
            raise ValueError(f"Duplicate gallery path: {path}")
        self.files[path] = data
        return path

    def file(self, directory: str, ref: dict[str, str]) -> str:
        entry = self.models["files"][ref["hash"]]
        if entry["encoding"] == "utf-8":
            data = entry["data"].encode()
        elif entry["encoding"] == "base64":
            data = base64.b64decode(entry["data"], validate=True)
        else:
            raise ValueError("Unknown gallery file encoding")
        if sha256_bytes(data) != ref["hash"]:
            raise ValueError("Gallery file hash mismatch")
        return self.add(f"{directory}/{check_name(ref['name'])}", data)

    def graph(self, path: str, key: str) -> str:
        graph = self.models["cir"][key]
        cir = CIRGraph.from_dict(graph)
        if cir.graph_id != key or graph != {"graph_id": key, **cir.content()}:
            raise ValueError("Unexpected gallery CIR content")
        # The Markdown emitter iterates model parameters in their original order.
        return self.add(path, (json.dumps(graph, indent=2, allow_nan=False) + "\n").encode())

    def loss(self, directory: str, stage: dict[str, Any], connector: str | None = None) -> str:
        key = stage.get("loss_report")
        report = self.models["loss_reports"].get(key)
        if (
            report is None
            or content_hash(report) != key
            or (connector is not None and report["connector"] != connector)
            or ("operation" in stage and report["direction"] != stage["operation"])
            or [item["code"] for item in report["items"]] != stage.get("loss_codes")
            or any(ref not in stage.get("artifacts", []) for ref in report["sidecars"])
        ):
            raise ValueError("Inconsistent gallery loss report or sidecar")
        return self.add(f"{directory}/loss.json", pretty_json(report).encode())

    def projection(
        self, directory: str, key: str, measured: dict[str, Any] | None
    ) -> dict[str, Any]:
        folder = f"{directory}/gnn"
        origin = "gallery" if measured is not None else "supplemental"
        path: str | None
        if measured is not None:
            emission = measured
            (markdown,) = emission["artifacts"]
            path = self.file(folder, markdown)
            loss = self.loss(folder, emission)
        else:
            graph = CIRGraph.from_dict(self.models["cir"][key])
            emission, data, report = _supplement(graph)
            path = self.add(f"{folder}/model.gnn.md", data) if data is not None else None
            loss = self.add(f"{folder}/loss.json", pretty_json(report).encode()) if report else None

        status = emission["outcome"]
        if path:
            block = self.files[path].decode().partition("## StateSpaceBlock")[2].split("## ", 1)[0]
            if not block.strip():
                status = "empty_state_space"
            elif any(emission[k] for k in ("completion_required", "unspecified", "loss_codes")):
                status = "partial"
            else:
                status = "unvalidated"
        record = {
            "source": directory,
            "cir_graph_id": key,
            "reader": "disabled",
            "validated": False,
            "origin": origin,
            "status": status,
            "export": emission,
        }
        return {
            "origin": origin,
            "status": status,
            "file": path,
            "loss": loss,
            "record": self.add(f"{folder}/export.json", pretty_json(record).encode()),
        }

    def source(self, directory: str, case: dict[str, Any]) -> dict[str, Any]:
        (ref,) = case["input"]
        key = case["cir"]["graph_id"] if "cir" in case else case.get("cir_graph_id")
        source: dict[str, Any] = {
            "source": directory,
            "input": self.file(f"{directory}/input", ref),
            "cir": self.graph(f"{directory}/source.cir.json", key) if key else None,
        }
        if not key:
            source["projection"] = {"status": "inapplicable", "reason": "No CIR was produced"}
        elif "gnn_export" in case or directory.startswith("examples/"):
            source["projection"] = self.projection(directory, key, case.get("gnn_export"))
        else:
            source["projection"] = {"status": "unmeasured", "reason": "No recorded GNN export"}
        return source

    def case(self, directory: str, case: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
        entry = {
            **source,
            "record": self.add(f"{directory}/case.json", pretty_json(case).encode()),
            "stages": [],
        }
        if "control" in case:
            (rejected,) = case["control"]["input"]
            entry["control_input"] = self.file(f"{directory}/control", rejected)
        # Native targets distinguish export and validation. Parcel has two separate
        # exports with the same filenames and different deadlines.
        steps = case.get("stages", [case]) + case.get("exports", [])
        connector = Path(directory).name if directory.startswith("examples/") else None
        for number, step in enumerate(steps, 1):
            operation = step.get("operation", "import" if "import" in step else "export")
            folder = f"{directory}/{number}-{check_name(operation)}"
            files = [self.file(f"{folder}/artifacts", ref) for ref in step.get("artifacts", [])]
            loss = self.loss(folder, step, connector)
            stage = {"operation": operation, "artifacts": files, "loss": loss}
            if number > 1 and "cir_graph_id" in step:
                stage["cir"] = self.graph(f"{folder}/model.cir.json", step["cir_graph_id"])
            entry["stages"].append(stage)
        return entry


def write_artifacts(
    root: Path, output: Path, report: dict[str, Any], models: dict[str, Any]
) -> None:
    """Write a checked native replay to a fresh directory. Publish its manifest last."""
    if output.is_symlink() or output.exists():
        raise FileExistsError("The gallery destination already exists")
    if output.resolve().is_relative_to(root):
        raise ValueError("Choose a new gallery directory outside the source tree")
    bundle = _Bundle(models)
    groups = {key: report[key] for key in ("roundtrips", "examples", "targets", "exports")}
    groups["parcel"] = {"pnml.petri": report["parcel"]}
    groups["modelica"] = {"modelica.linearize": report["modelica"]}
    cases = [
        (f"{group}/{check_name(name)}", name, case)
        for group, rows in groups.items()
        for name, case in rows.items()
    ]
    sources = {
        name: bundle.source(path, case) for path, name, case in cases if "source" not in case
    }
    entries = {
        path: bundle.case(path, case, sources[case.get("source", name)])
        for path, name, case in cases
    }
    declared = {p.stem for p in (root / "src/gnn_connector/data/manifests").glob("*.yaml")}
    native = {name for _, name, _ in cases} | set(report["controls"]) | {"gnn.model"}
    evidence = "docs/gallery-evidence.json"
    payload = (root / evidence).read_bytes()
    retained = json.loads(payload)
    reader_cases = retained["roundtrips"].keys() | retained["reader_cases"].keys()
    reader_only = reader_cases & (declared - native)
    optional_only = gallery_optional.read_record(root).keys() & (declared - native - reader_only)
    manifest = {
        "scope": "native",
        "connector_version": report["connector_version"],
        "gallery_evidence": {"path": evidence, "hash": sha256_bytes(payload)},
        "example_inputs": report["example_inputs"],
        "retained_records": report["retained_records"],
        "reader_only": sorted(reader_only),
        "optional_only": sorted(optional_only),
        "unmeasured": sorted(declared - native - reader_only - optional_only),
        "controls": report["controls"],
        "cases": entries,
        "sha256": {name: sha256_bytes(data) for name, data in bundle.files.items()},
    }
    bundle.add("manifest.json", pretty_json(manifest).encode())
    output.mkdir(mode=0o700)
    for name, data in bundle.files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
