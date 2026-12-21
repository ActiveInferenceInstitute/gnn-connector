# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Compare the first format export with a fresh export of its actual bytes."""

import json
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gnn_connector import export, import_
from gnn_connector.connectors.gnn_format import FIELD_MEANING, FORMATS
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import (
    FORMAT_COMMIT,
    FORMAT_PROFILE,
    FORMAT_VERSION,
    calendar_profile,
)
from gnn_connector.core.results import OperationResult
from gnn_connector.gnn_bridge.reader import gnn_identity, locate_interpreter
from gnn_connector.interfaces.api import get

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "examples/models/two_armed_bandit.gnn.md": {"flat"},
    "tests/corpus/gnn/desk_controls.gnn.md": {"factored"},
    "tests/corpus/gnn/instrument_needles.gnn.md": {"continuous", "factored"},
}
READER = {"version": FORMAT_VERSION, "commit": FORMAT_COMMIT}


def check_stage(result: OperationResult, *, reader: Mapping[str, str] = READER) -> None:
    if result.outcome is not Outcome.OK or result.loss is None or result.loss.items:
        raise ValueError(f"{result.operation} outcome {result.outcome.value}, loss {result.loss}")
    if not result.tools or any(
        tool.get("name") != "gnn" or any(tool.get(k) != v for k, v in reader.items())
        for tool in result.tools
    ):
        raise ValueError(f"{result.operation} lacks the exact reader identity")
    if result.connector == "gnn.format" and result.operation == "export":
        check = result.data.get("round_trip", {})
        fields = check.get("fields") or {}
        if (
            result.data.get("deterministic") is not True
            or check.get("parsed") is not True
            or check.get("errors")
            or fields.keys() != FIELD_MEANING.keys()
            or any(kept is not True for kept in fields.values())
        ):
            raise ValueError("the serializer or its parser did not preserve the measured fields")


def check_cycle(
    model: Path, kinds: set[str], fmt: str, directory: Path, *, reader: Mapping[str, str] = READER
) -> dict[str, str]:
    markdown = fmt == "markdown"
    connector = "gnn.model" if markdown else "gnn.format"
    params = {} if markdown else {"format": fmt}
    first = export(connector, model, params=params)
    check_stage(first, reader=reader)
    if first.inputs != [{"name": model.name, "hash": file_hash(model)}]:
        raise ValueError("the first export used a different input")
    (artifact,) = first.artifacts
    source = directory / artifact.name
    source.write_bytes(artifact.data)
    restored = import_(connector, source, params=params)
    check_stage(restored, reader=reader)
    if restored.inputs != [{"name": source.name, "hash": artifact.hash}]:
        raise ValueError("import did not consume the first artifact")
    for graph in (first.cir, restored.cir):
        if graph is None or not graph.metadata.get("gnn_validated"):
            raise ValueError("the model did not validate")
        if set(graph.metadata.get("model_kinds") or ()) != kinds:
            raise ValueError("unexpected model kinds")
    if get("gnn.model").compare(first.cir, restored.cir, Level.L2):
        raise ValueError("the structural or tensor projection changed")
    for key in ("model_parameters", "annotation", "gnn_section", "version_flags"):
        if first.cir.metadata[key] != restored.cir.metadata[key]:
            raise ValueError(f"the {key} field changed")
    if markdown and first.cir.metadata["sections"] != restored.cir.metadata["sections"]:
        raise ValueError("the Markdown sections changed")
    second = export(connector, restored.cir, params=params)
    check_stage(second, reader=reader)
    if first.loss != second.loss:
        raise ValueError("the export loss report changed after reimport")
    # Emitted Markdown carries the originating graph ID, which includes provenance.
    if not markdown and first.artifacts != second.artifacts:
        raise ValueError("the first export and re-export differ")
    (reexported,) = second.artifacts
    return {
        "first": artifact.hash,
        "imported": restored.inputs[0]["hash"],
        "reexported": reexported.hash,
    }


def measure_formats(reader: Mapping[str, str]) -> dict[str, Any]:
    interpreter = locate_interpreter()
    if not interpreter or interpreter.origin != "env" or gnn_identity(interpreter.python) != reader:
        profile = calendar_profile(reader["version"], reader["commit"])
        raise SystemExit(
            f"Explicitly select the exact {profile} reader at {reader['commit']} "
            "with GNN_CONNECTOR_GNN_PYTHON"
        )
    params = get("gnn.format").manifest.data["options"]["params"]
    if set(params["properties"]["format"]["enum"]) != set(FORMATS) or len(FORMATS) != 20:
        raise SystemExit("The manifest and the 20 format cases must agree")
    results = {}
    with TemporaryDirectory() as directory:
        for name, kinds in MODELS.items():
            hashes = {}
            for fmt in ("markdown", *FORMATS):
                try:
                    hashes[fmt] = check_cycle(
                        ROOT / name, kinds, fmt, Path(directory), reader=reader
                    )
                except ValueError as error:
                    raise SystemExit(f"{name}, {fmt}: {error}") from error
            results[name] = {"input": file_hash(ROOT / name), "artifacts": hashes}
    return results


def check_formats() -> None:
    report = {"profile": FORMAT_PROFILE, "reader": READER, "cases": measure_formats(READER)}
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    check_formats()
