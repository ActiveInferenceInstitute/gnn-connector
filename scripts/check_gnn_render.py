# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Measure the explicit Step 11 profile without running generated programs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gnn_connector import export
from gnn_connector.connectors.gnn_render import FRAMEWORKS
from gnn_connector.connectors.gnn_render_receipt import RECEIPT_NAME
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import content_hash, file_hash, sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import RENDER_COMMIT, RENDER_PROFILE, RENDER_VERSION
from gnn_connector.core.results import OperationResult
from gnn_connector.gnn_bridge.emit import emit_gnn
from gnn_connector.interfaces.api import get

ROOT = Path(__file__).resolve().parents[1]
READER = {"version": RENDER_VERSION, "commit": RENDER_COMMIT}
BANDIT = "examples/models/two_armed_bandit.gnn.md"
DESK = "tests/corpus/gnn/desk_controls.gnn.md"
NEEDLES = "tests/corpus/gnn/instrument_needles.gnn.md"
# These sets describe the three measured files, not all models of each kind.
RENDERED = {
    BANDIT: {
        "activeinference_jl",
        "bnlearn",
        "discopy",
        "jax",
        "numpyro",
        "pymdp",
        "pytorch",
        "rxinfer",
        "stan",
    },
    DESK: {"activeinference_jl", "discopy", "jax", "numpyro", "pymdp", "pytorch", "stan"},
    NEEDLES: {"jax"},
}
RENDER_REFUSALS = {(BANDIT, "thrml"), (DESK, "bnlearn"), (DESK, "rxinfer"), (DESK, "thrml")}


def check_result(result: OperationResult, framework: str, expected: Outcome) -> dict[str, Any]:
    if result.outcome is not expected:
        raise ValueError(f"expected {expected}, got {result.outcome} {result.reasons}")
    # Kind-level refusals stop before there is a renderer or a tool record.
    admission = expected is Outcome.UNSUPPORTED and result.data.get("status") != "unsupported"
    if not admission and (
        not result.tools
        or any(
            tool.get("name") != "gnn" or any(tool.get(k) != v for k, v in READER.items())
            for tool in result.tools
        )
        or result.data.get("framework") != framework
    ):
        raise ValueError("render lacks the requested framework or reader identity")
    if expected is Outcome.UNSUPPORTED:
        if (
            result.artifacts
            or not result.reasons
            or not result.reasons[0].startswith("unsupported-")
        ):
            raise ValueError("expected an explicit refusal without outputs")
        stage = "admission" if admission else "render"
        return {"outcome": expected.value, "reason": result.reasons[0], "stage": stage}
    if (
        result.cir is None
        or result.data.get("producer_commit_verified") is not True
        or result.data.get("receipt_matches_artifacts") is not True
        or result.data.get("response_schema") != "gnn-connector/gnn-render/v1"
    ):
        raise ValueError("missing verified render response")
    if result.loss is None or result.loss.items or result.loss.resolved_level() is not Level.L0:
        raise ValueError("expected a render-only loss report without dropped items")
    outputs, report = result.artifacts[:-1], result.artifact(RECEIPT_NAME)
    if not outputs or result.artifacts[-1] is not report:
        raise ValueError("expected outputs followed by the render receipt")
    receipt = json.loads(report.data)
    source = sha256_bytes(emit_gnn(result.cir).encode())
    file = receipt["file_results"]["<input>/model.gnn.md"]
    config = json.dumps(receipt["configuration"], sort_keys=True).encode()
    if (
        receipt != result.data["receipt"]
        or receipt["configuration"]["frameworks"] != [framework]
        or "sha256:" + receipt["receipt_identity"]["config_sha256"] != sha256_bytes(config)
        or "sha256:" + file["source_identity"]["sha256"] != source
    ):
        raise ValueError("the receipt does not describe the requested render")
    # Check the bytes that actually reached the public API independently of
    # the probe's check, including both files of a multi-artifact render.
    paths = result.data["artifact_paths"]
    actual = {}
    for path, item in zip(paths, outputs, strict=True):
        if item.name != Path(path).name:
            raise ValueError("published output name differs from the receipt")
        actual[f"<output>/{path}"] = item.hash
    verdict = file["framework_results"][framework]
    identities = verdict["artifact_identities"]
    if (
        len(actual) != len(outputs)
        or len(actual) != len(identities)
        or sorted(actual) != sorted(verdict["output_files"])
        or actual != {row["path"]: "sha256:" + row["sha256"] for row in identities}
    ):
        raise ValueError("published output bytes or paths differ from the receipt")
    return {
        "outcome": expected.value,
        "source": source,
        "configuration": receipt["receipt_identity"]["config_sha256"],
        "artifacts": [artifact.ref() for artifact in result.artifacts],
        "loss_report": content_hash(result.loss.to_dict()),
        "warnings": [diagnostic.message for diagnostic in result.diagnostics],
    }


def check_case(name: str, framework: str, directory: Path) -> dict[str, Any]:
    model = ROOT / name
    params = {"framework": framework}
    result = export("gnn.render", model, params=params)
    should_run = framework in RENDERED[name] or (name, framework) in RENDER_REFUSALS
    if should_run and result.inputs != [{"name": model.name, "hash": file_hash(model)}]:
        raise ValueError("the render used a different input")
    if framework not in RENDERED[name]:
        refusal = check_result(result, framework, Outcome.UNSUPPORTED)
        if (refusal["stage"] == "render") != ((name, framework) in RENDER_REFUSALS):
            raise ValueError("the refusal came from a different stage")
        return refusal
    expected = Outcome.OK_WITH_WARNINGS if (name, framework) == (BANDIT, "rxinfer") else Outcome.OK
    first = check_result(result, framework, expected)
    repeated = export("gnn.render", result.cir, params=params)
    if (
        check_result(repeated, framework, expected) != first
        or repeated.artifacts != result.artifacts
    ):
        raise ValueError("rendering the same graph changed its evidence")

    source = directory / "model.gnn.md"
    source.write_bytes(emit_gnn(result.cir).encode())
    restored = export("gnn.render", source, params=params)
    second = check_result(restored, framework, expected)
    # Reimport records a new graph origin. The source and receipt can change.
    if (
        restored.inputs != [{"name": source.name, "hash": first["source"]}]
        or restored.artifacts[:-1] != result.artifacts[:-1]
        or second["configuration"] != first["configuration"]
        or second["loss_report"] != first["loss_report"]
        or second["warnings"] != first["warnings"]
    ):
        raise ValueError("rendered files, configuration, warnings or losses changed after reimport")
    return {"first": first, "reloaded": second}


def check_renders() -> None:
    from check_gnn_formats import MODELS, measure_formats

    formats = measure_formats(READER)
    declared = get("gnn.render").manifest.data["options"]["params"]["properties"]["framework"]
    if (
        set(declared["enum"]) != set(FRAMEWORKS)
        or len(FRAMEWORKS) != 12
        or MODELS.keys() != RENDERED.keys()
    ):
        raise SystemExit("the render cases must match the manifest and format models")
    renders = {}
    with TemporaryDirectory() as directory:
        for name in MODELS:
            renders[name] = {}
            for framework in FRAMEWORKS:
                try:
                    renders[name][framework] = check_case(name, framework, Path(directory))
                except (ValueError, KeyError) as exc:
                    raise SystemExit(f"{name}, {framework}: {exc}") from exc
    print(
        json.dumps(
            {
                "profile": RENDER_PROFILE,
                "reader": READER,
                "response_schema": "gnn-connector/gnn-render/v1",
                "formats": formats,
                "renders": renders,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    check_renders()
