# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Bind a successful Step 11 probe response to one request and its UTF-8 outputs."""

import json
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Any

from gnn_connector.core.schemas import validator

RECEIPT_NAME = "render_receipt.json"


def verify_render(response: dict[str, Any], framework: str, filename: str, source: bytes) -> None:
    """Raise ValueError before publication if the response cannot account for this render."""
    problem = next(validator("gnn-render").iter_errors(response), None)
    if problem:
        location = "/".join(map(str, problem.absolute_path)) or "response"
        raise ValueError(f"invalid GNN render response at {location}")

    receipt = response["receipt"]
    config = receipt["configuration"]
    if response["framework"] != framework or config["frameworks"] != [framework]:
        raise ValueError("GNN render framework differs from the request")
    if config["pomdp_processing_available"] != (
        receipt["processing_type"] == "POMDP-aware rendering"
    ):
        raise ValueError("GNN render processing type differs from the configuration")
    # Core hashes the sorted JSON with standard separators, including spaces.
    digest = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if receipt["receipt_identity"]["config_sha256"] != digest:
        raise ValueError("GNN render configuration digest differs from the receipt")

    name = f"<input>/{filename}"
    file = receipt["file_results"].get(name)
    if not file or file["source_identity"] != {"path": name, "sha256": sha256(source).hexdigest()}:
        raise ValueError("GNN render receipt describes a different source")
    verdict = file["framework_results"].get(framework)
    if not verdict:
        raise ValueError("GNN render receipt describes a different framework")
    if response["message"] != verdict.get("message") or response["warnings"] != verdict.get(
        "warnings", []
    ):
        raise ValueError("GNN render diagnostics differ from the receipt")

    root = PurePosixPath(PurePosixPath(filename).stem)
    directory = root / framework
    base = f"<output>/{root}"
    target = f"<output>/{directory}"
    if (
        file.get("base_output_dir", base) != base
        or file.get("output_directory", base) != base
        or file.get("summary_file", f"{base}/processing_summary.json")
        != f"{base}/processing_summary.json"
        or verdict.get("output_directory", target) != target
    ):
        raise ValueError("GNN render output directory differs from the request")

    actual = {}
    names = {RECEIPT_NAME}
    for artifact in response["artifacts"]:
        path = PurePosixPath(artifact["path"])
        if (
            path.as_posix() != artifact["path"]
            or "\\" in artifact["path"]
            or ".." in path.parts
            or directory not in path.parents
            or path.name.casefold() in names
        ):
            raise ValueError("GNN render output has an unexpected path or duplicate filename")
        names.add(path.name.casefold())
        digest = sha256(artifact["text"].encode()).hexdigest()
        if artifact["sha256"] != digest:
            raise ValueError("GNN render output bytes differ from the probe digest")
        actual[f"<output>/{path}"] = digest

    identities = verdict["artifact_identities"]
    if (
        len(identities) != len(actual)
        or set(verdict["output_files"]) != actual.keys()
        or {item["path"]: item["sha256"] for item in identities} != actual
    ):
        raise ValueError("GNN render outputs differ from the receipt")
