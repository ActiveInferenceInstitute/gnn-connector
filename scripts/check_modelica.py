# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Replay the Tank dump offline, check local packages or run the pinned compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from gnn_connector import import_
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "examples/modelica/Tank.mo"
MEASUREMENT = MODEL.with_suffix(".linearization.json")
RUNS = ROOT / "tests/fixtures/modelica/runs.json"
PARAMS = {"dt": 0.25, "stop_time": 0.0}


def _check(path: Path, expected: str) -> None:
    if not path.is_file() or file_hash(path) != "sha256:" + expected:
        raise ValueError(f"missing file or SHA-256 mismatch for {path.name}")


def check_packages(directory: Path, pin: dict[str, Any]) -> list[str]:
    """Check local copies without installing packages or invoking the compiler."""
    if set(pin["packages"]) != {"omc", "omc-common", "libomc", "libomcsimulation"}:
        raise ValueError("incomplete OpenModelica package list")
    verified = []
    for package in pin["packages"].values():
        filename = Path(package["filename"]).name
        _check(directory / filename, package["sha256"])
        verified.append(filename)
    return sorted(verified)


def check_installation(pin: dict[str, Any]) -> None:
    if len(pin["runtime_files"]) != 5:
        raise ValueError("incomplete OpenModelica runtime file list")
    location = tools.locate("modelica", ROOT)
    if location is None:
        raise ValueError("set GNN_CONNECTOR_MODELICA to the pinned omc executable")
    compiler = Path(location.path).resolve()
    _check(compiler, pin["sha256"])
    prefix = compiler.parent.parent
    for name, expected in pin["runtime_files"].items():
        _check(prefix / name, expected)
    identity = tools.probe_identity("modelica", location)
    if not tools.matches_pin("modelica", identity, ROOT):
        raise ValueError("OpenModelica identity does not match the checkout pin")


def _projection(result: OperationResult) -> dict[str, Any]:
    if not result.outcome.succeeded or result.cir is None or result.loss is None:
        raise ValueError(f"OpenModelica import {result.outcome.value}: {result.reasons}")
    if result.data["source"] != "openmodelica-run":
        raise ValueError("the Tank source did not go through the compiler driver")
    graph = result.cir
    linear = graph.metadata["linearization"]
    return {
        **PARAMS,
        "source_hash": result.inputs[0]["hash"],
        "dump_hash": result.data["dump_hash"],
        "names": {k: result.data[k] for k in ("states", "inputs", "outputs")},
        "matrices": graph.metadata["modelica"]["continuous_matrices"],
        "operating_point": linear["operating_point"],
        "operating_point_provenance": linear["operating_point_provenance"],
        "sampled": {k: graph.nodes[f"d:{k}"].get("values") for k in ("F", "G", "H")},
        "loss_codes": [item.code for item in result.loss.items],
    }


def _compare(measured: dict[str, Any], expected: dict[str, Any]) -> None:
    # The published measurement predates the disclosure of the missing output offset.
    # Check every original value and loss in order, plus the current disclosure.
    expected = {
        **expected,
        "loss_codes": [*expected["loss_codes"], "LOSS-MODELICA-OUTPUT-OFFSET-ASSUMED"],
        "operating_point_provenance": {
            "x0": "openmodelica-dump",
            "u0": "openmodelica-dump",
            "y0": "assumed-zero",
        },
    }
    if measured != expected:
        changed = sorted(
            k for k in measured.keys() | expected.keys() if measured.get(k) != expected.get(k)
        )
        raise ValueError("Tank measurement changed in " + ", ".join(changed))


def check_replay(pin: dict[str, Any]) -> dict[str, Any]:
    """Run the Tank driver with the recorded lease in place of a compiler process."""
    expected = json.loads(MEASUREMENT.read_bytes())
    store = tools.RunStore.load(RUNS, "modelica")
    compiler = "OpenModelica " + pin["version"]
    if (
        store.extra.get("distribution") != pin["distribution"]
        or store.extra.get("executable_sha256") != "sha256:" + pin["sha256"]
        or store.identity != {"exit_code": 0, "stdout": compiler + "\n", "stderr": ""}
        or type(store.identity["exit_code"]) is not int
    ):
        raise ValueError("recorded compiler does not match the checkout pin")
    if len(store.runs) != 1:
        raise ValueError("expected one recorded Tank run")
    (run,) = store.runs
    if type(run.exit_code) is not int:
        raise ValueError("expected an integer exit status")
    # This driver ends with getErrorString(). A zero exit alone can mask a failed load.
    if run.exit_code == 0 and (run.stdout.strip() != '""' or run.stderr):
        raise ValueError("unexpected compiler diagnostics in the recorded run")
    if run.binary_files or set(run.files) - {"linearized_model.mo"}:
        raise ValueError("unexpected recorded output")

    def replay(call: tools.ToolCall) -> LeaseRecord:
        if call.tool != store.tool:
            raise ValueError("unexpected tool during Tank replay")
        if call.purpose == "run":
            inputs = tuple(
                (name, file_hash(call.cwd / name)) for name in ("model.mo", "linearize.mos")
            )
            if run.inputs != inputs or call.inputs != inputs:
                raise ValueError("recorded inputs differ from the Tank source or driver")
            if call.argv[1:] != ("linearize.mos",) or call.outputs != ("linearized_model.mo",):
                raise ValueError("unexpected Tank driver arguments or outputs")
        lease = store.serve(call)
        if lease is None:
            raise ValueError("no matching recorded call for the Tank driver")
        return lease

    # An absent executable makes it impossible to attest a local installation on replay.
    with TemporaryDirectory() as directory:
        location = tools.Location(str(Path(directory) / "omc"), "replay")
        with (
            patch.object(tools, "locate", return_value=location),
            patch.object(tools, "execute", replay),
        ):
            result = import_("modelica.linearize", MODEL, params=PARAMS, config=DEFAULTS)
    projection = _projection(result)
    if result.data["tool"]["origin"] != "replay" or result.data["tool"]["matches_pin"]:
        raise ValueError("unexpected live tool identity during Tank replay")
    measured = {**projection, "compiler": compiler}
    _compare(measured, expected)
    return measured


def measure() -> dict[str, Any]:
    """Run the public import path on the self-contained example."""
    result = import_("modelica.linearize", MODEL, params=PARAMS, config=DEFAULTS)
    projection = _projection(result)
    if not result.data["tool"]["matches_pin"]:
        raise ValueError("the linearization did not use the pinned compiler")
    return {**projection, "compiler": "OpenModelica " + result.data["tool"]["version"]}


def check_live(pin: dict[str, Any]) -> dict[str, Any]:
    expected = json.loads(MEASUREMENT.read_text())
    _check(MODEL, expected["source_hash"].removeprefix("sha256:"))
    check_installation(pin)
    measured = measure()
    _compare(measured, expected)
    # A declaration scan accepts this input, but the Modelica keyword is not a legal name.
    with TemporaryDirectory() as directory:
        invalid = Path(directory) / "Tank.mo"
        invalid.write_text(MODEL.read_text().replace("inflow", "flow"))
        rejected = import_("modelica.linearize", invalid, config=DEFAULTS)
        if (
            rejected.outcome is not Outcome.FAILED
            or rejected.cir is not None
            or not any(d.code == "GC-MODELICA-004" for d in rejected.diagnostics)
        ):
            raise ValueError("invalid Tank source did not produce the expected compiler failure")
    return measured


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--replay", action="store_true", help="verify the saved dump without omc")
    command.add_argument("--packages", type=Path, help="verify four local .deb files and exit")
    command.add_argument("--live", action="store_true", help="check the installation and run omc")
    args = parser.parse_args()
    pin = tools.read_pin("modelica", ROOT)
    if not pin:
        parser.exit(1, "missing or unreadable .github/modelica-pin.json\n")
    try:
        if args.replay:
            report = {"replayed_linearization": check_replay(pin)}
        elif args.packages:
            report = {"verified_packages": check_packages(args.packages, pin)}
        else:
            report = {
                "verified_linearization": check_live(pin),
                "invalid_source": "GC-MODELICA-004",
            }
        print(json.dumps(report, indent=2, sort_keys=True))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Modelica check failed: {exc}\n")
