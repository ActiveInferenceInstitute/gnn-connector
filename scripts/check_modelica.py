# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check local vendor packages or reproduce the pinned Tank linearization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gnn_connector import import_
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "examples/modelica/Tank.mo"
MEASUREMENT = MODEL.with_suffix(".linearization.json")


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


def measure() -> dict[str, Any]:
    """Run the public import path on the self-contained example."""
    params = {"dt": 0.25, "stop_time": 0.0}
    result = import_("modelica.linearize", MODEL, params=params, config=DEFAULTS)
    if not result.outcome.succeeded or result.cir is None or result.loss is None:
        raise ValueError(f"OpenModelica import {result.outcome.value}: {result.reasons}")
    if result.data["source"] != "openmodelica-run" or not result.data["tool"]["matches_pin"]:
        raise ValueError("the linearization did not use the pinned compiler")
    graph = result.cir
    return {
        **params,
        "compiler": "OpenModelica " + result.data["tool"]["version"],
        "source_hash": result.inputs[0]["hash"],
        "dump_hash": result.data["dump_hash"],
        "names": {k: result.data[k] for k in ("states", "inputs", "outputs")},
        "matrices": graph.metadata["modelica"]["continuous_matrices"],
        "operating_point": graph.metadata["linearization"]["operating_point"],
        "sampled": {k: graph.nodes[f"d:{k}"].get("values") for k in ("F", "G", "H")},
        "loss_codes": [item.code for item in result.loss.items],
    }


def check_live(pin: dict[str, Any]) -> dict[str, Any]:
    expected = json.loads(MEASUREMENT.read_text())
    _check(MODEL, expected["source_hash"].removeprefix("sha256:"))
    check_installation(pin)
    measured = measure()
    if measured != expected:
        changed = sorted(
            k for k in measured.keys() | expected.keys() if measured.get(k) != expected.get(k)
        )
        raise ValueError("Tank measurement changed in " + ", ".join(changed))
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
    command.add_argument("--packages", type=Path, help="verify four local .deb files and exit")
    command.add_argument("--live", action="store_true", help="check the installation and run omc")
    args = parser.parse_args()
    pin = tools.read_pin("modelica", ROOT)
    if not pin:
        parser.exit(1, "missing or unreadable .github/modelica-pin.json\n")
    try:
        if args.packages:
            report = {"verified_packages": check_packages(args.packages, pin)}
        else:
            report = {
                "verified_linearization": check_live(pin),
                "invalid_source": "GC-MODELICA-004",
            }
        print(json.dumps(report, indent=2, sort_keys=True))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Modelica check failed: {exc}\n")
