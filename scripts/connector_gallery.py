# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Replay public round trips and distinguish file checks from engine results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from gnn_connector import ModelSource, __version__, export, roundtrip, validate_target
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.outcomes import Outcome
from gnn_connector.gnn_bridge.reader import gnn_identity, locate_interpreter

ROOT = Path(__file__).resolve().parents[1]
NATIVE = {
    "dot.graph": "tests/corpus/tools/graphviz_appendix_e.dot",
    "graphml.graph": "tests/corpus/tools/networkx_style_lab.graphml",
    "bpmn.process": "examples/bpmn/order_to_cash.bpmn",
    "sysml.v2.text": "examples/sysml/vehicle.sysml",
}


def _reader() -> dict[str, str]:
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_text())
    reader = locate_interpreter(ROOT)
    identity = gnn_identity(reader.python) if reader else None
    expected = {"version": pin["tag"].removeprefix("v"), "commit": pin["commit"]}
    if not identity or any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("gallery --gnn requires the pinned reader from ./run.sh gnn-env")
    return expected


def measure(*, gnn: bool = False) -> dict[str, Any]:
    fixtures = NATIVE.copy()
    report: dict[str, Any] = {"connector_version": __version__, "roundtrips": {}, "targets": {}}
    if gnn:
        report["reader"] = _reader()
        fixtures["jani.model"] = "examples/models/two_armed_bandit.gnn.md"
    for connector, fixture in fixtures.items():
        result = roundtrip(connector, ROOT / fixture, config=DEFAULTS)
        if not result.outcome.succeeded or not result.data.get("pass"):
            raise ValueError(f"{connector} round trip failed: {result.reasons}")
        report["roundtrips"][connector] = {
            "fixture": fixture,
            "input": result.inputs,
            "outcome": result.outcome.value,
            "pass": result.data["pass"],
            "level": result.data["level_achieved"],
            "differences": result.data["differences"],
            "stages": [
                {
                    "operation": stage["operation"],
                    "outcome": stage["outcome"],
                    "loss_codes": [item["code"] for item in stage["loss"]["items"]],
                    "artifacts": stage["artifacts"],
                }
                for stage in result.data["stages"]
            ],
        }
        if connector == "jani.model":
            checked = validate_target(connector, result.artifact("model.jani"), config=DEFAULTS)
            if checked.outcome is not Outcome.OK or not checked.data["comparison"]["equal"]:
                raise ValueError(f"JANI transition check failed: {checked.reasons}")
            report["targets"][connector] = {
                "outcome": checked.outcome.value,
                "input": checked.inputs,
                "comparison": checked.data["comparison"],
            }

    for connector, source, artifact, params in (
        ("eventb.machine", "sysml.v2.text", "VehicleExample.zip", {}),
        (
            "tapaal.net",
            "bpmn.process",
            "model.xml",
            {"durations": [{"transition": "Timer_restock", "min": 1, "max": 3}], "deadline": 48},
        ),
    ):
        model = ModelSource(ROOT / fixtures[source], source)
        emitted = export(connector, model, params=params, config=DEFAULTS)
        if not emitted.outcome.succeeded or emitted.loss is None:
            raise ValueError(f"{connector} export failed: {emitted.reasons}")
        checked = validate_target(connector, emitted.artifact(artifact), config=DEFAULTS)
        if connector == "tapaal.net":
            valid = checked.outcome is Outcome.UNAVAILABLE and checked.data.get("structure_valid")
        else:
            valid = checked.outcome is Outcome.OK
        if not valid:
            raise ValueError(f"{connector} structure check failed: {checked.reasons}")
        report["targets"][connector] = {
            "source": source,
            "params": params,
            "export": emitted.outcome.value,
            "loss_codes": [item.code for item in emitted.loss.items],
            "artifacts": [a.ref() for a in emitted.artifacts],
            "input": checked.inputs,
            "outcome": checked.outcome.value,
            "structure_valid": valid,
            "structure": checked.data["structure"],
            "scope": checked.data.get("tool") or "structural checks only",
            "reasons": checked.reasons,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gnn", action="store_true", help="include the pinned bandit to JANI check"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(measure(gnn=args.gnn), indent=2, sort_keys=True))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
