"""Qualify calendar-reader exports on the committed two-action discrete model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gnn_connector import export
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.reader_profile import (
    ACCEPTED_CALENDAR_COMMIT,
    CALENDAR_COMMIT,
    CALENDAR_PROFILE,
    DEC15_CALENDAR_COMMIT,
    MATRIX_CALENDAR_COMMIT,
    SENSING_CALENDAR_COMMIT,
    qualified_calendar_reader,
)
from gnn_connector.gnn_bridge.reader import gnn_identity, locate_interpreter
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples/models/two_armed_bandit.gnn.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the measured export receipt")
    args = parser.parse_args()
    interpreter = locate_interpreter()
    identity = gnn_identity(interpreter.python) if interpreter else None
    if not identity or not qualified_calendar_reader(
        identity.get("version", ""), identity.get("commit")
    ):
        raise SystemExit("Select the qualified VCS-installed reader with GNN_CONNECTOR_GNN_PYTHON")
    results = {}
    for path in sorted(MANIFEST_DIR.glob("*.yaml")):
        manifest = load_manifest(path)
        if CALENDAR_PROFILE not in manifest.data.get("gnn", {}).get("profiles", []):
            continue
        result = export(manifest.id, SAMPLE)
        if not result.outcome.succeeded or not result.artifacts or result.loss is None:
            raise SystemExit(f"{manifest.id}: {result.outcome.value}: {result.reasons}")
        if not any(all(tool.get(k) == v for k, v in identity.items()) for tool in result.tools):
            raise SystemExit(f"{manifest.id}: missing the authenticated reader identity")
        results[manifest.id] = {
            "outcome": result.outcome.value,
            "artifacts": [a.ref() for a in result.artifacts],
            "loss_codes": sorted({item.code for item in result.loss.items}),
        }
    if not results:
        raise SystemExit("No connectors declared the calendar reader profile")
    receipt = {
        "profile": CALENDAR_PROFILE,
        "reader": identity,
        "fixture": SAMPLE.relative_to(ROOT).as_posix(),
        "input_sha256": sha256_bytes(SAMPLE.read_bytes()),
        "exports": results,
    }
    receipts = {
        DEC15_CALENDAR_COMMIT: "calendar-reader-dec15.json",
        SENSING_CALENDAR_COMMIT: "calendar-reader-sensing.json",
        MATRIX_CALENDAR_COMMIT: "calendar-reader-matrix.json",
        CALENDAR_COMMIT: "calendar-reader.json",
        ACCEPTED_CALENDAR_COMMIT: "calendar-reader-main.json",
    }
    expected = ROOT / "docs/manuscript" / receipts[identity["commit"]]
    if args.write:
        expected.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    elif json.loads(expected.read_text()) != receipt:
        raise SystemExit("Calendar-reader measurements differ from the committed receipt")
    print(f"{len(results)} exports verified against the qualified calendar reader.")


if __name__ == "__main__":
    main()
