"""Qualify calendar-reader exports on the committed two-action discrete model."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from gnn_connector import __version__, export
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
RECEIPT_PRODUCER = "2026.12.12"
# All five readers produced the same bandit Markdown for each of these
# Connector versions. Check raw bytes independently of the banner comparison.
MARKDOWN_DIGESTS = {
    "2026.12.12": "sha256:0ad1564e6f24ea82f9a2462e13066915ca2015f3b24d887a19677afc55f83cec",
    "2026.12.16": "sha256:74616dff39631fa66127b6ca954a125cbcf54d7f66053beeed59f2111e1196e7",
}


def check_raw_digest(version: str, digest: str) -> None:
    if version not in MARKDOWN_DIGESTS or digest != MARKDOWN_DIGESTS[version]:
        raise ValueError(f"Unrecognized bandit Markdown for Connector {version}: {digest}")


def check_markdown(data: bytes, graph_id: str, recorded: str) -> str:
    """Verify the current producer line and all bytes of the recorded Markdown."""
    lines = data.splitlines(keepends=True)
    current = f"# Emitted by gnn-connector {__version__} from CIR {graph_id}\n".encode()
    if len(lines) < 3 or lines[2] != current:
        raise ValueError("Unexpected Markdown producer or source graph")
    # Only this line names the producer. Never rewrite the artifact or an
    # occurrence of the version in the model's own content.
    lines[2] = f"# Emitted by gnn-connector {RECEIPT_PRODUCER} from CIR {graph_id}\n".encode()
    measured = sha256_bytes(b"".join(lines))
    if measured != recorded:
        raise ValueError("Markdown differs from the recorded model beyond its producer version")
    return measured


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the measured export receipt")
    args = parser.parse_args()
    if args.write and __version__ != RECEIPT_PRODUCER:
        raise SystemExit(f"Only Connector {RECEIPT_PRODUCER} can write its calendar receipts")
    interpreter = locate_interpreter()
    identity = gnn_identity(interpreter.python) if interpreter else None
    if not identity or not qualified_calendar_reader(
        identity.get("version", ""), identity.get("commit")
    ):
        raise SystemExit("Select the qualified VCS-installed reader with GNN_CONNECTOR_GNN_PYTHON")
    results = {}
    markdown = None
    for path in sorted(MANIFEST_DIR.glob("*.yaml")):
        manifest = load_manifest(path)
        if CALENDAR_PROFILE not in manifest.data.get("gnn", {}).get("profiles", []):
            continue
        result = export(manifest.id, SAMPLE)
        if not result.outcome.succeeded or not result.artifacts or result.loss is None:
            raise SystemExit(f"{manifest.id}: {result.outcome.value}: {result.reasons}")
        if not result.tools or not all(
            all(tool.get(k) == v for k, v in identity.items()) for tool in result.tools
        ):
            raise SystemExit(f"{manifest.id}: missing the authenticated reader identity")
        if manifest.id == "gnn.model" and result.cir is not None:
            (artifact,) = result.artifacts
            markdown = artifact, result.cir.graph_id
        results[manifest.id] = {
            "outcome": result.outcome.value,
            "artifacts": [a.ref() for a in result.artifacts],
            "loss_codes": sorted({item.code for item in result.loss.items}),
        }
    if len(results) != 6 or markdown is None:
        raise SystemExit("Expected six calendar exports including gnn.model")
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
    else:
        archived = json.loads(expected.read_text())
        artifact, graph_id = markdown
        recorded = archived["exports"]["gnn.model"]["artifacts"][0]["hash"]
        comparison = deepcopy(receipt)
        try:
            check_raw_digest(__version__, artifact.hash)
            check_raw_digest(RECEIPT_PRODUCER, recorded)
            measured = check_markdown(artifact.data, graph_id, recorded)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        comparison["exports"]["gnn.model"]["artifacts"][0]["hash"] = measured
        if comparison != archived:
            raise SystemExit("Calendar-reader measurements differ from the committed receipt")
        print(f"Markdown from Connector {__version__} {artifact.hash}")
        print(f"Verified Markdown from Connector {RECEIPT_PRODUCER} {measured}")
    print(f"{len(results)} exports verified against the qualified calendar reader.")


if __name__ == "__main__":
    main()
