# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check the published gallery against the executable examples and installed manifests."""

import base64
import json
import os
import re
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts import gallery_index
from scripts.check_eventb import example as eventb_example
from scripts.connector_gallery import NATIVE, ROOT, measure
from scripts.gallery_index import update

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.hashing import content_hash, sha256_bytes
from gnn_connector.gnn_bridge.reader import ENV_VAR, gnn_identity, locate_interpreter
from gnn_connector.interfaces import api
from gnn_connector.registry.manifest import MANIFEST_DIR, ConnectorManifest, load_manifest
from gnn_connector.runtime import tools


def test_gallery_spdx_markers_belong_to_their_own_headers() -> None:
    prefix = "SPDX-"
    copyright_tag = f"{prefix}FileCopyrightText:"
    license_tag = f"{prefix}License-Identifier:"
    owner = f"{copyright_tag} 2026 Active Inference Institute"
    source = Path(gallery_index.__file__).read_text(encoding="utf-8").splitlines()
    assert source[:2] == [f"# {owner}", f"# {license_tag} Apache-2.0"]
    assert [line for line in source if copyright_tag in line or license_tag in line] == source[:2]
    page = (ROOT / "docs/gallery-index.md").read_text(encoding="utf-8").splitlines()
    assert page[:2] == [f"<!-- {owner} -->", f"<!-- {license_tag} CC-BY-4.0 -->"]


def test_gallery_covers_exactly_the_installed_manifests() -> None:
    page = (ROOT / "docs/gallery-index.md").read_text(encoding="utf-8")
    manifests = sorted(MANIFEST_DIR.glob("*.yaml"))
    rows = [line for line in page.splitlines() if line.startswith("| [`")]
    assert [line.split("`")[1] for line in rows] == [p.stem for p in manifests]
    for row, path in zip(rows, manifests, strict=True):
        manifest = load_manifest(path)
        assert (
            path.read_bytes()
            == (ROOT / "src/gnn_connector/data/manifests" / path.name).read_bytes()
        )
        assert f"[`{manifest.id}`](../src/gnn_connector/data/manifests/{path.name})" in row
        fields = [c.strip() for c in row.split("|")]
        assert fields[2:5] == [manifest.family, manifest.status, ", ".join(manifest.directions)]
        verified = manifest.data["upstream"].get("verified")
        assert fields[5] == ("—" if verified is None else str(verified).lower())
    evidence = {row.split("`")[1]: row.split("|")[-2].strip() for row in rows}
    unmeasured = sum(value.startswith("Unmeasured") for value in evidence.values())
    assert f"**{unmeasured} unmeasured**" in page
    assert evidence["nwb.ingest"] == "Unmeasured"
    assert evidence["aadl.model"] == "[Import](#file-imports)"
    assert evidence["opcua.nodeset"].startswith("[Import](#file-imports)")
    assert evidence["darwincore.occ"].startswith("[Ingest](#local-observations)")
    for name in ("opcua.observe", "gbif.occ"):
        assert evidence[name] == "Unmeasured · [Separate tests](#separate-checks)"
    assert "Source only" in evidence["modelica.linearize"]
    assert "Admission only" in evidence["storm.check"]
    assert "Structural" in evidence["eventb.machine"]
    assert "unavailable" in evidence["tapaal.net"]
    assert "Query record" in evidence["tapaal.net"]
    assert "Import" in evidence["pnml.petri"]
    assert "Lean failure" in evidence["gnn.format"]
    assert "Stan receipt" in evidence["gnn.render"]
    assert "Reference" in evidence["neo4j.cypher"]


def test_new_manifest_does_not_acquire_measurements(monkeypatch) -> None:
    # Exercise the renderer with an extra declaration, without registering or running anything.
    manifests = gallery_index._manifests(ROOT)
    extra = ConnectorManifest(
        {
            **next(m.data for m in manifests if m.id == "sysml.v2.text"),
            "id": "test.unmeasured",
            "display_name": "Example | local observation",
            "safety_class": "S1",
            "directions": ["ingest"],
        }
    )
    monkeypatch.setattr(gallery_index, "_manifests", lambda root: [*manifests, extra])
    data = (ROOT / "docs/gallery-evidence.json").read_bytes()
    page = gallery_index.render(ROOT, json.loads(data), sha256_bytes(data))
    assert f"has {len(manifests) + 1} manifests" in page
    row = next(line for line in page.splitlines() if "[`test.unmeasured`]" in line)
    assert row.count("|") == 7 and row.endswith("| Unmeasured |")
    assert "Example &#124; local observation" in row


def test_gallery_replays_models_and_losses_without_external_tools(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_VAR, "disabled-by-gallery")
    monkeypatch.setattr(tools, "execute", lambda *args: pytest.fail("unexpected tool launch"))
    report = measure(include_models=True)
    models = report.pop("models")
    assert report == measure()
    assert os.environ[ENV_VAR] == "disabled-by-gallery"
    update(ROOT, report)
    with pytest.raises(ValueError, match="without replaying"):
        update(tmp_path, report, write=True)
    assert not list(tmp_path.iterdir())
    assert str(ROOT) not in json.dumps([report, models])
    for name, file in models["files"].items():
        data = (
            base64.b64decode(file["data"], validate=True)
            if file["encoding"] == "base64"
            else file["data"].encode()
        )
        assert sha256_bytes(data) == name
    for digest, loss in models["loss_reports"].items():
        assert digest == content_hash(loss)
        assert all(sidecar["hash"] in models["files"] for sidecar in loss["sidecars"])
    for connector, fixture in NATIVE.items():
        case = report["roundtrips"][connector]
        source = models["files"][case["input"][0]["hash"]]
        assert source["data"].encode() == (ROOT / fixture).read_bytes()
        graph_id = case["cir"]["graph_id"]
        graph = CIRGraph.from_dict(models["cir"][graph_id])
        assert graph.graph_id == graph_id == case["stages"][0]["cir_graph_id"]
        assert len(graph.nodes) == case["cir"]["nodes"]
        assert len(graph.edges) == case["cir"]["edges"]
        markdown = case["gnn_export"]
        assert markdown["outcome"] == "ok_with_warnings"
        assert markdown["diagnostics"] == ["GC-GNN-020"]
        assert "## StateSpaceBlock" in models["files"][markdown["artifacts"][0]["hash"]]["data"]
        for stage in case["stages"]:
            loss = models["loss_reports"][stage["loss_report"]]
            assert [item["code"] for item in loss["items"]] == stage["loss_codes"]
            if stage["operation"] == "import":
                graph = CIRGraph.from_dict(models["cir"][stage["cir_graph_id"]])
                assert graph.graph_id == stage["cir_graph_id"]
            assert all(item["hash"] in models["files"] for item in stage["artifacts"])
    assert report["roundtrips"]["dot.graph"]["gnn_export"]["unspecified"] == ["A", "B", "C", "D"]
    for case in [*report["exports"].values(), *report["targets"].values()]:
        assert all(item["hash"] in models["files"] for item in case["artifacts"])
    assert report["exports"]["prism.export"]["validation"] == "unavailable"
    vehicle, _ = eventb_example("vehicle")
    assert report["targets"]["eventb.machine"]["input"] == [vehicle.ref()]
    assert report["controls"]["dot.graph"]["outcome"] == "refused"
    assert report["controls"]["dot.graph"]["artifacts"] == []
    assert report["controls"]["storm.check"]["jani_pomdp"] == "unsupported"
    assert report["controls"]["storm.check"]["disabled"] == "unavailable"
    assert "d:F" not in {
        n["id"] for n in models["cir"][report["modelica"]["cir"]["graph_id"]]["nodes"]
    }
    assert report["modelica"]["loss_codes"] == ["LOSS-MODELICA-EQUATIONS"]
    original = json.loads((ROOT / "docs/manuscript/evidence.json").read_bytes())
    refusal = original["refusal"]
    limit = report["controls"]["dot.graph"]
    for key in ("model", "operation", "max_nodes", "reasons", "outcome", "artifacts"):
        assert limit[key] == refusal[key]
    assert limit["estimate"] == refusal["estimate"]["nodes"]
    for name, published in original["cases"].items():
        actual = report["roundtrips"][name]
        assert actual["input"] == published["input"]
        for stage, expected in zip(actual["stages"], published["stages"], strict=True):
            assert stage["artifacts"] == expected["artifacts"]
            assert models["loss_reports"][stage["loss_report"]]["items"] == expected["loss"]


def test_gallery_matches_recorded_query_inputs_without_running_an_engine(monkeypatch) -> None:
    monkeypatch.setattr(tools, "execute", lambda *args: pytest.fail("unexpected tool launch"))
    report = measure(include_models=True)
    models = report.pop("models")
    parcel = report["parcel"]
    assert parcel["import"] == "ok" and parcel["loss_codes"] == []
    assert parcel["input"][0]["hash"] in models["files"]
    graph = CIRGraph.from_dict(models["cir"][parcel["cir"]["graph_id"]])
    assert graph.graph_id == parcel["cir"]["graph_id"]
    assert [case["params"]["deadline"] for case in parcel["exports"]] == [1, 2]
    for case in parcel["exports"]:
        assert case["loss_codes"] == ["LOSS-TAPAAL-PROBABILITIES"]
        assert all(a["hash"] in models["files"] for a in case["artifacts"])
    update(ROOT, report)
    page = (ROOT / "docs/gallery-index.md").read_text()
    assert "| `parcel.pnml` | 1 | true | true |" in page
    assert "| `parcel.pnml` | 2 | true | false |" in page
    assert "| `order_to_cash.bpmn` | 48 | true | true |" in page
    parcel["exports"][0]["artifacts"][0]["hash"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="VerifyTAPN"):
        update(ROOT, report)


def test_gallery_links_resolve_offline() -> None:
    page = (ROOT / "docs/gallery-index.md").read_text(encoding="utf-8")
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text())
    sdist = settings["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    for item in (
        "docs/gallery-index.md",
        "scripts/gallery_index.py",
        "scripts/connector_gallery.py",
        "scripts/gallery_examples.py",
        "examples/gallery/inputs.yaml",
    ):
        assert item in sdist
    for name in ("docs/README.md", "docs/gallery.md"):
        assert "](gallery-index.md)" in (ROOT / name).read_text()
    links = re.findall(r"\]\(([^)]+)\)", page)
    assert links
    for name in sdist:
        if name.startswith(("examples/", "tests/corpus/")):
            assert f"../{name}" in links, name
    for link in links:
        if link.startswith("#"):
            assert link[1:] in {
                heading.lower().replace(" ", "-")
                for heading in re.findall(r"^##+ (.+)$", page, re.MULTILINE)
            }, link
        else:
            target = (ROOT / "docs" / link).resolve()
            assert target.is_relative_to(ROOT) and target.is_file(), link
            assert any(target.is_relative_to(ROOT / name) for name in sdist), link


@pytest.mark.gnn
def test_pinned_gallery_matches_every_retained_field() -> None:
    reader = locate_interpreter(ROOT)
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_bytes())
    if not reader or (gnn_identity(reader.python) or {}).get("commit") != pin["commit"]:
        pytest.skip("requires the pinned gallery reader")
    connector = api.get("jani.model")
    with patch.object(connector, "admit", wraps=connector.admit) as admission:
        report = measure(gnn=True, include_models=True)
    # A CIR-only replay would skip reader identity in round-trip admission.
    requests = [call.args[0] for call in admission.call_args_list]
    assert {
        r.direction
        for r in requests
        if r.gnn_commit == pin["commit"] and r.gnn_version == pin["tag"].removeprefix("v")
    } == {"export", "import"}
    models = report.pop("models")
    case = report["roundtrips"]["jani.model"]
    assert case["gnn_validated"] and case["level"] == "L2"
    assert case["input"][0]["hash"] in models["files"]
    assert report["targets"]["jani.model"]["input"][0]["hash"] in models["files"]
    assert CIRGraph.from_dict(models["cir"][case["cir"]["graph_id"]]).metadata["gnn_validated"]
    assert case["stages"][-1]["cir_graph_id"] in models["cir"]
    assert models["loss_reports"][case["loss_report"]]["connector"] == "gnn.model"
    formats = report["reader_cases"]["gnn.format"]
    assert formats["json"]["pass"] and formats["json"]["level"] == "L1"
    assert not formats["lean"]["pass"] and formats["lean"]["outcome"] == "failed"
    assert [d["field"] for d in formats["lean"]["differences"]] == ["variables"]
    assert "LOSS-GNN-FORMAT-VARIABLES" in formats["lean"]["stages"][0]["loss_codes"]
    for fmt in formats.values():
        first, restored = fmt["stages"]
        assert fmt["reimported"][0]["hash"] == first["artifacts"][0]["hash"]
        assert restored["cir_graph_id"] in models["cir"]
        assert fmt["deterministic"] and fmt["gnn_validated"]
    stan = report["reader_cases"]["gnn.render"]
    assert stan["receipt_matches_artifacts"] and stan["source"]["hash"] in models["files"]
    assert all(a["hash"] in models["files"] for a in stan["artifacts"])
    assert stan["artifacts"][-1]["name"] == "render_receipt.json"
    update(ROOT, report)


def test_gallery_rejects_drift_without_rewriting_evidence() -> None:
    path = ROOT / "docs/gallery-evidence.json"
    original = path.read_bytes()
    report = json.loads(original)
    report["roundtrips"]["dot.graph"]["stages"][0]["loss_codes"] = []
    with pytest.raises(ValueError, match="Stale gallery-evidence"):
        update(ROOT, report)
    report = json.loads(original)
    report["exports"]["neo4j.cypher"]["artifacts"][0]["hash"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="cypher reference"):
        update(ROOT, report)
    report = json.loads(original)
    report["retained_records"]["docs/manuscript/reference-readers.json"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="distributed records"):
        update(ROOT, report)
    report = json.loads(original)
    report["reader"]["commit"] = "0" * 40
    with pytest.raises(ValueError, match="pinned revision"):
        update(ROOT, report)
    report = json.loads(original)
    report["targets"]["jani.model"]["comparison"]["exact"] = False
    with pytest.raises(ValueError, match="JANI comparison"):
        update(ROOT, report)
    report = json.loads(original)
    report["reader_cases"]["gnn.format"]["lean"]["reimported"][0]["hash"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="pinned lean comparison"):
        update(ROOT, report)
    assert path.read_bytes() == original
