# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Reader identity, format fidelity and render receipts at the public API boundary."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from gnn_connector import admit, export, import_, roundtrip
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors import gnn_reader, gnn_render
from gnn_connector.connectors.gnn_format import FIELD_MEANING
from gnn_connector.core.admission import AdmissionRequest, evaluate
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import FORMAT_PROFILE, MATRIX_CALENDAR_COMMIT
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.gnn_bridge import reader
from gnn_connector.gnn_bridge.emit import emit_gnn
from gnn_connector.gnn_bridge.reader import (
    ENV_VAR,
    GNNInterpreter,
    GNNReadResult,
    gnn_identity,
    locate_interpreter,
)
from gnn_connector.interfaces.api import ModelSource, get
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest
from gnn_connector.runtime.lease import LeaseRecord

ROOT = Path(__file__).resolve().parents[2]
BANDIT = ROOT / "examples/models/two_armed_bandit.gnn.md"
FORMAT_READER = {"version": "2026.12.16", "commit": "6a271c7e7c0554b77aea8deba30a9a62c203170e"}


def _selected():
    interpreter = locate_interpreter()
    return gnn_identity(interpreter.python) if interpreter else None


@pytest.fixture
def pinned_reader():
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_text())
    expected = {"version": pin["tag"].removeprefix("v"), "commit": pin["commit"]}
    if _selected() != expected:
        pytest.skip("requires the default ./run.sh gnn-env reader")
    return expected


@pytest.mark.gnn
def test_format_reexport_keeps_the_actual_reader_and_first_artifact(tmp_path, pinned_reader):
    first = export("gnn.format", BANDIT, params={"format": "json"})
    assert first.outcome is Outcome.OK
    (artifact,) = first.artifacts
    path = tmp_path / artifact.name
    path.write_bytes(artifact.data)
    restored = import_("gnn.format", path, params={"format": "json"})
    assert restored.outcome is Outcome.OK and restored.inputs[0]["hash"] == artifact.hash
    second = export("gnn.format", restored.cir, params={"format": "json"})
    assert second.outcome is Outcome.OK and second.artifacts == first.artifacts
    for result in (first, restored, second):
        assert result.loss is not None and not result.loss.items
        assert result.tools and all(
            {key: tool[key] for key in pinned_reader} == pinned_reader for tool in result.tools
        )


@pytest.mark.gnn
def test_pinned_lean_reports_loss_of_symbolic_dimension_and_time(pinned_reader):
    result = roundtrip("gnn.format", BANDIT, params={"format": "lean"})
    assert result.outcome is Outcome.FAILED and not result.data["pass"]
    assert [diff["field"] for diff in result.data["differences"]] == ["variables"]
    first, restored = result.data["stages"]
    assert first["data"]["deterministic"] is True
    assert restored["inputs"][0]["hash"] == first["artifacts"][0]["hash"]
    assert {loss["code"] for loss in first["loss"]["items"]} == {
        "LOSS-GNN-FORMAT-DESCRIPTIONS",
        "LOSS-GNN-FORMAT-PARAMETER-SECTIONS",
        "LOSS-GNN-FORMAT-TIME",
        "LOSS-GNN-FORMAT-VARIABLES",
        "LOSS-GNN-FORMAT-VERSION",
    }


@pytest.mark.gnn
def test_pinned_render_binds_source_configuration_and_all_outputs(tmp_path, pinned_reader):
    params = {"framework": "stan"}
    first = export("gnn.render", BANDIT, params=params)
    assert first.outcome is Outcome.OK
    repeated = export("gnn.render", first.cir, params=params)
    assert repeated.artifacts == first.artifacts
    source = tmp_path / "model.gnn.md"
    source.write_bytes(emit_gnn(first.cir).encode())
    second = export("gnn.render", source, params=params)
    assert second.outcome is Outcome.OK
    assert first.artifacts[:-1] == second.artifacts[:-1]
    assert first.loss.items == second.loss.items == []
    for result in (first, repeated, second):
        assert result.data["receipt_matches_artifacts"] is True
        receipt = json.loads(result.artifact("render_receipt.json").data)
        assert receipt == result.data["receipt"]
        config = json.dumps(receipt["configuration"], sort_keys=True).encode()
        assert receipt["receipt_identity"]["config_sha256"] == sha256(config).hexdigest()
        file = receipt["file_results"]["<input>/model.gnn.md"]
        assert (
            file["source_identity"]["sha256"] == sha256(emit_gnn(result.cir).encode()).hexdigest()
        )
        verdict = file["framework_results"]["stan"]
        paths = ["<output>/" + path for path in result.data["artifact_paths"]]
        assert len(paths) == 2 and sorted(paths) == sorted(verdict["output_files"])
        assert {item["path"]: item["sha256"] for item in verdict["artifact_identities"]} == {
            path: sha256(artifact.data).hexdigest()
            for path, artifact in zip(paths, result.artifacts[:-1], strict=True)
        }


@pytest.mark.parametrize("defect", ["directory", "unread", "unlisted", "duplicate", "digest"])
def test_render_receipt_requires_the_exact_output_set(monkeypatch, defect):
    path = "<output>/model.gnn/pymdp/example.py"
    item = {"path": path, "sha256": sha256(b"example").hexdigest()}
    verdict = {"artifact_identities": [item], "output_files": [path]}
    if defect == "directory":
        item["path"] = "<output>/elsewhere/example.py"
    elif defect == "unread":
        extra = "<output>/model.gnn/pymdp/other.py"
        verdict["output_files"].append(extra)
        verdict["artifact_identities"].append({**item, "path": extra})
    elif defect == "unlisted":
        verdict["output_files"] = []
    elif defect == "duplicate":
        verdict["artifact_identities"].append(item)
    else:
        item["sha256"] = "0" * 64
    file = {"framework_results": {"pymdp": verdict}}
    payload = {
        "status": "success",
        "artifacts": [{"path": path.removeprefix("<output>/"), "text": "example"}],
        "receipt": {"file_results": {"<input>/model.gnn.md": file}},
    }
    monkeypatch.setattr(gnn_render, "locate_interpreter", lambda: object())
    monkeypatch.setattr(
        gnn_render, "run_render_probe", lambda *_: GNNReadResult(Outcome.OK, payload)
    )
    result = get("gnn.render").export(CIRGraph())
    assert result.data["receipt_matches_artifacts"] is False


def test_calendar_readers_are_scoped_by_manifest_version_and_commit():
    def admission(name, version, commit):
        request = AdmissionRequest(name, "export", gnn_version=version, gnn_commit=commit)
        return evaluate(get(name).manifest, request, missing_tools=[]).outcome

    for name in ("gnn.model", "gnn.format", "gnn.render", "dot.graph", "jani.model"):
        for version, commit, allowed in (
            ("2026.12.12", MATRIX_CALENDAR_COMMIT, {"gnn.model", "dot.graph"}),
            ("2026.12.16", FORMAT_READER["commit"], {"gnn.model", "gnn.format"}),
            ("2026.12.16", MATRIX_CALENDAR_COMMIT, set()),
            ("2026.12.12", FORMAT_READER["commit"], set()),
            ("2026.12.16", None, set()),
            ("2026.12.16", "0" * 40, set()),
            ("2026.12.17", FORMAT_READER["commit"], set()),
        ):
            assert admission(name, version, commit) is (
                Outcome.OK if name in allowed else Outcome.UNAVAILABLE
            )
    for version, expected in (
        ("5.3.9", Outcome.UNAVAILABLE),
        ("5.4.0", Outcome.OK),
        ("6.0.0", Outcome.OK),
        ("7.0.0", Outcome.UNAVAILABLE),
    ):
        assert admission("gnn.format", version, None) is expected


def test_format_profile_only_extends_the_declared_manifests():
    readers = {
        m.id
        for m in map(load_manifest, MANIFEST_DIR.glob("*.yaml"))
        if FORMAT_PROFILE in m.data.get("gnn", {}).get("profiles", [])
    }
    assert readers == {"gnn.model", "gnn.format"}
    manifest = get("gnn.format").manifest.data
    assert manifest["manifest_version"] == "0.1"
    assert not schema_errors("connector-manifest", manifest)
    assert schema_errors("connector-manifest", {**manifest, "manifest_version": "0.2"})
    for profiles in ([FORMAT_PROFILE, FORMAT_PROFILE], ["core-2026-12-16"]):
        gnn = {**manifest["gnn"], "profiles": profiles}
        assert schema_errors("connector-manifest", {**manifest, "gnn": gnn})


def test_calendar_raw_digest_is_bound_to_the_connector_version():
    from scripts.check_calendar_reader import MARKDOWN_DIGESTS, check_raw_digest

    for version, other in (("2026.12.12", "2026.12.16"), ("2026.12.16", "2026.12.12")):
        check_raw_digest(version, MARKDOWN_DIGESTS[version])
        with pytest.raises(ValueError):
            check_raw_digest(version, MARKDOWN_DIGESTS[other])
        with pytest.raises(ValueError):
            check_raw_digest("2026.12.17", MARKDOWN_DIGESTS[version])


def test_different_producer_cannot_overwrite_calendar_receipts(monkeypatch, tmp_path):
    from scripts import check_calendar_reader

    monkeypatch.setattr(check_calendar_reader, "ROOT", tmp_path)
    monkeypatch.setattr(check_calendar_reader, "__version__", "2026.12.16")
    monkeypatch.setattr(sys, "argv", ["check_calendar_reader.py", "--write"])
    with pytest.raises(SystemExit, match=r"Only Connector 2026\.12\.12"):
        check_calendar_reader.main()
    assert not list(tmp_path.iterdir())


def test_calendar_receipt_allows_only_the_measured_producer_line():
    from scripts.check_calendar_reader import check_markdown

    from gnn_connector import __version__

    graph_id = "sha256:" + "a" * 64
    document = (
        f"# Model\n\n# Emitted by gnn-connector {__version__} from CIR {graph_id}\n\n"
        f"## ModelAnnotation\nKeep {__version__} in the text.\n"
    ).encode()
    historical = document.replace(__version__.encode(), b"2026.12.12", 1)
    digest = "sha256:" + sha256(historical).hexdigest()
    check_markdown(document, graph_id, digest)
    for changed in (
        document.replace(__version__.encode(), b"2026.12.17", 1),
        document.replace(b"Keep", b"Change"),
        document.replace(b"aaa", b"bbb", 1),
        document + b"\n",
    ):
        with pytest.raises(ValueError):
            check_markdown(changed, graph_id, digest)
    with pytest.raises(ValueError):
        check_markdown(document, graph_id, "sha256:" + "0" * 64)


def test_format_reader_requires_an_explicit_matching_installation(monkeypatch, tmp_path):
    monkeypatch.setenv(ENV_VAR, "selected-python")
    monkeypatch.setattr(gnn_reader, "gnn_identity", lambda _: FORMAT_READER)
    monkeypatch.setattr(
        gnn_reader, "locate_interpreter", lambda: GNNInterpreter("selected-python", "project-venv")
    )
    assert admit("gnn.model", "import").outcome is Outcome.UNAVAILABLE
    assert admit("gnn.format", "export").outcome is Outcome.UNAVAILABLE
    monkeypatch.setattr(gnn_reader, "locate_interpreter", locate_interpreter)
    for identity in (
        None,
        {**FORMAT_READER, "commit": None},
        {**FORMAT_READER, "commit": "0" * 40},
    ):
        monkeypatch.setattr(gnn_reader, "gnn_identity", lambda _, value=identity: value)
        assert import_("gnn.format", tmp_path / "missing.json").outcome is Outcome.UNAVAILABLE
        assert export("gnn.format", CIRGraph()).outcome is Outcome.UNAVAILABLE


def test_native_markdown_emission_still_works_without_a_reader(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "none")
    result = export("gnn.model", CIRGraph())
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert [item.code for item in result.diagnostics] == ["GC-GNN-020"]
    assert not result.tools
    assert admit("gnn.model", "import").outcome is Outcome.UNAVAILABLE
    assert admit("gnn.format", "export").outcome is Outcome.UNAVAILABLE


@pytest.mark.parametrize("mode", ["--import-format", "--export-format", "--render"])
def test_probe_identity_cannot_change_after_admission(monkeypatch, mode):
    monkeypatch.setenv(ENV_VAR, "selected-python")
    monkeypatch.setattr(reader, "gnn_identity", lambda _: FORMAT_READER)
    payload = json.dumps({"gnn": {**FORMAT_READER, "commit": "0" * 40}}).encode()
    lease = LeaseRecord([], "selected-python", 0, 1, None, None, False, stdout=payload)
    monkeypatch.setattr(reader, "_run_probe", lambda *_: lease)
    result = reader.run_format_probe([mode, "example"])
    assert result.outcome is Outcome.UNAVAILABLE
    assert "identity" in result.reasons[0]


def test_format_gate_rejects_partial_measurements_and_unidentified_tools():
    from scripts.check_gnn_formats import check_stage

    fields = dict.fromkeys(FIELD_MEANING, True)
    check = {"parsed": True, "fields": fields}
    result = OperationResult(
        "export",
        "gnn.format",
        Outcome.OK,
        data={"deterministic": True, "round_trip": check},
        tools=[{"name": "gnn", **FORMAT_READER}],
        loss=LossReport("gnn.format", "export", Level.L1),
    )
    check_stage(result)
    for name in FIELD_MEANING:
        del fields[name]
        with pytest.raises(ValueError, match="measured fields"):
            check_stage(result)
        fields[name] = False
        with pytest.raises(ValueError, match="measured fields"):
            check_stage(result)
        fields[name] = True
    result.tools.append({"name": "gnn", "commit": None, "version": None})
    with pytest.raises(ValueError, match="reader identity"):
        check_stage(result)


@pytest.mark.gnn
def test_new_reader_does_not_admit_rendering_or_prior_calendar_exports():
    if _selected() != FORMAT_READER:
        pytest.skip("select the explicit format reader")
    for source in (None, ModelSource.gnn(CIRGraph()), BANDIT):
        assert admit("gnn.render", "export", model=source).outcome is Outcome.UNAVAILABLE
    assert export("dot.graph", BANDIT).outcome is Outcome.UNAVAILABLE
    assert export("gnn.model", BANDIT).outcome is Outcome.OK


@pytest.mark.gnn
@pytest.mark.parametrize(
    "model",
    [
        BANDIT,
        ROOT / "tests/corpus/gnn/desk_controls.gnn.md",
        ROOT / "tests/corpus/gnn/instrument_needles.gnn.md",
    ],
)
def test_lean_preserves_the_first_serialization(model, tmp_path):
    from scripts.check_gnn_formats import MODELS, check_cycle

    if _selected() != FORMAT_READER:
        pytest.skip("select the explicit format reader")
    hashes = check_cycle(model, MODELS[model.relative_to(ROOT).as_posix()], "lean", tmp_path)
    assert hashes["first"] == hashes["imported"] == hashes["reexported"]
