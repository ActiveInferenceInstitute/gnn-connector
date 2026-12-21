# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Verify the leased Step 11 response against the exact request and returned bytes."""

import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from gnn_connector import admit, export
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors import gnn_reader
from gnn_connector.connectors.gnn_render_receipt import verify_render
from gnn_connector.core.admission import AdmissionRequest, evaluate
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import FORMAT_COMMIT, calendar_profile
from gnn_connector.gnn_bridge import probe, reader
from gnn_connector.interfaces.api import get
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest
from gnn_connector.runtime.lease import LeaseRecord

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "<input>/model.gnn.md"
PIN = json.loads((ROOT / ".github/gnn-pin.json").read_text())
READER = {"version": PIN["tag"].removeprefix("v"), "commit": PIN["commit"]}
RENDER_READER = {"version": "2026.12.16", "commit": "ae1b3f5279896616e54c1963496c3c57d9bdee7e"}
PROFILE = "core-2026-12-16-render"


@pytest.mark.parametrize("commit", [None, FORMAT_COMMIT, RENDER_READER["commit"]])
def test_probe_matches_the_public_model_writer_even_without_a_verified_origin(monkeypatch, commit):
    identity = {**RENDER_READER, "commit": commit}
    writer = SimpleNamespace(gnn_identity=lambda: identity)
    monkeypatch.setitem(sys.modules, "gnn.model_record", writer)
    dist = SimpleNamespace(
        version=RENDER_READER["version"],
        read_text=lambda _: json.dumps({"vcs_info": {"commit_id": RENDER_READER["commit"]}}),
    )
    monkeypatch.setattr(probe.metadata, "distribution", lambda _: dist)
    assert probe.gnn_identity() == identity


def test_composed_reader_cannot_stand_in_for_a_calendar_model_writer(monkeypatch):
    monkeypatch.setitem(sys.modules, "gnn.model_record", None)
    dist = SimpleNamespace(
        version=RENDER_READER["version"],
        read_text=lambda _: json.dumps({"vcs_info": {"commit_id": RENDER_READER["commit"]}}),
    )
    monkeypatch.setattr(probe.metadata, "distribution", lambda _: dist)
    assert probe.gnn_identity() == {"version": RENDER_READER["version"], "commit": None}


@pytest.mark.parametrize("commit", [FORMAT_COMMIT, None])
def test_alternate_calendar_installation_cannot_render_a_graph_in_hand(monkeypatch, commit):
    monkeypatch.setenv(reader.ENV_VAR, sys.executable)
    identity = {**RENDER_READER, "commit": commit}
    monkeypatch.setattr(gnn_reader, "gnn_identity", lambda _: identity)
    result = export("gnn.render", CIRGraph())
    assert result.outcome is Outcome.UNAVAILABLE and not result.artifacts
    assert PROFILE in result.reasons[0]
    assert ("commit" if commit is None else "core-2026-12-16-formats") in result.reasons[0]


def test_render_profile_requires_the_measured_version_and_revision():
    accepted = {
        m.id
        for m in map(load_manifest, MANIFEST_DIR.glob("*.yaml"))
        if PROFILE in m.data.get("gnn", {}).get("profiles", [])
    }
    assert accepted == {"gnn.model", "gnn.format", "gnn.render"}
    assert calendar_profile(**RENDER_READER) == PROFILE
    for identity in (
        {**RENDER_READER, "version": "2026.12.17"},
        {**RENDER_READER, "commit": FORMAT_COMMIT},
        {**RENDER_READER, "commit": None},
        {**RENDER_READER, "commit": "0" * 40},
    ):
        request = AdmissionRequest(
            "gnn.render", "export", gnn_version=identity["version"], gnn_commit=identity["commit"]
        )
        result = evaluate(get("gnn.render").manifest, request, missing_tools=[])
        assert result.outcome is Outcome.UNAVAILABLE


@pytest.mark.parametrize("origin", ["env", "current", "project-venv"])
def test_render_profile_requires_explicit_selection(monkeypatch, origin):
    monkeypatch.setenv(reader.ENV_VAR, sys.executable)
    monkeypatch.setattr(gnn_reader, "gnn_identity", lambda _: RENDER_READER)
    monkeypatch.setattr(
        gnn_reader, "locate_interpreter", lambda: reader.GNNInterpreter(sys.executable, origin)
    )
    for connector in ("gnn.model", "gnn.format", "gnn.render"):
        expected = Outcome.OK if origin == "env" else Outcome.UNAVAILABLE
        assert admit(connector, "export").outcome is expected


@pytest.mark.gnn
def test_installed_render_reports_the_available_producer_identity():
    interpreter = reader.locate_interpreter()
    identity = reader.gnn_identity(interpreter.python) if interpreter else None
    if not identity or (identity != RENDER_READER and identity["version"] != "5.4.0"):
        pytest.skip("select the exact render profile or the legacy 5.4.0 reader")
    model = ROOT / "examples/models/two_armed_bandit.gnn.md"
    if identity == RENDER_READER:
        assert export("dot.graph", model).outcome is Outcome.UNAVAILABLE
    result = export("gnn.render", model, params={"framework": "stan"})
    assert result.outcome is Outcome.OK and result.tools
    assert result.data["producer_commit_verified"] is bool(identity["commit"])
    assert result.data["receipt_matches_artifacts"] is True
    assert all({k: tool[k] for k in identity} == identity for tool in result.tools)


def response(source, framework):
    """A single-source success after removal of volatile Core fields."""
    directory = f"model.gnn/{framework}"
    text = "print('example')\n"
    digest = sha256(text.encode()).hexdigest()
    path = f"{directory}/model.py"
    output = f"<output>/{path}"
    verdict = {
        "success": True,
        "message": "Rendered",
        "warnings": [],
        "output_directory": f"<output>/{directory}",
        "output_files": [output],
        "artifact_identities": [{"path": output, "sha256": digest}],
    }
    file = {
        "overall_success": True,
        "base_output_dir": "<output>/model.gnn",
        "source_identity": {"path": SOURCE, "sha256": sha256(source.read_bytes()).hexdigest()},
        "framework_results": {framework: verdict},
    }
    config = {
        "frameworks": [framework],
        "strict_validation": True,
        "strict_framework_success": True,
        "verbose": False,
        "pomdp_processing_available": True,
        "options": {},
    }
    receipt = {
        "processing_type": "POMDP-aware rendering",
        "target_directory": "<input>",
        "receipt_identity": {
            "config_sha256": sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        },
        "configuration": config,
        "file_results": {SOURCE: file},
        "total_files": 1,
        "successful_files": 1,
        "failed_files": 0,
        "unsupported_files": 0,
        "total_framework_attempts": 1,
        "successful_framework_renderings": 1,
        "total_framework_renderings": 1,
        "unsupported_framework_count": 0,
        "framework_success_rate": 100.0,
        "framework_coverage_rate": 100.0,
        "failed_framework_renderings": [],
        "unsupported_framework_renderings": [],
    }
    return {
        "schema": "gnn-connector/gnn-render/v1",
        "gnn": READER.copy(),
        "framework": framework,
        "returned": True,
        "status": "success",
        "unsupported": False,
        "message": verdict["message"],
        "warnings": [],
        "artifacts": [{"path": path, "text": text, "sha256": digest}],
        "receipt": receipt,
    }


@pytest.fixture
def render(monkeypatch):
    """Keep the real command and identity checks, substituting only the child."""
    monkeypatch.setenv(reader.ENV_VAR, sys.executable)
    monkeypatch.setattr(reader, "gnn_identity", lambda _: READER)
    monkeypatch.setattr(gnn_reader, "gnn_identity", lambda python: reader.gnn_identity(python))

    def run(change):
        def child(args, interpreter):
            mode, framework, filename = args
            assert mode == "--render" and framework == "pymdp"
            command = [interpreter.python, "-I", str(reader.PROBE), *args]
            payload = response(Path(filename), framework)
            change(payload, command)
            return LeaseRecord(
                command,
                interpreter.python,
                0,
                1,
                None,
                None,
                False,
                stdout=json.dumps(payload).encode(),
            )

        monkeypatch.setattr(reader, "_run_probe", child)
        return export("gnn.render", CIRGraph())

    return run


@pytest.mark.parametrize("returned", [True, 0])
def test_verified_success_keeps_core_bytes(render, returned):
    expected = []

    def record(payload, command):
        payload["returned"] = returned
        expected.append(payload["artifacts"][0]["text"].encode())
        expected.append((json.dumps(payload["receipt"], indent=1, sort_keys=True) + "\n").encode())

    result = render(record)
    assert result.outcome is Outcome.OK and result.data["receipt_matches_artifacts"]
    assert [a.data for a in result.artifacts] == expected
    assert result.data["response_schema"] == "gnn-connector/gnn-render/v1"
    assert result.data["producer_commit_verified"] is True
    assert result.tools == [{"name": "gnn", **READER, "interpreter": "env"}]


def test_version_only_reader_cannot_claim_a_verified_revision(render, monkeypatch):
    identity = {"version": "5.4.0", "commit": None}
    monkeypatch.setattr(reader, "gnn_identity", lambda _: identity)
    result = render(lambda payload, command: payload.update(gnn=identity))
    assert result.outcome is Outcome.OK and result.data["receipt_matches_artifacts"]
    assert result.tools[0]["commit"] is None
    assert result.data["producer_commit_verified"] is False


@pytest.mark.parametrize("changes", [{"content": "changed"}, {"name": "other.py"}])
def test_render_qualification_rechecks_the_published_outputs(render, monkeypatch, changes):
    from scripts.check_gnn_render import check_result

    monkeypatch.setattr(reader, "gnn_identity", lambda _: RENDER_READER)
    result = render(lambda payload, command: payload.update(gnn=RENDER_READER))
    check_result(result, "pymdp", Outcome.OK)
    result.artifacts[0] = replace(result.artifacts[0], **changes)
    with pytest.raises(ValueError, match="output"):
        check_result(result, "pymdp", Outcome.OK)


@pytest.mark.parametrize("status", ["unsupported", "failed"])
def test_render_refusal_retains_the_reason(render, status):
    def refuse(payload, command):
        payload.update(
            status=status,
            returned=False,
            unsupported=status == "unsupported",
            artifacts=[],
            message="No support for these dimensions",
        )

    result = render(refuse)
    assert result.outcome is Outcome(status)
    assert not result.artifacts and result.reasons == ["No support for these dimensions"]


def test_render_qualification_rejects_a_refusal_from_another_reader(render):
    from scripts.check_gnn_render import check_result

    def refuse(payload, command):
        payload.update(
            status="unsupported",
            unsupported=True,
            returned=False,
            artifacts=[],
            message="unsupported-example: these dimensions are unavailable",
        )

    result = render(refuse)
    assert result.outcome is Outcome.UNSUPPORTED
    with pytest.raises(ValueError, match="reader identity"):
        check_result(result, "pymdp", Outcome.UNSUPPORTED)


def _verdict(payload):
    file = payload["receipt"]["file_results"][SOURCE]
    return file["framework_results"]["pymdp"]


@pytest.mark.parametrize("variant", ["plain", "rendered", "other file"])
def test_probe_selects_only_the_requested_source(monkeypatch, tmp_path, variant):
    source = tmp_path / "model.gnn.md"
    source.write_text("## ModelName\nMeter\n")
    expected = response(source, "pymdp")
    if variant == "rendered":
        # Core's timed writer reports a status without per-framework metrics.
        expected["receipt"]["file_results"][SOURCE]["unsupported"] = False
        verdict = _verdict(expected)
        verdict.update(status="rendered", unsupported=False)
        del verdict["output_directory"], verdict["warnings"]

    def process_render(target_dir, output_dir, **params):
        assert params == {
            "frameworks": ["pymdp"],
            "strict_validation": True,
            "strict_framework_success": True,
            "verbose": False,
        }
        assert (target_dir / source.name).read_bytes() == source.read_bytes()
        artifact = expected["artifacts"][0]
        path = output_dir / artifact["path"]
        path.parent.mkdir(parents=True)
        path.write_bytes(artifact["text"].encode())
        raw = probe._relative(
            expected["receipt"], {"<input>": str(target_dir), "<output>": str(output_dir)}
        )
        raw["receipt_identity"]["run_id"] = "one-run"
        raw["timestamp"] = "one-time"
        if variant == "other file":
            files = raw["file_results"]
            files[str(target_dir / "other.md")] = files.pop(str(target_dir / source.name))
        (output_dir / "render_processing_summary.json").write_text(json.dumps(raw))
        return True

    # No reader installation is imported by the test process.
    monkeypatch.setitem(sys.modules, "gnn.render", SimpleNamespace(process_render=process_render))
    monkeypatch.setattr(probe, "gnn_identity", lambda: READER)
    actual = probe.render("pymdp", source)
    if variant == "other file":
        assert actual["status"] == "failed" and not actual["artifacts"]
    else:
        assert actual == expected
        verify_render(actual, "pymdp", source.name, source.read_bytes())


@pytest.mark.parametrize("defect", ["directory", "unread", "unlisted", "duplicate", "digest"])
def test_render_receipt_requires_the_exact_output_set(render, defect):
    def change(payload, command):
        verdict = _verdict(payload)
        item = verdict["artifact_identities"][0]
        if defect == "directory":
            item["path"] = "<output>/elsewhere/model.py"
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

    result = render(change)
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert result.data["receipt_matches_artifacts"] is False
    assert "receipt" in result.reasons[0]


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("response", "schema", "gnn-connector/gnn-render/v2"),
        ("response", "gnn", None),
        ("response", "gnn", {**READER, "commit": "0" * 40}),
        ("response", "framework", "stan"),
        ("response", "returned", False),
        ("response", "unsupported", True),
        ("response", "warnings", ["unexpected"]),
        ("response", "message", "unexpected"),
        ("response", "receipt", ["wrong shape"]),
        ("response", "artifacts", []),
        ("receipt", "file_results", {}),
        ("receipt", "target_directory", "<output>"),
        ("receipt", "total_files", 2),
        ("receipt", "total_framework_attempts", True),
        ("receipt", "framework_coverage_rate", 50),
        ("receipt", "receipt_identity", {"config_sha256": "0" * 64}),
        ("source", "path", "<input>/other.md"),
        ("source", "sha256", "0" * 64),
        ("file", "overall_success", False),
        ("file", "handoff_refused", True),
        ("file", "error", "Source changed while rendering"),
        ("file", "base_output_dir", "<output>/other"),
        ("file", "summary_file", "<output>/other/processing_summary.json"),
        ("verdict", "success", False),
        ("verdict", "status", "failed"),
        ("verdict", "unsupported", True),
        ("verdict", "generated_files", ["<output>/other.py"]),
        ("artifact", "text", "changed"),
        ("artifact", "sha256", "0" * 64),
    ],
)
def test_bad_render_evidence_never_publishes_artifacts(render, section, field, value):
    def change(payload, command):
        receipt = payload["receipt"]
        file = receipt["file_results"][SOURCE]
        parts = {
            "response": payload,
            "receipt": receipt,
            "source": file["source_identity"],
            "file": file,
            "verdict": _verdict(payload),
            "artifact": payload["artifacts"][0],
        }
        parts[section][field] = value

    result = render(change)
    assert result.outcome in {Outcome.FAILED, Outcome.UNAVAILABLE}
    assert result.reasons and not result.artifacts
    assert not result.data.get("receipt_matches_artifacts")


@pytest.mark.parametrize("defect", ["command", "wrong key", "extra framework", "missing field"])
def test_render_checks_the_lease_and_scope(render, defect):
    def change(payload, command):
        receipt = payload["receipt"]
        file = receipt["file_results"][SOURCE]
        if defect == "command":
            command[-2] = "stan"
        elif defect == "wrong key":
            receipt["file_results"] = {"<input>/other.md": file}
        elif defect == "extra framework":
            file["framework_results"]["stan"] = _verdict(payload)
        else:
            del receipt["processing_type"]

    result = render(change)
    assert result.outcome is Outcome.FAILED and result.reasons and not result.artifacts


@pytest.mark.parametrize(
    "change",
    [
        {"frameworks": ["stan"]},
        {"frameworks": ["pymdp", "stan"]},
        {"strict_framework_success": False},
        {"strict_validation": False},
        {"options": {"steps": 2}},
        {"verbose": True},
        {"pomdp_processing_available": False},
    ],
)
def test_config_digest_alone_cannot_authorize_a_different_render(render, change):
    def edit_config(payload, command):
        receipt = payload["receipt"]
        config = receipt["configuration"]
        config.update(change)
        digest = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        receipt["receipt_identity"]["config_sha256"] = digest

    result = render(edit_config)
    assert result.outcome is Outcome.FAILED and not result.artifacts


@pytest.mark.parametrize(
    "path",
    [
        "model.gnn/stan/other.py",
        "model.gnn/pymdp/render_receipt.json",
        "model.gnn/pymdp/subdir/model.py",
    ],
)
def test_even_matching_digests_need_distinct_names_in_the_requested_directory(render, path):
    def add(payload, command):
        verdict = _verdict(payload)
        artifact = payload["artifacts"][0]
        payload["artifacts"].append({**artifact, "path": path})
        name = "<output>/" + path
        verdict["output_files"].append(name)
        verdict["artifact_identities"].append({"path": name, "sha256": artifact["sha256"]})

    result = render(add)
    assert result.outcome is Outcome.FAILED and not result.artifacts
