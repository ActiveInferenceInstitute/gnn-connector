# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Round-2 API/CLI hardening: replay ledgers, CLI errors/entrypoint, input caps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gnn_connector.core.config import load_config
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.interfaces import api, cli, mcp_server
from gnn_connector.safety.approvals import sign_approval

KEY = b"round2-approval-key"
KEY_ID = "human-key"
ARTIFACT_XML = (
    b'<Message xmlns="http://www.sisostds.org/schemas/C2SIM/1.1">'
    b"<C2SIMHeader><MessageID>00000000-0000-0000-0000-000000000001</MessageID>"
    b"<SecurityClassificationCode>Unclassified</SecurityClassificationCode>"
    b"</C2SIMHeader><MessageBody/></Message>"
)
ROOT = Path(__file__).resolve().parents[2]


def _config(max_bytes: int = 64 * 1024 * 1024, *, s2: bool = False) -> dict:
    overrides: dict = {"limits": {"max_bytes": max_bytes}}
    if s2:
        overrides["safety"] = {"max_class": "S2"}
    return load_config(overrides=overrides)


def _approval(artifact_hash: str, *, replay_id: str | None = None) -> dict:
    return sign_approval(
        artifact_hash=artifact_hash,
        connector="c2sim.message",
        target="simulation",
        approver_id="human",
        valid_from="2000-01-01T00:00:00Z",
        valid_until="2100-01-01T00:00:00Z",
        key=KEY,
        key_id=KEY_ID,
        replay_id=replay_id,
    )


def _write_json(path: Path, document: dict) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# --------------------------------------------------------- replay ledgers
def test_api_dispatch_consumes_approval_once_and_refuses_replay(tmp_path):
    artifact = tmp_path / "artifact.xml"
    artifact.write_bytes(ARTIFACT_XML)
    approval = _approval(sha256_bytes(ARTIFACT_XML))
    config = _config(s2=True)
    used: set[str] = set()

    first = api.dispatch(
        "c2sim.message",
        artifact,
        approval,
        keys={KEY_ID: KEY},
        target="simulation",
        used_approvals=used,
        config=config,
    )
    assert first.outcome is Outcome.OK, first.reasons
    assert used

    second = api.dispatch(
        "c2sim.message",
        artifact,
        approval,
        keys={KEY_ID: KEY},
        target="simulation",
        used_approvals=used,
        config=config,
    )
    assert second.outcome is Outcome.REFUSED
    assert any("already been consumed" in reason for reason in second.reasons)


def test_api_dispatch_refusal_does_not_consume_the_replay_token(tmp_path):
    artifact = tmp_path / "artifact.xml"
    artifact.write_bytes(ARTIFACT_XML)
    config = _config(s2=True)
    used: set[str] = set()

    wrong = _approval("sha256:" + "f" * 64, replay_id="shared-token")
    refused = api.dispatch(
        "c2sim.message",
        artifact,
        wrong,
        keys={KEY_ID: KEY},
        target="simulation",
        used_approvals=used,
        config=config,
    )
    assert refused.outcome is Outcome.REFUSED
    assert "shared-token" not in used

    good = _approval(sha256_bytes(ARTIFACT_XML), replay_id="shared-token")
    accepted = api.dispatch(
        "c2sim.message",
        artifact,
        good,
        keys={KEY_ID: KEY},
        target="simulation",
        used_approvals=used,
        config=config,
    )
    assert accepted.outcome is Outcome.OK, accepted.reasons
    assert "shared-token" in used


def test_mcp_dispatch_uses_a_per_process_replay_ledger(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact.xml"
    artifact.write_bytes(ARTIFACT_XML)
    keys_file = _write_json(tmp_path / "keys.json", {KEY_ID: KEY.hex()})
    approval_file = _write_json(tmp_path / "approval.json", _approval(sha256_bytes(ARTIFACT_XML)))
    config = load_config(
        overrides={
            "safety": {"max_class": "S2"},
            "approvals": {"keys_file": str(keys_file)},
        }
    )
    ledger: set[str] = set()
    monkeypatch.setattr(mcp_server, "USED_APPROVALS", ledger)
    monkeypatch.setattr(mcp_server, "load_config", lambda: config)

    first = mcp_server.gc_dispatch("c2sim.message", str(artifact), str(approval_file))
    assert first["outcome"] == "ok", first

    second = mcp_server.gc_dispatch("c2sim.message", str(artifact), str(approval_file))
    assert second["outcome"] == "refused"
    assert any("already been consumed" in reason for reason in second["reasons"])


# ---------------------------------------------------------- CLI contracts
def test_cli_malformed_config_is_one_failed_json_result(tmp_path, capsys):
    (tmp_path / "gnn-connector.yaml").write_text("gnn_connector: [unclosed\n", encoding="utf-8")
    code = cli.main(["--config-dir", str(tmp_path), "list"])
    captured = capsys.readouterr()
    assert code == 1
    report = json.loads(captured.out)
    assert report["outcome"] == "failed"
    assert report["reasons"]
    assert "Traceback" not in captured.err


def test_cli_invalid_env_seed_is_one_failed_json_result(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_SEED", "not-an-int")
    code = cli.main(["--config-dir", str(tmp_path), "list"])
    captured = capsys.readouterr()
    assert code == 1
    report = json.loads(captured.out)
    assert report["outcome"] == "failed"
    assert report["reasons"]
    assert "Traceback" not in captured.err


def test_cli_new_scaffolds_when_executed_as_a_module(tmp_path):
    root = tmp_path / "scaffold"
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + existing if existing else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gnn_connector.interfaces.cli",
            "new",
            "acme.thing",
            "--family",
            "acme",
            "--directions",
            "import,export",
            "--root",
            str(root),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert isinstance(result, dict)
    assert result["connector"] == "acme.thing"
    assert result["factory"] == "gnn_connector.connectors.acme_thing:AcmeThingConnector"
    assert len(result["files"]) == 5
    assert (root / "src/gnn_connector/data/manifests/acme.thing.yaml").is_file()


# ------------------------------------------------------------ input caps
def test_api_diff_refuses_a_file_over_the_input_cap(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("{" + " " * 80 + "}", encoding="utf-8")
    b.write_text("{}", encoding="utf-8")
    report = api.diff(a, b, config=_config(64))
    assert report["outcome"] == "failed"
    assert any("GC-PRF-001" in reason for reason in report["reasons"])


def test_api_validate_target_refuses_a_file_over_the_input_cap(tmp_path):
    artifact = tmp_path / "artifact.xml"
    artifact.write_bytes(b"x" * 80)
    result = api.validate_target("c2sim.message", artifact, config=_config(64))
    assert result.outcome is Outcome.FAILED
    assert any("GC-PRF-001" in reason for reason in result.reasons)


def test_api_dispatch_refuses_a_file_over_the_input_cap(tmp_path):
    artifact = tmp_path / "artifact.xml"
    artifact.write_bytes(b"x" * 80)
    result = api.dispatch(
        "c2sim.message",
        artifact,
        {},
        keys={},
        target="simulation",
        config=_config(64, s2=True),
    )
    assert result.outcome is Outcome.FAILED
    assert any("GC-PRF-001" in reason for reason in result.reasons)


def test_cli_refuses_json_file_over_the_input_cap(tmp_path, capsys):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "gnn-connector.yaml").write_text(
        "gnn_connector:\n  limits:\n    max_bytes: 64\n", encoding="utf-8"
    )
    result_file = tmp_path / "result.json"
    result_file.write_text("x" * 80, encoding="utf-8")
    code = cli.main(["--config-dir", str(config_dir), "attest", str(result_file)])
    captured = capsys.readouterr()
    assert code == 1
    report = json.loads(captured.out)
    assert report["outcome"] == "failed"
    assert any("GC-PRF-001" in reason for reason in report["reasons"])


def test_mcp_dispatch_refuses_approval_over_the_input_cap(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact.xml"
    artifact.write_bytes(ARTIFACT_XML)
    keys_file = _write_json(tmp_path / "keys.json", {KEY_ID: KEY.hex()})
    approval_file = tmp_path / "approval.json"
    approval_file.write_text("x" * 80, encoding="utf-8")
    config = load_config(
        overrides={
            "limits": {"max_bytes": 64},
            "approvals": {"keys_file": str(keys_file)},
        }
    )
    monkeypatch.setattr(mcp_server, "load_config", lambda: config)
    result = mcp_server.gc_dispatch("c2sim.message", str(artifact), str(approval_file))
    assert result["outcome"] == "failed"
    assert any("GC-PRF-001" in reason for reason in result["reasons"])


@pytest.mark.parametrize("loader", ["json", "keys"])
def test_mcp_helpers_refuse_files_over_the_input_cap(tmp_path, loader):
    path = tmp_path / "big.json"
    path.write_text("{" + " " * 80 + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="GC-PRF-001"):
        if loader == "json":
            mcp_server._json_object(path, "approval file", max_bytes=64)
        else:
            mcp_server._dispatch_keys(path, max_bytes=64)
