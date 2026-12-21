# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Separate OpenModelica discovery, local fixture evidence and compiler qualification."""

import json
import math
import os
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from scripts import check_modelica

from gnn_connector import admit, describe, import_
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "examples/modelica/Tank.mo"
PIN = json.loads((ROOT / ".github/modelica-pin.json").read_text())


def test_discovery_reports_omc_without_blocking_file_only_imports(monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", "none")
    result = describe("modelica.linearize")
    assert result.data["tools"] == [{"name": "modelica", "found": False, "path": None}]
    assert result.data["self_test"] == "unavailable"
    assert admit("modelica.linearize", "import").outcome is Outcome.OK
    assert import_("modelica.linearize", MODEL).outcome is Outcome.UNAVAILABLE
    scanned = import_("modelica.linearize", MODEL, params={"structure_only": True})
    assert scanned.outcome is Outcome.OK_WITH_WARNINGS and not scanned.tools
    assert "d:F" not in scanned.cir.nodes
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", sys.executable)
    assert describe("modelica.linearize").data["tools"][0]["found"]


def test_only_an_exact_binary_and_version_match_the_checkout_pin():
    assert tools.read_pin("modelica") == PIN
    assert "url" not in PIN and "archive" not in PIN
    with pytest.raises(tools.BuildError, match="pins no download"):
        tools.build("modelica")
    identity = {"version": PIN["version"], "sha256": PIN["sha256"]}
    assert tools.matches_pin("modelica", identity)
    assert not tools.matches_pin("modelica", {"version": PIN["version"]})
    assert not tools.matches_pin("modelica", {**identity, "sha256": PIN["sha256"][:12]})
    assert not tools.matches_pin("modelica", {**identity, "version": "1.27.1"})


def test_version_output_alone_cannot_attest_the_compiler(monkeypatch, tmp_path):
    # Simulate the identity subprocess, with a real file different from the pinned binary.
    binary = tmp_path / "omc"
    binary.write_bytes(b"test fixture")
    location = tools.Location(str(binary), "env")
    lease = LeaseRecord(["omc"], None, 0, 0, None, None, False, stdout=b"OpenModelica 1.27.2\n")
    monkeypatch.setattr(tools, "execute", lambda call: lease)
    record = tools.tool_record("modelica", location)
    assert record["version"] == PIN["version"]
    assert record["sha256"] == tools.file_sha256(binary)
    assert not record["matches_pin"]
    before = binary.stat()
    binary.write_bytes(b"fake fixture")
    os.utime(binary, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert tools.tool_record("modelica", location)["sha256"] != record["sha256"]
    lease.exit_code = 1
    assert not tools.probe_identity("modelica", location)


def test_compiler_driver_only_linearizes_after_a_local_load(monkeypatch):
    calls = []

    def capture(spec, args, **kw):
        calls.append((spec, args, kw))
        # The compiler may exit zero even when it could not load the model.
        lease = LeaseRecord(["omc"], None, 0, 0, None, None, False, stdout=b"false\n")
        return tools.ToolRun("modelica", tuple(args), None, lease)

    monkeypatch.setattr(tools, "run", capture)
    result = import_("modelica.linearize", MODEL)
    assert result.outcome is Outcome.FAILED and result.cir is None
    assert result.diagnostics[0].code == "GC-MODELICA-004"
    ((spec, args, kwargs),) = calls
    assert args == ["linearize.mos"] and spec.lease_env["OPENMODELICALIBRARY"] == "."
    driver = kwargs["inputs"]["linearize.mos"].decode()
    assert 'if setCommandLineOptions("--loadMissingLibraries=false") then' in driver
    assert 'if loadFile("model.mo", uses=false) then' in driver
    assert driver.index("loadFile(") < driver.index("linearize(") < driver.index("end if;")


def test_retained_tank_measurement_matches_the_equations():
    measured = json.loads(check_modelica.MEASUREMENT.read_text())
    assert measured["source_hash"] == "sha256:" + sha256(MODEL.read_bytes()).hexdigest()
    assert measured["compiler"] == "OpenModelica " + PIN["version"]
    assert measured["names"] == {"states": ["depth"], "inputs": ["inflow"], "outputs": ["level"]}
    assert measured["operating_point"] == {"x0": [0], "u0": [0], "y0": [0]}
    assert measured["matrices"] == {"A": [[-1]], "B": [[2]], "C": [[1]], "D": [[0.5]]}
    assert measured["stop_time"] == 0 and measured["dt"] == 0.25
    decay = math.exp(-measured["dt"])
    assert measured["sampled"] == {
        "F": [[pytest.approx(decay)]],
        "G": [[pytest.approx(2 * (1 - decay))]],
        "H": [[1]],
    }
    assert measured["loss_codes"] == [
        "LOSS-LIN-FEEDTHROUGH-DROPPED",
        "LOSS-LIN-NOISE-ASSUMED",
        "LOSS-LIN-VALIDITY-UNMEASURED",
        "LOSS-MODELICA-DRIFT",
    ]


def test_package_check_requires_all_four_local_files(tmp_path):
    packages = {}
    for name, entry in PIN["packages"].items():
        path = tmp_path / Path(entry["filename"]).name
        path.write_text(name)
        packages[name] = {**entry, "sha256": sha256(path.read_bytes()).hexdigest()}
    pin = {"packages": packages}
    assert check_modelica.check_packages(tmp_path, pin) == sorted(
        p.name for p in tmp_path.iterdir()
    )
    path.write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_modelica.check_packages(tmp_path, pin)
    path.unlink()
    with pytest.raises(ValueError, match="missing file"):
        check_modelica.check_packages(tmp_path, pin)
    del packages["omc"]
    with pytest.raises(ValueError, match="incomplete"):
        check_modelica.check_packages(tmp_path, pin)


def test_missing_or_mismatched_installation_fails_before_execution(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("unexpected tool invocation"))
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", "none")
    with pytest.raises(ValueError, match="incomplete"):
        check_modelica.check_live({**PIN, "runtime_files": {}})
    with pytest.raises(ValueError, match="GNN_CONNECTOR_MODELICA"):
        check_modelica.check_live(PIN)
    binary = tmp_path / "bin" / "omc"
    binary.parent.mkdir()
    binary.write_bytes(b"unqualified")
    monkeypatch.setattr(tools, "locate", lambda *args: tools.Location(str(binary), "env"))
    with pytest.raises(ValueError, match="mismatch for omc"):
        check_modelica.check_live(PIN)
    pin = {**PIN, "sha256": sha256(binary.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="missing file"):
        check_modelica.check_live(pin)


def test_live_check_rejects_changed_evidence(monkeypatch):
    monkeypatch.setattr(check_modelica, "check_installation", lambda pin: None)
    measured = json.loads(check_modelica.MEASUREMENT.read_text())
    measured["loss_codes"] = []
    monkeypatch.setattr(check_modelica, "measure", lambda: measured)
    with pytest.raises(ValueError, match="measurement changed in loss_codes"):
        check_modelica.check_live(PIN)


@pytest.mark.modelica
@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("GNN_CONNECTOR_MODELICA", "").strip().lower() in tools.DISABLED,
    reason="set GNN_CONNECTOR_MODELICA to the pinned omc executable",
)
def test_live_tank_linearization():
    check_modelica.check_live(PIN)
