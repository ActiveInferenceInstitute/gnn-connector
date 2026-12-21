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
from gnn_connector.core.loss import LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "examples/modelica/Tank.mo"
PIN = json.loads((ROOT / ".github/modelica-pin.json").read_text())
RUNS = ROOT / "tests/fixtures/modelica/runs.json"
OFFSET_DUMP = RUNS.with_name("Offset.linearized.mo")
OFFSET = """model Offset
  input Real u;
  Real x(start=0, fixed=true);
  output Real y;
equation
  der(x) = -2 * x + u;
  y = x {sign} 3;
end Offset;
"""
OFFSET_LOSS = "LOSS-MODELICA-OUTPUT-OFFSET-ASSUMED"
POINT_SOURCES = {"x0": "openmodelica-dump", "u0": "openmodelica-dump", "y0": "assumed-zero"}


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


def test_replayed_tank_measurement_matches_the_equations(monkeypatch):
    # Even if omc is configured, replay must never start a process.
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", sys.executable)
    monkeypatch.setattr(tools, "run_lease", lambda *a, **kw: pytest.fail("unexpected process"))
    measured = check_modelica.check_replay(PIN)
    original = json.loads(check_modelica.MEASUREMENT.read_text())
    assert measured == {
        **original,
        "loss_codes": [*original["loss_codes"], OFFSET_LOSS],
        "operating_point_provenance": POINT_SOURCES,
    }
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
        OFFSET_LOSS,
    ]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (("inputs", 0, "sha256"), "sha256:" + "0" * 64, "inputs"),
        (("inputs", 1, "sha256"), "sha256:" + "0" * 64, "inputs"),
        (("inputs", 1, "name"), "different.mos", "inputs"),
        (("argv",), ["{tool}", "{input0}"], "recorded call"),
        (("files", "unrequested.mo"), "extra", "output"),
        (("files",), {}, "did not linearize"),
        (("exit_code",), 1, "did not linearize"),  # A failed run can leave a valid file.
        (("exit_code",), False, "status"),
        (("stdout",), "false\n", "diagnostics"),
        (("stderr",), "Error: could not load model", "diagnostics"),
    ],
)
def test_modelica_replay_rejects_inconsistent_records(monkeypatch, tmp_path, field, value, message):
    data = json.loads(RUNS.read_bytes())
    (target,) = data["runs"]
    for key in field[:-1]:
        target = target[key]
    target[field[-1]] = value
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(check_modelica, "RUNS", path)
    monkeypatch.setattr(tools, "run_lease", lambda *a, **kw: pytest.fail("unexpected process"))
    with pytest.raises(ValueError, match=message):
        check_modelica.check_replay(PIN)


def test_modelica_replay_checks_the_pinned_compiler_and_exact_dump(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="compiler"):
        check_modelica.check_replay({**PIN, "sha256": "0" * 64})
    data = json.loads(RUNS.read_bytes())
    data["runs"][0]["files"]["linearized_model.mo"] += "\n"
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(check_modelica, "RUNS", path)
    with pytest.raises(ValueError, match="measurement changed in dump_hash"):
        check_modelica.check_replay(PIN)


def test_modelica_replay_compares_the_projection_and_losses(monkeypatch, tmp_path):
    expected = json.loads(check_modelica.MEASUREMENT.read_bytes())
    expected["matrices"]["D"] = [[0]]
    expected["sampled"]["F"] = [[1]]
    expected["loss_codes"] = []
    path = tmp_path / "measurement.json"
    path.write_text(json.dumps(expected))
    monkeypatch.setattr(check_modelica, "MEASUREMENT", path)
    with pytest.raises(ValueError, match="measurement changed in loss_codes, matrices, sampled"):
        check_modelica.check_replay(PIN)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ("Integer m = 1", "Integer m = 2", "u0: expected 2 numbers"),
        ("parameter Real D[p, m] =\n\t[0.5];", "", "no parameter D"),
    ],
)
def test_modelica_parser_rejects_damaged_dump(tmp_path, monkeypatch, before, after, message):
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", "none")
    (run,) = tools.RunStore.load(RUNS, "modelica").runs
    path = tmp_path / "linearized_model.mo"
    text = run.files[path.name]
    assert text.count(before) == 1
    path.write_text(text.replace(before, after))
    result = import_("modelica.linearize", path)
    assert result.outcome is Outcome.FAILED and result.cir is None and not result.tools
    assert result.diagnostics[0].code == "GC-MODELICA-002"
    assert message in result.diagnostics[0].message


def test_modelica_dump_can_be_imported_without_a_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", "none")
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("unexpected process"))
    (run,) = tools.RunStore.load(RUNS, "modelica").runs
    path = tmp_path / "linearized_model.mo"
    path.write_bytes(run.files[path.name].encode("utf-8"))
    result = import_("modelica.linearize", path, params={"dt": 0.25})
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.data["source"] == "openmodelica-dump" and not result.tools
    expected = json.loads(check_modelica.MEASUREMENT.read_bytes())
    assert result.data["dump_hash"] == expected["dump_hash"]
    assert result.cir.metadata["modelica"]["continuous_matrices"] == expected["matrices"]
    assert {k: result.cir.nodes[f"d:{k}"].get("values") for k in "FGH"} == expected["sampled"]
    assert [item.code for item in result.loss.items] == [*expected["loss_codes"], OFFSET_LOSS]


def test_modelica_output_offset_is_unknown_in_deviation_coordinates(monkeypatch):
    # At x0 = u0 = 0 the two Offset models have y0 = +3 and -3, yet give the same dump.
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", "none")
    monkeypatch.setenv("GNN_CONNECTOR_GNN_PYTHON", "none")
    result = import_("modelica.linearize", OFFSET_DUMP, params={"dt": 0.25}, emit_gnn=True)
    assert result.outcome is Outcome.OK_WITH_WARNINGS and not result.tools
    assert result.data["dump_hash"] == (
        "sha256:280dcbe64423676d7a79928c523eb0694fd2514818cb2bd218e3b2c0675c67f0"
    )
    graph = result.cir
    continuous = graph.metadata["modelica"]["continuous_matrices"]
    assert continuous == {
        "A": [[-2]],
        "B": [[1]],
        "C": [[pytest.approx(1, abs=1e-8)]],
        "D": [[0]],
    }
    decay = math.exp(-0.5)
    assert graph.nodes["d:F"].get("values") == [[pytest.approx(decay)]]
    assert graph.nodes["d:G"].get("values") == [[pytest.approx((1 - decay) / 2)]]
    assert graph.nodes["d:H"].get("values") == continuous["C"]
    linear = graph.metadata["linearization"]
    assert linear["coordinates"] == "deviations from the operating point"
    assert linear["operating_point"] == {"x0": [0], "u0": [0], "y0": [0]}
    (warning,) = [item for item in result.loss.items if item.code == OFFSET_LOSS]
    assert warning.severity is LossSeverity.WARN and warning.scope == "v:y"
    assert linear["operating_point_provenance"] == POINT_SOURCES
    (document,) = result.artifacts
    line = "- operating_point_provenance: " + json.dumps(POINT_SOURCES, sort_keys=True)
    assert line in document.data.decode().splitlines()


def test_modelica_without_outputs_keeps_the_assumed_state_observation(tmp_path):
    path = tmp_path / "no_outputs.mo"
    text = OFFSET_DUMP.read_text().replace("Integer p = 1", "Integer p = 0")
    text = text.replace("[1.000000001354202]", "zeros(p,n)").replace("[0]", "zeros(p,m)")
    path.write_text(text.replace("  Real 'y_y' = y[1];\n", ""))
    result = import_("modelica.linearize", path)
    assert result.data["outputs"] == []
    codes = [item.code for item in result.loss.items]
    assert "LOSS-LIN-OBSERVATION-ASSUMED" in codes and OFFSET_LOSS not in codes
    assert "operating_point_provenance" not in result.cir.metadata["linearization"]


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
    measured = check_modelica.check_replay(PIN)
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
def test_live_tank_linearization(monkeypatch):
    """Compare the successful lease with the saved call before its scratch files disappear."""
    execute = tools.execute
    observed = []

    def capture(call):
        lease = execute(call)
        if call.purpose == "run" and (call.cwd / "linearized_model.mo").is_file():
            assert lease.ok and not lease.truncated
            files = {name: (call.cwd / name).read_bytes() for name in call.outputs}
            observed.append(tools.CapturedRun.capture(call, lease, files))
        return lease

    monkeypatch.setattr(tools, "execute", capture)
    check_modelica.check_live(PIN)
    assert observed == tools.RunStore.load(RUNS, "modelica").runs


@pytest.mark.modelica
@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("GNN_CONNECTOR_MODELICA", "").strip().lower() in tools.DISABLED,
    reason="set GNN_CONNECTOR_MODELICA to the pinned omc executable",
)
def test_live_offset_models_have_identical_linearizations(tmp_path):
    check_modelica.check_installation(PIN)
    source = tmp_path / "Offset.mo"
    for sign in ("+", "-"):
        source.write_text(OFFSET.format(sign=sign))
        result = import_("modelica.linearize", source, params=check_modelica.PARAMS)
        assert result.outcome is Outcome.OK_WITH_WARNINGS
        assert result.data["tool"]["matches_pin"]
        assert result.data["dump_hash"] == "sha256:" + sha256(OFFSET_DUMP.read_bytes()).hexdigest()
        assert result.cir.metadata["linearization"]["operating_point_provenance"] == POINT_SOURCES
        assert OFFSET_LOSS in [item.code for item in result.loss.items]
