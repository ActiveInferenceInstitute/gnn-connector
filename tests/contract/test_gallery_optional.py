# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check the optional gallery without launching any tool in the default suite."""

import json
import socket
import subprocess
import sys
from copy import deepcopy

import pytest
from scripts import connector_gallery as gallery
from scripts import gallery_index
from scripts import gallery_optional as optional
from scripts.check_distribution import _provenance_files

from gnn_connector.core.hashing import content_hash, file_hash
from gnn_connector.interfaces import api
from gnn_connector.runtime import tools


@pytest.fixture(autouse=True)
def no_external_calls(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Inspecting optional records must not launch tools or contact a host")

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    monkeypatch.setattr(tools, "execute", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["connector_gallery.py", "--optional", *args])
    gallery.main()


@pytest.mark.parametrize("name", ["spm.mdp", "arviz.posterior", "gymnasium.env", "pettingzoo.env"])
def test_unavailable_is_never_a_measurement(name, monkeypatch, capsys):
    (requirement,) = api.get(name).manifest.tool_requirements
    variable = tools.get(requirement["name"]).env_var
    monkeypatch.setenv(variable, "none")
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, name, "--check")
    assert caught.value.code == 1
    output = capsys.readouterr()
    assert not output.out and variable in output.err and "unavailable" in output.err


@pytest.mark.parametrize("args", [["--gnn"], ["--artifacts", "out"], ["--write"], ["--bad"]])
def test_optional_runs_are_separate_from_default_outputs(args, monkeypatch):
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, "all", *args)
    assert caught.value.code == 2


@pytest.mark.parametrize("name", ["gymnasium.env", "pettingzoo.env"])
def test_operator_can_refuse_before_the_version_probe(name, monkeypatch, tmp_path, capsys):
    python = tmp_path / "bin/python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    (tmp_path / "pyvenv.cfg").touch()
    (requirement,) = api.get(name).manifest.tool_requirements
    monkeypatch.setenv(tools.get(requirement["name"]).env_var, str(python))
    monkeypatch.setenv("GNN_CONNECTOR_SAFETY_MAX_CLASS", "S0")
    monkeypatch.setattr(tools, "probe_identity", lambda *a: pytest.fail("denied tool was probed"))
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, name)
    assert caught.value.code == 1 and "refused" in capsys.readouterr().err


def test_optional_selection_and_version_are_explicit(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GNN_CONNECTOR_SPM", sys.executable)
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, "spm.mdp")
    assert caught.value.code == 1 and "GNN_CONNECTOR_SPM" in capsys.readouterr().err
    python = tmp_path / "bin/python"
    python.parent.mkdir()
    python.symlink_to(sys.executable)
    (tmp_path / "pyvenv.cfg").touch()
    monkeypatch.setenv("GNN_CONNECTOR_SPM", str(python))
    monkeypatch.setattr(tools, "probe_identity", lambda *a: {"version": "0.0.0"})
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, "spm.mdp")
    assert caught.value.code == 1 and "1.18.1" in capsys.readouterr().err


def test_optional_results_are_source_only():
    root = gallery.ROOT
    record = optional.read_record(root)
    report = json.loads((root / "docs/gallery-evidence.json").read_bytes())
    assert set(record) == {"spm.mdp", "arviz.posterior", "gymnasium.env", "pettingzoo.env"}
    assert not (record.keys() & (report["examples"].keys() | report["roundtrips"].keys()))
    wheel, source = _provenance_files()
    for path in (optional.RECORD, "scripts/gallery_optional.py"):
        assert path in source and path not in wheel
    assert str(root) not in json.dumps(record)


def test_optional_section_uses_measured_outcomes_and_stage_losses():
    record = optional.read_record(gallery.ROOT)
    links = {name: [] for name in record}
    section = "\n".join(gallery_index._optional(gallery.ROOT, links))
    assert f"](../{optional.RECORD})" in section
    assert section.count("| No report |") == 4
    for name, case in record.items():
        assert len(links[name]) == 1 and "](#optional-python-tools)" in links[name][0]
        tool = case["tool"]
        assert f"{tool['distribution']}=={tool['version']}" in section
        for stage in case["stages"]:
            assert stage["operation"] in api.get(name).manifest.directions
            assert stage["outcome"] in {"ok", "ok_with_warnings"}
            label = "reset" if stage.get("request", {}).get("reset") else stage["operation"]
            assert f"| {label} | `{stage['outcome']}` |" in section
            assert ("loss_report" in stage) == (stage["operation"] != "step")
            assert all(code in section for code in stage.get("loss_codes", []))
            if "loss" in stage:
                assert content_hash(stage["loss"]) == stage["loss_report"]


def test_generated_gallery_binds_the_optional_record():
    root = gallery.ROOT
    report = json.loads((root / "docs/gallery-evidence.json").read_bytes())
    assert report["retained_records"][optional.RECORD] == file_hash(root / optional.RECORD)
    page = (root / "docs/gallery-index.md").read_text()
    for name in optional.read_record(root):
        row = next(line for line in page.splitlines() if line.startswith(f"| [`{name}`]"))
        assert "](#optional-python-tools)" in row


def test_numeric_cases_use_the_same_coin_and_reimport_the_mat_bytes():
    cases = optional.read_record(gallery.ROOT)
    mat, draws = cases["spm.mdp"], cases["arviz.posterior"]
    assert mat["input_cir"] == draws["input_cir"] == optional.coin().graph_id
    assert mat["pass"] and mat["level"] == "L2" and not mat["differences"]
    emitted, restored = mat["stages"]
    (artifact,) = emitted["artifacts"]
    assert restored["input"] == [{"name": "model.mat", "hash": artifact["hash"]}]
    assert "LOSS-SPM-METADATA" in emitted["loss_codes"] and not restored["loss_codes"]
    (ingest,) = draws["stages"]
    assert ingest["input"][0]["name"] == "coin.nc"
    assert ingest["artifacts"][0]["name"] == "posterior_summary.json"
    assert ingest["cir_graph_id"] != draws["input_cir"]
    assert draws["mean"] == [0.625, 0.375] and draws["matched"] == {"posterior/coin": "d:D"}
    assert ingest["loss_codes"] == ["LOSS-ARVIZ-DRAWS"]


def test_seeded_trajectories_have_no_fabricated_step_loss_or_artifact():
    cases = optional.read_record(gallery.ROOT)
    for name in ("gymnasium.env", "pettingzoo.env"):
        case = cases[name]
        imported, reset, step = case["stages"]
        assert imported["input"][0]["hash"] == content_hash(case["declaration"])
        assert imported["cir_graph_id"] and imported["loss_codes"]
        assert reset["operation"] == step["operation"] == "step"
        assert reset["request"] == {"reset": True}
        assert not reset["artifacts"] and not step["artifacts"]
        assert step["trajectory_hash"] != reset["trajectory_hash"]
    assert cases["gymnasium.env"]["stages"][-1]["observation"] == 1
    assert cases["gymnasium.env"]["stages"][0]["transition_probability"] == 1.0
    assert cases["pettingzoo.env"]["stages"][0]["controls"] == {
        "player_0": ["v:u_player_0"],
        "player_1": ["v:u_player_1"],
    }
    assert cases["pettingzoo.env"]["stages"][-1]["rewards"] == {"player_0": -1, "player_1": 1}


def test_corrupt_optional_records_cannot_earn_a_link():
    cases = optional.read_record(gallery.ROOT)
    for name, path, value in (
        ("spm.mdp", ("pass",), False),
        ("spm.mdp", ("stages", 1, "input", 0, "hash"), content_hash("wrong MAT")),
        ("spm.mdp", ("stages", 0, "loss", "items", 0, "detail"), "changed"),
        ("spm.mdp", ("tool", "version"), "0.0.0"),
        ("arviz.posterior", ("mean",), [0.5, 0.5]),
        ("arviz.posterior", ("stages", 0, "artifacts"), []),
        ("gymnasium.env", ("stages", 0, "outcome"), "unavailable"),
        ("gymnasium.env", ("stages", 2, "observation"), 15),
        ("pettingzoo.env", ("stages", 1, "trajectory_hash"), content_hash("wrong reset")),
        ("pettingzoo.env", ("stages", 0, "loss_codes"), []),
        ("pettingzoo.env", ("stages", 0, "outcome"), "ok"),
        ("pettingzoo.env", ("stages", 2, "done"), None),
    ):
        changed = deepcopy(cases[name])
        target = changed
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError, match=name):
            optional.check_case(name, changed)
