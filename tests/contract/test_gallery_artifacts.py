# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check the offline gallery files against the public replay and its retained evidence."""

import json
import os
import socket
import subprocess
import sys
import tomllib
from copy import deepcopy
from pathlib import Path

import pytest
from scripts import connector_gallery as gallery
from scripts import gallery_artifacts
from scripts.check_distribution import _provenance_files

from gnn_connector import export
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import content_hash, file_hash
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.reader import ENV_VAR
from gnn_connector.runtime import tools


def _run(*args):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", ["connector_gallery.py", *map(str, args)])
        gallery.main()


def _files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): file_hash(p) for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    root = tmp_path_factory.mktemp("gallery") / "saved"
    _run("--artifacts", root)
    return root, json.loads((root / "manifest.json").read_bytes())


@pytest.fixture(scope="module")
def replay():
    return gallery.measure(include_models=True)


def test_every_measured_file_graph_and_nested_loss_is_retrievable(saved, replay):
    root, manifest = saved
    models = replay["models"]
    records = {
        f"{group}/{name}": case
        for group in ("roundtrips", "examples", "exports", "targets")
        for name, case in replay[group].items()
    }
    records["parcel/pnml.petri"] = replay["parcel"]
    records["modelica/modelica.linearize"] = replay["modelica"]
    assert manifest["cases"].keys() == records.keys()
    assert manifest["example_inputs"] == replay["example_inputs"]
    assert manifest["retained_records"] == replay["retained_records"]
    assert manifest["controls"] == replay["controls"]
    assert manifest["controls"]["dot.graph"]["artifacts"] == []
    assert manifest["controls"]["storm.check"]["disabled"] == "unavailable"
    assert set(models["files"]) <= set(manifest["sha256"].values())
    graphs, losses = set(), set()
    for name, entry in manifest["cases"].items():
        case = records[name]
        assert json.loads((root / entry["record"]).read_bytes()) == case
        source = records[entry["source"]]
        assert entry["source"].split("/")[1] == case.get("source", name.split("/")[1])
        (ref,) = source["input"]
        assert Path(entry["input"]).name == ref["name"]
        assert file_hash(root / entry["input"]) == ref["hash"]
        if entry["cir"]:
            graph = json.loads((root / entry["cir"]).read_bytes())
            key = source.get("cir", {}).get("graph_id") or source["cir_graph_id"]
            assert graph == models["cir"][key]
            assert case.get("cir_graph_id", key) == key
            assert "provenance" not in graph
            graphs.add(key)
        else:
            assert case["operation"] == "ingest" or name == "examples/owl.ontology"
        if "control" in case:
            assert case["control"]["artifacts"] == []
            assert file_hash(root / entry["control_input"]) == case["control"]["input"][0]["hash"]
            assert entry["control_input"] != entry["input"]
        steps = case.get("stages", [case]) + case.get("exports", [])
        for step, paths in zip(steps, entry["stages"], strict=True):
            for item, path in zip(step.get("artifacts", []), paths["artifacts"], strict=True):
                assert Path(path).name == item["name"]
                assert file_hash(root / path) == item["hash"]
            if "cir_graph_id" in step:
                actual = json.loads((root / paths.get("cir", entry["cir"])).read_bytes())
                assert actual == models["cir"][step["cir_graph_id"]]
                graphs.add(step["cir_graph_id"])
            loss = json.loads((root / paths["loss"]).read_bytes())
            assert loss == models["loss_reports"][step["loss_report"]]
            assert content_hash(loss) == step["loss_report"]
            assert loss["direction"] == paths["operation"]
            assert all(sidecar in step["artifacts"] for sidecar in loss["sidecars"])
            losses.add(step["loss_report"])
        if "gnn_export" in case:
            projection = entry["projection"]
            assert (
                file_hash(root / projection["file"]) == case["gnn_export"]["artifacts"][0]["hash"]
            )
            loss = json.loads((root / projection["loss"]).read_bytes())
            assert content_hash(loss) == case["gnn_export"]["loss_report"]
            losses.add(content_hash(loss))
    assert graphs == set(models["cir"])
    assert losses == set(models["loss_reports"])
    index = (gallery.ROOT / "docs/gallery-index.md").read_text(encoding="utf-8")
    assert set(manifest["unmeasured"]) == {
        row.split("`")[1]
        for row in index.splitlines()
        if row.startswith("| [`") and row.split("|")[-2].strip().startswith("Unmeasured")
    }


def test_projections_reproduce_from_the_exact_source_cir(saved, monkeypatch):
    root, manifest = saved
    monkeypatch.setenv(ENV_VAR, "none")
    cases = manifest["cases"]
    origins = {}
    for name, entry in cases.items():
        projection = entry["projection"]
        if name != entry["source"]:
            assert projection == cases[entry["source"]]["projection"]
            continue
        if entry["cir"] is None:
            assert projection["status"] == "inapplicable" and projection["reason"]
            assert "file" not in projection
            continue
        if name.startswith(("parcel/", "modelica/")):
            assert projection["status"] == "unmeasured" and projection["reason"]
            assert "file" not in projection
            continue
        origins[name] = projection["origin"]
        graph = CIRGraph.from_dict(json.loads((root / entry["cir"]).read_bytes()))
        expected = export("gnn.model", graph, config=DEFAULTS)
        assert expected.loss is not None and not expected.tools
        assert (root / projection["file"]).read_bytes() == expected.artifact("model.gnn.md").data
        assert json.loads((root / projection["loss"]).read_bytes()) == expected.loss.to_dict()
        record = json.loads((root / projection["record"]).read_bytes())
        assert record["source"] == name and record["cir_graph_id"] == graph.graph_id
        assert record["status"] == projection["status"]
        assert record["validated"] is False and record["reader"] == "disabled"
        emission = record["export"]
        assert emission["diagnostics"] == ["GC-GNN-020"]
        assert emission["outcome"] == "ok_with_warnings"
        assert emission["artifacts"] == [a.ref() for a in expected.artifacts]
        assert emission["loss_report"] == content_hash(expected.loss.to_dict())
        assert emission["completion_required"] == graph.metadata.get("completion_required", [])
        if name in {"examples/cwl.workflow", "examples/sysml.v2.api", "roundtrips/graphml.graph"}:
            assert projection["status"] == "empty_state_space"
        elif emission["completion_required"] or emission["unspecified"] or emission["loss_codes"]:
            assert projection["status"] == "partial"
        else:
            assert projection["status"] == "unvalidated"
    assert sum(v == "supplemental" for v in origins.values()) == 26
    assert sum(v == "gallery" for v in origins.values()) == 4


def test_export_offline_twice(monkeypatch, tmp_path, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Gallery extraction must not contact a service or launch a program")

    monkeypatch.setenv(ENV_VAR, "configured-but-disabled-for-gallery")
    monkeypatch.setattr(tools, "execute", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    first = tmp_path / "first copy"
    second = tmp_path / "second"
    _run("--artifacts", first)
    _run("--artifacts", second)
    assert os.environ[ENV_VAR] == "configured-but-disabled-for-gallery"
    files = _files(first)
    assert files == _files(second)
    files.pop("manifest.json")
    manifest = json.loads((first / "manifest.json").read_bytes())
    assert manifest["sha256"] == files
    assert manifest["scope"] == "native"
    assert manifest["gallery_evidence"]["hash"] == file_hash(
        gallery.ROOT / "docs/gallery-evidence.json"
    )
    assert manifest["reader_only"] == ["gnn.format", "gnn.render", "jani.model"]
    assert manifest["optional_only"] == [
        "arviz.posterior",
        "gymnasium.env",
        "pettingzoo.env",
        "spm.mdp",
    ]
    assert "gbif.occ" in manifest["unmeasured"]
    assert "examples/pomdp.cassandra" in manifest["cases"]
    assert "roundtrips/jani.model" not in manifest["cases"]
    for name in [*files, "manifest.json"]:
        path = first / name
        assert not path.is_symlink() and not path.stat().st_mode & 0o111
        assert str(gallery.ROOT).encode() not in path.read_bytes()
        assert str(tmp_path).encode() not in path.read_bytes()
    assert str(tmp_path) not in capsys.readouterr().out


@pytest.mark.parametrize("other", ["--gnn", "--include-models", "--write", "--check"])
def test_output_modes_are_exclusive(monkeypatch, tmp_path, other):
    monkeypatch.setattr(gallery, "measure", lambda **kwargs: pytest.fail("unexpected replay"))
    with pytest.raises(SystemExit) as error:
        _run("--artifacts", tmp_path / "out", other)
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_json_modes_still_print_only_the_original_reports(monkeypatch, tmp_path, replay, capsys):
    monkeypatch.chdir(tmp_path)
    default = {k: v for k, v in replay.items() if k != "models"}
    for args, expected in (([], default), (["--include-models"], replay)):
        _run(*args)
        assert capsys.readouterr().out == json.dumps(expected, indent=2, sort_keys=True) + "\n"
    assert not list(tmp_path.iterdir())


def test_existing_destinations_and_symlinks_are_untouched(tmp_path, replay, monkeypatch, capsys):
    sentinel = tmp_path / "keep"
    sentinel.write_bytes(b"keep")
    folder = tmp_path / "empty"
    folder.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(folder, target_is_directory=True)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    for dest in (sentinel, folder, alias, dangling):
        with pytest.raises(FileExistsError):
            gallery_artifacts.write_artifacts(gallery.ROOT, dest, replay, replay["models"])
    assert alias.is_symlink() and dangling.is_symlink() and not dangling.exists()
    assert sentinel.read_bytes() == b"keep" and not list(folder.iterdir())
    with pytest.raises(ValueError, match="outside"):
        gallery_artifacts.write_artifacts(tmp_path, tmp_path / "inside", replay, replay["models"])
    monkeypatch.setattr(gallery, "measure", lambda **kwargs: replay.copy())
    with pytest.raises(SystemExit) as error:
        _run("--artifacts", alias)
    assert error.value.code == 1
    message = capsys.readouterr().err
    assert "exist" in message and str(tmp_path) not in message


def test_reject_unsafe_model_name_before_writing(tmp_path, replay):
    report = deepcopy(replay)
    report["examples"]["pomdp.cassandra"]["input"][0]["name"] = "../wrong"
    with pytest.raises(ValueError, match="unsafe"):
        gallery_artifacts.write_artifacts(gallery.ROOT, tmp_path / "new", report, report["models"])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["missing", "swapped", "codes", "altered"])
def test_stream_bundle_rejects_inconsistent_loss_before_writing(problem, replay, tmp_path):
    report = deepcopy(replay)
    case = report["examples"]["xes.log"]
    if problem == "missing":
        del case["loss_report"]
    elif problem == "swapped":
        case["loss_report"] = report["examples"]["observation.jsonl"]["loss_report"]
    elif problem == "codes":
        case["loss_codes"] = ["LOSS-XES-TIME"]
    else:
        report["models"]["loss_reports"][case["loss_report"]]["achieved_level"] = "L3"
    with pytest.raises(ValueError, match="loss report"):
        gallery_artifacts.write_artifacts(gallery.ROOT, tmp_path / "out", report, report["models"])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["changed", "missing", "encoding", "file", "cir", "loss"])
def test_reject_inconsistent_replay_before_writing(problem, replay, monkeypatch, tmp_path):
    report = deepcopy(replay)
    case = report["examples"]["pomdp.cassandra"]
    models = report["models"]
    ref = case["input"][0]
    if problem == "changed":
        case["stages"][1]["outcome"] = "ok_with_warnings"
    elif problem == "missing":
        del models["loss_reports"][case["stages"][-1]["loss_report"]]
    elif problem == "encoding":
        models["files"][ref["hash"]]["encoding"] = "other"
    elif problem == "file":
        models["files"][ref["hash"]]["data"] += "!"
    elif problem == "cir":
        models["cir"][case["cir_graph_id"]]["provenance"] = {"machine": "local"}
    else:
        models["loss_reports"][case["stages"][1]["loss_report"]]["items"] = []
    monkeypatch.setattr(gallery, "measure", lambda **kwargs: report)
    with pytest.raises(SystemExit) as error:
        _run("--artifacts", tmp_path / "output")
    assert error.value.code == 1 and not list(tmp_path.iterdir())


def test_refused_supplement_has_no_model(monkeypatch, replay, tmp_path):
    def refuse(*args, **kwargs):
        assert os.environ[ENV_VAR] == "none"
        return OperationResult.refused("export", "gnn.model", ["control"])

    monkeypatch.setattr(gallery_artifacts, "export", refuse)
    root = tmp_path / "output"
    gallery_artifacts.write_artifacts(gallery.ROOT, root, replay, replay["models"])
    cases = json.loads((root / "manifest.json").read_bytes())["cases"]
    projection = cases["examples/pomdp.cassandra"]["projection"]
    assert projection["status"] == "refused"
    assert projection["file"] is None and projection["loss"] is None
    record = json.loads((root / projection["record"]).read_bytes())
    assert record["export"]["reasons"] == ["control"]
    assert record["export"]["artifacts"] == []
    assert not (root / "examples/pomdp.cassandra/gnn/model.gnn.md").exists()


@pytest.mark.parametrize("problem", ["reader", "warning", "loss", "refused_with_output"])
def test_reject_unexpected_projection_results(monkeypatch, replay, tmp_path, problem):
    def unexpected(*args, **kwargs):
        emitted = export(*args, **kwargs)
        if problem == "reader":
            emitted.tools = [{"name": "gnn"}]
        elif problem == "warning":
            emitted.diagnostics.clear()
        elif problem == "loss":
            emitted.loss = None
        else:
            emitted = OperationResult.refused("export", "gnn.model", ["control"])
            emitted.artifacts.append(Artifact("model.gnn.md", "text/markdown", "unexpected"))
        return emitted

    monkeypatch.setattr(gallery_artifacts, "export", unexpected)
    with pytest.raises(ValueError, match="projection"):
        gallery_artifacts.write_artifacts(gallery.ROOT, tmp_path / "new", replay, replay["models"])
    assert not list(tmp_path.iterdir())


def test_helper_is_source_only():
    project = tomllib.loads((gallery.ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    sdist = project["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    wheel, source_only = _provenance_files()
    name = "scripts/gallery_artifacts.py"
    assert name in sdist and name in source_only and name not in wheel
