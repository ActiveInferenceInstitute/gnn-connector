# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Exercise the optional Linux job without fetching or running a vendor binary."""

import hashlib
import re
import subprocess
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    from scripts import prepare_verifytapn as prepare

    archive = tmp_path / "release.zip"
    with ZipFile(archive, "w") as package:
        package.writestr("tools/check", b"control")
        package.writestr("extra", b"unrelated")
    monkeypatch.setattr(
        prepare,
        "RELEASE",
        {
            "member": "tools/check",
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "sha256": hashlib.sha256(b"control").hexdigest(),
        },
    )
    return prepare, archive, tmp_path / "engine"


def test_prepare_only_the_selected_member_once(bundle):
    prepare, archive, engine = bundle
    prepare.extract(archive, engine)
    assert engine.read_bytes() == b"control"
    assert engine.stat().st_mode & 0o777 == 0o700
    assert set(engine.parent.iterdir()) == {archive, engine}
    engine.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        prepare.extract(archive, engine)
    assert engine.read_bytes() == b"keep"


def test_refuse_unverified_bytes_before_opening_the_zip(bundle):
    prepare, archive, engine = bundle
    archive.write_bytes(b"invalid zip")
    with pytest.raises(ValueError, match="archive SHA-256"):
        prepare.extract(archive, engine)
    assert not engine.exists()


def test_refuse_other_member_even_in_verified_zip(bundle):
    prepare, archive, engine = bundle
    prepare.RELEASE["member"] = "extra"
    with pytest.raises(ValueError, match="executable SHA-256"):
        prepare.extract(archive, engine)
    assert not engine.exists()


@pytest.mark.parametrize("limit", ["MAX_ARCHIVE", "MAX_ENGINE"])
def test_require_bounded_files_even_with_matching_hashes(bundle, monkeypatch, limit):
    prepare, archive, engine = bundle
    monkeypatch.setattr(prepare, limit, 1)
    with pytest.raises(ValueError, match="size"):
        prepare.extract(archive, engine)
    assert not engine.exists()


def test_native_workflow_requires_explicit_opt_in_on_main():
    raw = (ROOT / ".github/workflows/linux-native.yml").read_text()
    workflow = yaml.safe_load(raw)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"run_tapaal"}
    assert inputs["run_tapaal"]["type"] == "boolean"
    assert inputs["run_tapaal"]["default"] is False
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets" not in raw.lower() and "sudo" not in raw
    (job,) = workflow["jobs"].values()
    assert "permissions" not in job and "environment" not in job
    assert job["if"] == "github.ref == 'refs/heads/main' && inputs.run_tapaal"
    assert job["runs-on"] == "ubuntu-24.04"
    actions = [step for step in job["steps"] if "uses" in step]
    source = yaml.safe_load((ROOT / ".github/workflows/linux.yml").read_text())
    checkout, uv = [s for s in source["jobs"]["verify"]["steps"] if "uses" in s]
    digest = actions[1]["with"].pop("checksum")
    assert re.fullmatch("[0-9a-f]{64}", digest) and digest != uv["with"].pop("checksum")
    assert actions == [checkout, uv]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "scripts/prepare_verifytapn.py --download" in commands
    assert "scripts/check_linux.py --native tapaal" in commands
    assert "sha256sum --strict --check SHA256SUMS" in commands


def test_reader_requirements_export_separately_with_hashes():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["tool"]["uv"]["default-groups"] == ["dev"]
    direct = {"defusedxml", "jsonschema", "numpy", "psutil", "pydantic", "pyyaml"}
    assert set(project["dependency-groups"]["gnn-reader"]) == direct
    export = subprocess.check_output(
        ["uv", "export", "--frozen", "--only-group", "gnn-reader", "--no-header", "--no-annotate"],
        cwd=ROOT,
        text=True,
        timeout=30,
    )
    packages = [line for line in export.splitlines() if line and not line[0].isspace()]
    names = {line.partition("==")[0] for line in packages}
    assert direct | {"pydantic-core", "referencing"} <= names
    assert names.isdisjoint({"generalized-notation-notation", "gnn-connector", "pytest", "mcp"})
    assert len(re.findall(r"(?m)^\S+==.*\n +--hash=sha256:[a-f0-9]{64}", export)) == len(packages)
