# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Keep the shipped data, source examples and retained output traceable offline."""

import hashlib
import io
import json
import re
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from scripts.check_distribution import VERSION, inspect_archives

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "src/gnn_connector/data"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
SDIST = PROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
LICENSES = PROJECT["project"]["license-files"]
INDEX = DATA / "provenance.toml"
MANUSCRIPT_VERIFIER_FILES = {
    "docs/manuscript/config.yaml",
    "docs/manuscript/variables.json",
    "docs/manuscript/figures/atlas-cover.svg",
    "docs/manuscript/figures/atlas-graphml.svg",
    "docs/manuscript/figures/atlas-dot.svg",
    "docs/manuscript/figures/atlas-refusal.svg",
    "docs/manuscript/figures/atlas-readers.svg",
}


def test_data_inventory_covers_each_material_and_companion_once():
    assert "data/provenance.toml" in (ROOT / "NOTICE").read_text()
    inventory = tomllib.loads(INDEX.read_text(encoding="utf-8"))
    expected = {
        path.relative_to(DATA).as_posix()
        for directory in ("calibrations", "catalogs", "mappings", "profiles", "schemas", "vendor")
        for path in (DATA / directory).rglob("*")
        if path.is_file()
    }
    expected.add("tools/tapaal-pin.json")
    covered = []
    for entry in inventory["package"].values():
        assert entry["origin"].strip() and entry["sha256"]
        assert entry["kind"] in {"vendored", "catalog", "subset", "calibration", "configuration"}
        for companion in entry.get("companion_sha256", {}):
            assert all(
                Path(path).is_relative_to(Path(companion).parent) for path in entry["sha256"]
            )
        for files in (entry["sha256"], entry.get("companion_sha256", {})):
            for path, digest in files.items():
                assert hashlib.sha256((DATA / path).read_bytes()).hexdigest() == digest, path
                covered.append(path)
    assert sorted(covered) == sorted(expected)


def test_source_inputs_and_recorded_outputs_are_distinct():
    inventory = tomllib.loads(INDEX.read_text(encoding="utf-8"))
    inputs = []
    for entry in inventory["examples"].values():
        assert entry["origin"].strip()
        for path, digest in entry["sha256"].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
            inputs.append(path)
    gallery = json.loads((ROOT / "docs/gallery-evidence.json").read_bytes())
    records = inventory["records"]
    assert records.keys() == gallery["retained_records"].keys()
    for path, description in records.items():
        assert description.strip()
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        assert gallery["retained_records"][path] == "sha256:" + actual, path
    assert set(SDIST) >= MANUSCRIPT_VERIFIER_FILES
    expected = [
        p
        for p in SDIST
        if p.startswith(("examples/", "tests/corpus/", "tests/fixtures/", "docs/manuscript/"))
        and p not in MANUSCRIPT_VERIFIER_FILES
    ]
    assert sorted([*inputs, *records]) == sorted(expected)


def test_record_credits_match_the_retained_producers():
    records = tomllib.loads(INDEX.read_text(encoding="utf-8"))["records"]
    for path, description in records.items():
        record = json.loads((ROOT / path).read_bytes())
        if path.startswith("docs/manuscript/calendar-reader"):
            assert record["reader"]["commit"] in description
        if path.endswith("Tank.linearization.json"):
            assert record["compiler"] in description
        if path.endswith("reference-readers.json"):
            for case in ("sysml", "cypher"):
                assert record[case]["reference"] in description
        if path.endswith("tapaal/runs.json"):
            pin = json.loads((DATA / "tools/tapaal-pin.json").read_bytes())
            assert f"{pin['engine']} {pin['version']}" in description
            assert record["platform"] in description


@pytest.fixture(scope="module")
def release_files():
    """Read the inspected parts once, independently of the provenance index."""
    paths = {ROOT / item for item in [*SDIST, *LICENSES]}
    paths.update((ROOT / "spec").iterdir())
    paths.update(DATA.rglob("*"))
    return {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in sorted(paths)
        if path.is_file() and "__pycache__" not in path.parts
    }


def inspect_samples(files, operation=None, target=None):
    """Exercise the archive reader offline without retaining builds in pytest's cache."""
    prefix = f"gnn_connector-{VERSION}"
    with tempfile.TemporaryDirectory() as directory:
        wheel = Path(directory) / "sample.whl"
        sdist = Path(directory) / "sample.tar"
        with zipfile.ZipFile(wheel, "w") as package, tarfile.open(sdist, "w") as source:
            for name, content in files.items():
                edit = operation if name == target else None
                if edit != "omit-source":
                    data = b"changed" if edit == "change-source" else content
                    member = tarfile.TarInfo(f"{prefix}/{name}")
                    member.size = len(data)
                    source.addfile(member, io.BytesIO(data))
                if name.startswith("src/"):
                    dest = name.removeprefix("src/")
                elif name.startswith("spec/"):
                    dest = "gnn_connector/_schemas/" + name.removeprefix("spec/")
                elif name in LICENSES:
                    dest = f"{prefix}.dist-info/licenses/{name}"
                elif edit == "include-wheel":
                    dest = name
                else:
                    continue
                if edit != "omit-wheel":
                    package.writestr(dest, b"changed" if edit == "change-wheel" else content)
        return inspect_archives(wheel, sdist)


def test_archive_inspection_accepts_the_declared_split(release_files):
    schemas = [p for p in (ROOT / "spec").iterdir() if p.is_file()]
    assert inspect_samples(release_files) == len(schemas)


@pytest.mark.parametrize(
    "operation,path",
    [
        ("change-wheel", "NOTICE"),
        ("omit-wheel", "LICENSES/Unlicense.txt"),
        ("change-wheel", "src/gnn_connector/data/provenance.toml"),
        ("change-wheel", "src/gnn_connector/data/vendor/asyncapi/NOTICE"),
        ("change-wheel", "src/gnn_connector/data/schemas/stix2.1/common/core.json"),
        ("omit-source", "src/gnn_connector/data/catalogs/BPL-LICENSE.txt"),
        ("change-source", "REUSE.toml"),
        ("change-source", "docs/manuscript/reference-readers.json"),
        ("change-source", "examples/gallery/inputs.yaml"),
        ("omit-source", "scripts/gallery_examples.py"),
        ("include-wheel", "examples/gallery/inputs.yaml"),
        ("include-wheel", "scripts/gallery_examples.py"),
        ("omit-source", "examples/modelica/Tank.linearization.json"),
        ("omit-source", "tests/fixtures/tapaal/runs.json"),
        ("include-wheel", "tests/fixtures/tapaal/runs.json"),
    ],
)
def test_archive_inspection_rejects_drift(release_files, operation, path):
    with pytest.raises(ValueError, match=re.escape(Path(path).name)):
        inspect_samples(release_files, operation, path)
