# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Exercise the offline reader independently of GNN and the manuscript toolchain."""

import json
import os
import re
import subprocess
import tomllib
from copy import deepcopy
from html import escape
from pathlib import Path

import pytest
from scripts import connector_docs as docs

ROOT = Path(__file__).resolve().parents[2]


def test_guide_reports_only_the_coverage_declared_by_the_gallery():
    gallery = (ROOT / "docs/gallery-index.md").read_text(encoding="utf-8")
    entries = [line for line in gallery.splitlines() if line.startswith("| [`")]
    unknown = sum(row.split("|")[-2].strip().startswith("Unmeasured") for row in entries)
    guide = " ".join((ROOT / "docs/README.md").read_text(encoding="utf-8").split())
    assert f"links {len(entries) - unknown} of {len(entries)} entries to cases or controls" in guide
    assert f"marks {unknown} unmeasured" in guide


def test_documentation_inputs_cover_the_public_views():
    sources = docs.Sources(ROOT)
    assert {
        "docs/README.md",
        "docs/schema-guide.md",
        "docs/first_use.md",
        "docs/api.md",
        "docs/gallery.md",
        "docs/gallery-index.md",
        "docs/connectors/README.md",
        ".github/GNN.md",
        "docs/decisions/0003-fidelity-projections.md",
    } <= sources.guides
    assert sources.schemas == {p.relative_to(ROOT).as_posix() for p in (ROOT / "spec").iterdir()}
    assert "spec/cir.schema.json" in sources.schemas
    assert "spec/cir-shapes.ttl" in sources.schemas
    assert sources.records >= {
        "docs/gallery-evidence.json",
        "docs/manuscript/evidence.json",
        "docs/manuscript/reference-readers.json",
        "tests/fixtures/tapaal/runs.json",
        "examples/modelica/Tank.linearization.json",
    }
    assert sources.manifests and len(sources.manifests) == len(
        list((ROOT / "src/gnn_connector/data/manifests").glob("*.yaml"))
    )


def test_schema_guide_tracks_the_definitions_and_checks():
    sources = docs.Sources(ROOT)
    assert b"](schema-guide.md)" in sources.read("docs/README.md")
    guide = sources.read("docs/schema-guide.md").decode()
    rows = re.findall(r"^\| \[`([^`]+)`\]\(\.\./(spec/[^)]+)\) \| (.+) \|$", guide, re.M)
    assert sorted(path for _, path, _ in rows) == sorted(sources.schemas)
    for label, path, detail in rows:
        assert label == Path(path).name.removesuffix(".schema.json")
        assert "](../src/gnn_connector/" in detail, label
    links = re.findall(r"\]\(([^)]+)\)", guide)
    assert {
        "api.md#capability_catalog",
        "api.md#roundtrip",
        "api.md#validate_target",
        "decisions/0003-fidelity-projections.md#decision",
        "gallery-index.md#control-cases",
        "gallery-evidence.json",
        "manuscript/evidence.json",
        "manuscript/reference-readers.json",
        "reference-readers.md#what-the-external-engines-establish",
    } <= set(links)
    for link in links:
        target, _ = docs.resolve("docs/schema-guide.md", link)
        sources.read(target)
    for symbol, module in re.findall(r"\[`([\w.]+)`\]\(\.\./(src/[^)]+\.py)\)", guide):
        owner, _, name = symbol.rpartition(".")
        source = sources.read(module).decode()
        if owner:
            assert f"class {owner}" in source, (module, symbol)
        assert f"def {name}(" in source, (module, symbol)


def test_explicit_output_schema_checks():
    """Check actual outputs and copies missing a required field, independently of emission."""
    from gnn_connector.core.schemas import SCHEMA_NAMES, schema_errors, validator
    from gnn_connector.interfaces import api

    for name in SCHEMA_NAMES:
        assert validator(name).schema == json.loads(
            (ROOT / f"spec/{name}.schema.json").read_bytes()
        )

    catalog = api.capability_catalog()
    assert not schema_errors("capability-catalog", catalog)
    incomplete = deepcopy(catalog)
    del incomplete["connectors"][0]["manifest"]["id"]
    errors = schema_errors("capability-catalog", incomplete)
    assert any(message.startswith("connectors/0/manifest:") for message in errors)

    for connector, file in (
        ("dot.graph", "graphviz_appendix_e.dot"),
        ("graphml.graph", "networkx_style_lab.graphml"),
    ):
        result = api.roundtrip(connector, ROOT / "tests/corpus/tools" / file)
        assert result.data["pass"] and result.data["level_achieved"] == "L1"
        stages = result.data["stages"]
        assert [stage["operation"] for stage in stages] == ["import", "export", "import"]
        for stage in stages:
            loss = stage["loss"]
            assert not schema_errors("loss-report", loss)
            assert schema_errors("loss-report", {k: v for k, v in loss.items() if k != "items"})


def test_schema_index_rejects_an_omitted_view(monkeypatch):
    names = docs.Sources.names
    monkeypatch.setattr(
        docs.Sources,
        "names",
        lambda self, directory, pattern: (
            names(self, directory, pattern) - {"spec/loss-report.schema.json"}
        ),
    )
    with pytest.raises(ValueError, match="loss-report"):
        docs.Sources(ROOT)


@pytest.mark.parametrize(
    "link",
    [
        "missing.html",
        "#absent",
        "guide.html#wrong",
        "/index.html",
        "../index.html",
        "%2e%2e/index.html",
        "//example.org/page",
    ],
)
def test_reject_broken_or_nonportable_links(link):
    with pytest.raises(ValueError, match=r"index\.html"):
        docs.check_links(
            {
                "index.html": f'<a href="{link}">bad</a><a href="guide.html">good</a>'.encode(),
                "guide.html": b'<h1 id="guide">Guide</h1>',
            }
        )


def test_require_local_images_unique_targets_and_reachable_pages():
    for bad in (
        b'<img alt="Diagram" src="https://example.org/model.png">',
        b'<img alt="Diagram" src="missing.png">',
        b'<img src="diagram.png">',
        b'<p id="same"></p><h2 id="same">Duplicate</h2>',
    ):
        with pytest.raises(ValueError):
            docs.check_links({"index.html": bad})
    with pytest.raises(ValueError, match=r"unused\.html"):
        docs.check_links({"index.html": b"<h1>Home</h1>", "unused.html": b"<h1>Lost</h1>"})


def test_reject_unreviewed_input():
    sources = docs.Sources(ROOT)
    for name in ("../README.md", ".git/config", "docs/local.md", "/rooted.md"):
        with pytest.raises(ValueError):
            sources.read(name)


@pytest.mark.parametrize(
    "changed",
    ["docs/manuscript/evidence.json", "examples/sysml/vehicle.sysml", "docs/gallery-evidence.json"],
)
def test_reject_changed_measurement_or_example(monkeypatch, changed):
    read = docs.Sources.read

    def altered(self, name):
        data = read(self, name)
        return data + b" " if name == changed else data

    monkeypatch.setattr(docs.Sources, "read", altered)
    with pytest.raises(ValueError) as error:
        docs.Sources(ROOT)
    assert changed in str(error.value)


@pytest.mark.skipif(
    os.getenv("GNN_CONNECTOR_DOCS") != "1",
    reason="set GNN_CONNECTOR_DOCS=1 after syncing the separate documentation script",
)
def test_build_an_offline_reader_twice(tmp_path):
    def run(*args, ok=True):
        result = subprocess.run(
            ["uv", "run", "--offline", "--frozen", "scripts/connector_docs.py", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert (result.returncode == 0) == ok, result.stderr
        return result

    def files(root):
        return {
            p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
        }

    site = tmp_path / "local reader"
    run("--check")
    run("--output", str(site))
    run("--output", str(tmp_path / "second"))
    pages = files(site)
    assert pages == files(tmp_path / "second")
    docs.check_links(pages)
    assert b"Skip to content" in pages["index.html"]
    assert b"<pre" in pages["api.html"] and b"roundtrip(" in pages["api.html"]
    assert b"<table" in pages["connectors/index.html"]
    assert b'aria-current="page"' in pages["gallery-index.html"]
    assert b"LOSS-DOT-ATTRIBUTES" in pages["gallery.html"]
    assert b"Unmeasured" in pages["gallery-index.html"] and b"&lt;L1" in pages["gallery-index.html"]
    assert b'id="local-examples"' in pages["gallery-index.html"]
    assert b"files/examples/gallery/inputs.yaml.html" in pages["gallery-index.html"]
    assert b'id="native-round-trip-1"' in pages["gallery.html"]
    assert b"{{" not in pages["manuscript/02_results.html"]
    assert b"LOSS-DOT-ATTRIBUTES" in pages["manuscript/02_results.html"]
    assert b"references.bib" in pages["manuscript/01_methods.html"]
    assert b"references.bib.html#foster2007" in pages["manuscript/01_methods.html"]
    assert b"{width=" not in pages["manuscript/01_methods.html"]
    assert b"figures/native-roundtrip.png" in pages["manuscript/01_methods.html"]
    assert (
        b"Fidelity claims are tested projections"
        in pages["decisions/0003-fidelity-projections.html"]
    )
    report = json.loads((ROOT / "docs/gallery-evidence.json").read_bytes())
    sources = docs.Sources(ROOT)
    for path in (
        sources.schemas
        | sources.manifests
        | set(report["retained_records"])
        | {
            "docs/gallery-evidence.json",
            "LICENSE",
            "NOTICE",
            "LICENSES/CC-BY-4.0.txt",
        }
    ):
        assert pages[f"raw/{path}"] == (ROOT / path).read_bytes()
        assert f"files/{path}.html" in pages
    assert b"connector-dot.graph" in pages["connectors/index.html"]
    assert b"connector-dot.graph" in pages["gallery-index.html"]
    for name in sources.guides:
        assert docs.guide_page(name) in pages
    for name in sources.records:
        assert name.encode() in pages["records.html"]
    guide = pages["schema-guide.html"]
    assert b'href="schema-guide.html"' in pages["index.html"]
    assert b'href="../schema-guide.html"' in pages["spec/index.html"]
    assert b'href="schema-guide.html#replay-the-checks"' in pages["records.html"]
    for name in re.findall(r'href="files/(src/[^"]+\.py)\.html"', guide.decode()):
        original = (ROOT / name).read_bytes()
        assert pages[f"raw/{name}"] == original
        assert escape(original.decode()).encode() in pages[f"files/{name}.html"]
    for name in sources.schemas:
        assert name.encode() in pages["spec/index.html"]
        key = f"schema-{Path(name).name}"
        assert f'id="{key}"'.encode() in guide
        assert f'href="files/{name}.html"'.encode() in guide
        assert f'href="../../schema-guide.html#{key}"'.encode() in pages[f"files/{name}.html"]
    incomplete = guide.replace(b'id="schema-cir.schema.json"', b"")
    with pytest.raises(ValueError, match=r"schema-cir\.schema\.json"):
        docs.check_links(pages | {"schema-guide.html": incomplete})
    inventory = "src/gnn_connector/data/provenance.toml"
    origins = tomllib.loads(pages[f"raw/{inventory}"].decode())
    for name in origins["records"]:
        assert b"provenance.toml.html" in pages[f"files/{name}.html"]
    for entry in origins["examples"].values():
        for name in entry["sha256"]:
            assert pages[f"raw/{name}"] == (ROOT / name).read_bytes()
    for name, data in pages.items():
        assert str(ROOT).encode() not in data
        if name.endswith(".html"):
            assert b"<script" not in data and b'lang="en"' in data
    assert "exists" in run("--output", str(site), ok=False).stderr
    assert "outside" in run("--output", str(ROOT / "docs"), ok=False).stderr
    assert files(site) == pages
