"""Check Git source downloads against the package, manuscript and license declarations."""

import io
import subprocess
import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_sdist_includes_the_manuscript_verifier_inputs() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    included = set(project["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"])
    required = {
        "scripts/manuscript_evidence.py",
        "scripts/manuscript_atlas.py",
        "docs/manuscript/config.yaml",
        "docs/manuscript/variables.json",
        "docs/manuscript/reference-readers.json",
        "docs/manuscript/evidence.json",
        "docs/gallery.md",
        "scripts/reference_readers.py",
        "examples/sysml/vehicle.sysml",
        "tests/corpus/tools/graphviz_appendix_e.dot",
        "tests/corpus/tools/networkx_style_lab.graphml",
        "docs/manuscript/figures/atlas-cover.svg",
        "docs/manuscript/figures/atlas-graphml.svg",
        "docs/manuscript/figures/atlas-dot.svg",
        "docs/manuscript/figures/atlas-refusal.svg",
        "docs/manuscript/figures/atlas-readers.svg",
    }
    assert required <= included


def test_source_download_matches_reviewed_distribution(tmp_path: Path) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    sdist = project["tool"]["hatch"]["build"]["targets"]["sdist"]
    sources = set(sdist["only-include"]) | set(project["project"]["license-files"])
    sources.update(
        {
            ".gitattributes",
            "README.md",
            ".github/GNN.md",
            "tests/contract/test_public_examples.py",
            "tests/contract/test_gnn_reader.py",
            "tests/contract/test_gnn_render_receipt.py",
            "tests/corpus/gnn/desk_controls.gnn.md",
            "tests/corpus/gnn/instrument_needles.gnn.md",
            "tests/contract/test_formal_exports.py",
            "tests/contract/test_prism_results.py",
            "tests/contract/test_eventb.py",
            "tests/contract/test_storm.py",
            "tests/fixtures/storm/runs.json",
            "tests/fixtures/storm_pomdp/runs.json",
            "tests/contract/test_tapaal.py",
            "tests/corpus/tools/parcel.pnml",
            "tests/fixtures/tapaal/runs.json",
            "tests/contract/test_local_inputs.py",
            "tests/contract/test_opcua_observe.py",
            "tests/contract/test_darwincore.py",
            "tests/contract/test_modelica.py",
            "tests/fixtures/modelica/runs.json",
            "tests/fixtures/modelica/Offset.linearized.mo",
            "tests/contract/test_gallery_artifacts.py",
            "tests/contract/test_gallery_examples.py",
            "tests/contract/test_gallery_index.py",
            "tests/contract/test_gallery_optional.py",
            "tests/contract/test_stream_loss.py",
            "docs/schema-guide.md",
            "scripts/connector_docs.py",
            "scripts/connector_docs.py.lock",
            "scripts/connector_docs.css",
            "tests/contract/test_connector_docs.py",
            "scripts/connector_gallery.py",
            "scripts/check_gnn_reader.py",
            "scripts/check_gnn_formats.py",
            "scripts/check_gnn_render.py",
            "scripts/check_modelica.py",
            "scripts/check_storm.py",
            "scripts/check_eventb.py",
            "scripts/rodin/RodinCheck.java",
            "scripts/rodin/SupportTactics.java",
            ".gitignore",
            ".github/gnn-pin.json",
            ".github/modelica-pin.json",
            "run.sh",
            "scripts/manuscript_evidence.py",
            "scripts/manuscript_atlas.py",
            "tests/contract/test_manuscript_atlas.py",
            "examples/bpmn/order_to_cash.bpmn",
            "examples/modelica/Tank.mo",
            "examples/modelica/Tank.linearization.json",
            "tests/contract/test_source_archive.py",
        }
    )
    rights = tomllib.loads((ROOT / "REUSE.toml").read_text())["annotations"]
    for grant in rights:
        patterns = grant["path"]
        for pattern in [patterns] if isinstance(patterns, str) else patterns:
            if pattern.startswith("docs/"):
                sources.add(pattern)
    expected = set()
    for name in sources:
        path = ROOT / name
        assert path.exists(), name
        paths = path.rglob("*") if path.is_dir() else [path]
        expected.update(
            p.relative_to(ROOT).as_posix()
            for p in paths
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}
        )

    # Exercise new and legacy checkout-only files even when running from an extracted archive.
    withheld = {
        "local/fixture.json",
        ".github/workflows/ci.yml",
        "SPEC.md",
        "docs/unreviewed.md",
        "docs/manuscript/unreviewed.md",
        "examples/gallery/unreviewed.yaml",
        "examples/models/new.gnn.md",
        "examples/modelica/unreviewed.mo",
        "docs/gallery-unreviewed.json",
        "scripts/gallery_artifacts.local.py",
        "out/gallery/manifest.json",
        "docs/reader/index.html",
        "scripts/connector_docs.local.css",
        "tests/corpus/README.md",
        "tests/corpus/gnn/unreviewed.gnn.md",
        "tests/fixtures/model/external.xml",
        "tests/fixtures/gallery/local.json",
        "tests/fixtures/modelica/omc",
        "tests/fixtures/modelica/local.mo",
        "tests/fixtures/modelica/local.json",
        "tests/fixtures/storm/storm",
        "tests/fixtures/storm_pomdp/storm-pomdp",
        "tests/fixtures/storm/local.json",
        "tests/fixtures/tapaal/local.xml",
        "tests/fixtures/tapaal/verifytapn64",
        "src/gnn_connector/data/vendor/new-upstream/fixture.json",
    }
    for name in expected | withheld:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / ".gitattributes").write_bytes((ROOT / ".gitattributes").read_bytes())

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=tmp_path)

    git("init", "--quiet")
    git("add", "--force", "--all")
    tree = git("write-tree").decode().strip()
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", tree))) as archive:
        archived = {member.name for member in archive if member.isfile()}
    assert archived == expected
