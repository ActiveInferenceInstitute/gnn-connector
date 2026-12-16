"""Inspect release archives and exercise both in fresh environments outside the checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def inspect_archives(wheel: Path, sdist: Path) -> int:
    schemas = {p.name: p.read_bytes() for p in (ROOT / "spec").iterdir() if p.is_file()}
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        bundled = {
            name.removeprefix("gnn_connector/_schemas/"): archive.read(name)
            for name in members
            if name.startswith("gnn_connector/_schemas/")
        }
        if bundled != schemas:
            raise ValueError("Wheel schemas differ from the repository")
        for suffix in ("/licenses/NOTICE", "/licenses/LICENSE", "/licenses/LICENSES/CC-BY-4.0.txt"):
            if not any(name.endswith(suffix) for name in members):
                raise ValueError(f"Wheel lacks {suffix}")
    with tarfile.open(sdist) as archive:
        names = {
            member.name.partition("/")[2] for member in archive.getmembers() if member.isfile()
        }
        required = {
            "NOTICE",
            "REUSE.toml",
            "SECURITY.md",
            "docs/distribution.md",
            "docs/gallery.md",
            "docs/bandit.md",
            "scripts/bandit_check.py",
            "docs/api.md",
            "scripts/api_reference.py",
            "docs/manuscript/calendar-reader.json",
            "docs/manuscript/calendar-reader-main.json",
            "docs/manuscript/calendar-reader-dec15.json",
            "docs/manuscript/calendar-reader-sensing.json",
            "docs/manuscript/calendar-reader-matrix.json",
            "docs/manuscript/reference-readers.json",
            "scripts/check_calendar_reader.py",
            "scripts/reference_readers.py",
            "examples/models/two_armed_bandit.gnn.md",
        }
        if not required <= names:
            raise ValueError(f"Source archive is missing {sorted(required - names)}")
        if any(name.startswith((".aii/", ".github/", ".git/", "output/")) for name in names):
            raise ValueError("Source archive contains repository operations or local output")
    return len(schemas)


def run(argv: list[str], cwd: Path) -> str:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["GNN_CONNECTOR_GNN_PYTHON"] = "none"
    return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout


def smoke(archive: Path, work: Path, *, with_mcp: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(dir=work) as directory:
        root = Path(directory)
        env = root / "venv"
        run(["uv", "venv", "--python", sys.executable, str(env)], root)
        bindir = env / ("Scripts" if os.name == "nt" else "bin")
        python = str(bindir / ("python.exe" if os.name == "nt" else "python"))
        cli = str(bindir / ("gnn-connector.exe" if os.name == "nt" else "gnn-connector"))
        requirement = f"gnn-connector[mcp] @ {archive.as_uri()}" if with_mcp else str(archive)
        run(["uv", "pip", "install", "--python", python, requirement], root)
        version = run([cli, "--version"], root).strip()
        if version.split()[-1] != VERSION:
            raise ValueError(f"Unexpected installed version {version}")
        if with_mcp:
            run(
                [
                    python,
                    "-I",
                    "-c",
                    "import mcp; from gnn_connector.interfaces.mcp_server import serve",
                ],
                root,
            )
        for args in (["list"], ["describe", "dot.graph"], ["catalog"]):
            if not json.loads(run([cli, *args], root)):
                raise ValueError(f"{args[0]} returned an empty result")
        (root / "sample.dot").write_text("digraph { sensor -> estimate; }\n")
        imported = json.loads(run([cli, "import", "dot.graph", "sample.dot"], root))
        if imported["outcome"] not in {"ok", "ok_with_warnings"}:
            raise ValueError(f"Import failed: {imported['reasons']}")
        result = json.loads(run([cli, "roundtrip", "dot.graph", "sample.dot"], root))["data"]
        if not result["pass"] or result["level_achieved"] != "L1" or result["differences"]:
            raise ValueError("Sample did not preserve the declared structural projection")
        job = json.loads(
            run(
                [
                    cli,
                    "run",
                    "--source",
                    "dot.graph=sample.dot",
                    "--connectors",
                    "dot.graph",
                    "--out-root",
                    "runs",
                ],
                root,
            )
        )
        replay = json.loads(run([cli, "reproduce", job["run_dir"]], root))
        if not replay["reproduced"]:
            raise ValueError("Sample workflow did not reproduce")
    return {
        "artifact": archive.name,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "version": version,
        "roundtrip": result["level_achieved"],
        "reproduced": True,
        "mcp": with_mcp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    args = parser.parse_args()
    dist = args.dist.resolve()
    wheel = dist / f"gnn_connector-{VERSION}-py3-none-any.whl"
    sdist = dist / f"gnn_connector-{VERSION}.tar.gz"
    count = inspect_archives(wheel, sdist)
    with tempfile.TemporaryDirectory() as directory:
        receipts = [smoke(p, Path(directory), with_mcp=p == sdist) for p in (wheel, sdist)]
    print(json.dumps({"schemas_verified": count, "installations": receipts}, indent=2))


if __name__ == "__main__":
    main()
