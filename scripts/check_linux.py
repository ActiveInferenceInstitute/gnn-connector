# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Verify a clean Linux checkout or run one explicitly selected native test group."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from defusedxml import ElementTree

ROOT = Path(__file__).resolve().parents[1]
NATIVE_MARKERS = {
    "modelica": "modelica and live",
    "tapaal": "tapaal and live",
    "storm": "storm and live and not prism",
    "prism": "prism and live",
}


def native_test_args(
    native: str, *, archives: Path | None = None, download: bool = False
) -> tuple[str, ...]:
    """Both Storm controls and PRISM comparisons run the selected Storm programs."""
    plugin = ("-p", "scripts.check_storm") if native in {"storm", "prism"} else ()
    if download or archives is not None:
        if native not in {"modelica", "storm", "prism"} or (download and archives is not None):
            raise ValueError("select one ARM64 group and one package source")
        source = ("--arm64-download",) if download else ("--arm64-archives", str(archives))
        plugin += ("-p", "scripts.prepare_arm64", "--arm64-group", native, *source)
    return (*plugin, "-m", NATIVE_MARKERS[native])


def results(report: Path) -> dict[str, int]:
    """A successful pytest exit alone can mean every selected test was skipped."""
    cases = list(ElementTree.parse(report).iter("testcase"))
    skipped = sum(case.find("skipped") is not None for case in cases)
    if any(case.find(tag) is not None for case in cases for tag in ("failure", "error")):
        raise ValueError("test report contains failures or errors")
    if len(cases) == skipped:
        raise ValueError("no passing test executed")
    return {"passed": len(cases) - skipped, "skipped": skipped}


def prepared_results(report: Path, group: str, *, download: bool = False) -> dict:
    """A prepared run requires every selected engine and no skipped controls."""
    if results(report)["skipped"]:
        raise ValueError("prepared native tests must not skip controls")
    needed = {"arm64"} if group == "modelica" else {"arm64", "storm", "storm_pomdp"}
    records = {}
    for item in ElementTree.parse(report).iter("property"):
        name = item.get("name")
        if name in needed:
            data = json.loads(item.get("value", ""))
            if name in records or not isinstance(data, dict) or not data:
                raise ValueError(f"duplicate or empty native identity: {name}")
            records[name] = data
    if records.keys() != needed:
        raise ValueError("missing native identity")
    arm = records["arm64"]
    expected = {"modelica": {"omc"}, "storm": set(), "prism": {"prism", "java"}}[group]
    programs = arm.get("programs")
    if (
        arm.get("group") != group
        or arm.get("source") != ("download" if download else "archives")
        or not arm.get("inputs")
        or not arm.get("runtime_sha256")
        or not isinstance(programs, dict)
        or programs.keys() != expected
        or not all(
            isinstance(v, dict) and v.get("version") and v.get("sha256") for v in programs.values()
        )
    ):
        raise ValueError("incomplete or mismatched native identity")
    return records


def run(out: Path, name: str, *args: str, **env: str) -> str:
    """Keep each check's output and exit status, including on failure."""
    print("+", shlex.join(args), flush=True)
    proc = subprocess.run(args, cwd=ROOT, env=os.environ | env, capture_output=True, text=True)
    with (out / "commands.jsonl").open("a") as log:
        print(json.dumps({"step": name, "argv": args, "exit": proc.returncode}), file=log)
    (out / f"{name}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode or name != "gallery":
        print(proc.stdout + proc.stderr, end="", flush=True)
    proc.check_returncode()
    return proc.stdout.strip()


def check_source_wheel(out: Path, epoch: str) -> None:
    """The public Git download must rebuild the same wheel as the sdist."""
    (wheel,) = out.glob("*.whl")
    with tempfile.TemporaryDirectory() as tmp:
        source_dir = Path(tmp) / "source"
        with tarfile.open(out / "source.tar") as archive:
            archive.extractall(source_dir, filter="data")
        run(
            out,
            "rebuild",
            "uv",
            "build",
            "--no-sources",
            "--wheel",
            "-o",
            tmp,
            str(source_dir),
            SOURCE_DATE_EPOCH=epoch,
        )
        if (Path(tmp) / wheel.name).read_bytes() != wheel.read_bytes():
            raise ValueError("wheels built from the Git archive and sdist differ")


def source(out: Path, head: str) -> None:
    reader = os.getenv("GNN_CONNECTOR_GNN_PYTHON", str(ROOT / ".gnn-venv/bin/python"))
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_bytes())
    version = run(out, "reader-python", reader, "-I", "--version")
    probe = "src/gnn_connector/gnn_bridge/probe.py"
    identity = json.loads(run(out, "reader", reader, "-I", probe, "--identity"))
    if not version.startswith("Python 3.14.") or identity != {
        "commit": pin["commit"],
        "version": pin["tag"].removeprefix("v"),
    }:
        raise ValueError("expected the default pinned reader on Python 3.14")
    run(out, "gnn", "./run.sh", "gnn")
    run(out, "all", "./run.sh", "all", PYTEST_ADDOPTS=shlex.join([f"--junitxml={out}/tests.xml"]))
    run(out, "gallery", "./run.sh", "gallery", "--gnn")

    run(out, "archive", "git", "archive", "--format=tar", "-o", str(out / "source.tar"), head)
    epoch = run(out, "epoch", "git", "show", "-s", "--format=%ct", head)
    run(
        out,
        "build",
        "uv",
        "build",
        "--no-sources",
        "--no-create-gitignore",
        "-o",
        str(out),
        SOURCE_DATE_EPOCH=epoch,
    )
    check_source_wheel(out, epoch)
    constraints = out / "constraints.txt"
    run(
        out,
        "export",
        "uv",
        "export",
        "--frozen",
        "--no-emit-project",
        "--no-dev",
        "--extra",
        "mcp",
        "--quiet",
        "-o",
        str(constraints),
    )
    run(
        out,
        "distribution",
        sys.executable,
        "scripts/check_distribution.py",
        str(out),
        UV_CONSTRAINT=str(constraints),
    )


def clean_head() -> str:
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT):
        raise ValueError("expected a clean checkout")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def verify(
    out: Path, native: str | None, *, archives: Path | None = None, download: bool = False
) -> None:
    prepared = download or archives is not None
    if prepared and native is None:
        raise ValueError("select --native for ARM64 package preparation")
    if sys.platform != "linux":
        raise ValueError("run verification on Linux")
    if out.is_relative_to(ROOT):
        raise ValueError("choose a new results directory outside the checkout")
    head = clean_head()
    out.mkdir(mode=0o700)
    context = {
        "commit": head,
        "python": platform.python_version(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "native": native,
    }
    print(json.dumps(context), flush=True)
    (out / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    run(out, "git", "git", "--version")
    run(out, "uv", "uv", "--version")
    if native:
        args = native_test_args(native, archives=archives, download=download)
        # The pytest console loads -p plugins before applying pyproject's pythonpath.
        plugin_env = {"PYTHONPATH": str(ROOT)} if "-p" in args else {}
        run(
            out,
            native,
            "./run.sh",
            "test",
            *args,
            f"--junitxml={out}/tests.xml",
            PYTEST_ADDOPTS="",
            **plugin_env,
        )
    else:
        source(out, head)
    counts = results(out / "tests.xml")
    if prepared and native:
        identities = prepared_results(out / "tests.xml", native, download=download)
        print(json.dumps(identities, sort_keys=True))
        (out / "native.json").write_text(json.dumps(identities, indent=2) + "\n")
    if clean_head() != head:
        raise ValueError("checkout changed during verification")
    print(json.dumps(counts))
    (out / "results.json").write_text(json.dumps(counts, indent=2) + "\n")
    files = sorted(p for p in out.iterdir() if p.is_file())
    with (out / "SHA256SUMS").open("x") as sums:
        for path in files:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            print(f"{digest}  {path.name}", file=sums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new directory outside the checkout")
    parser.add_argument("--native", choices=NATIVE_MARKERS)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--archives", type=Path, help="use local ARM64 packages offline")
    inputs.add_argument("--download", action="store_true", help="fetch pinned ARM64 packages")
    args = parser.parse_args()
    try:
        archives = args.archives.resolve() if args.archives is not None else None
        verify(args.output.resolve(), args.native, archives=archives, download=args.download)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Linux verification failed: {exc}\n")
