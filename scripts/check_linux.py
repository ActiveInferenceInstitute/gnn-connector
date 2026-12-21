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
from pathlib import Path

from defusedxml import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def results(report: Path) -> dict[str, int]:
    """A successful pytest exit alone can mean every selected test was skipped."""
    cases = list(ElementTree.parse(report).iter("testcase"))
    skipped = sum(case.find("skipped") is not None for case in cases)
    if any(case.find(tag) is not None for case in cases for tag in ("failure", "error")):
        raise ValueError("test report contains failures or errors")
    if len(cases) == skipped:
        raise ValueError("no passing test executed")
    return {"passed": len(cases) - skipped, "skipped": skipped}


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
    run(out, "build", "uv", "build", "--no-sources", "-o", str(out), SOURCE_DATE_EPOCH=epoch)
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


def verify(out: Path, native: str | None) -> None:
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
        run(
            out,
            native,
            "./run.sh",
            "test",
            "-m",
            f"{native} and live",
            f"--junitxml={out}/tests.xml",
            PYTEST_ADDOPTS="",
        )
    else:
        source(out, head)
    counts = results(out / "tests.xml")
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
    parser.add_argument("--native", choices=("modelica", "tapaal", "storm", "prism"))
    args = parser.parse_args()
    try:
        verify(args.output.resolve(), args.native)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Linux verification failed: {exc}\n")
