"""Environment readiness reporting and batch tool building for gnn-connector.

Extracted verbatim from :mod:`gnn_connector.runtime.tools`, which re-exports
every public helper under its original name.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gnn_connector.runtime.tool_specs import BPL
from gnn_connector.runtime.tools import (
    PROJECT_ROOT,
    REPORT_SCHEMA,
    BuildError,
    EnvKind,
    RunStore,
    ToolSpec,
    _bin,
    _shebang_ok,
    build,
    file_sha256,
    get,
    locate,
    locate_container_runtime,
    locate_java,
    read_pin,
    specs,
    tool_record,
)


# ------------------------------------------------------- environment report (#153)
def host_prerequisites(spec: ToolSpec | str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Host binaries and download availability required to build ``spec``."""
    spec = get(spec)
    pin = read_pin(spec, root)
    required: list[str] = []
    if spec.kind is EnvKind.UV_VENV:
        required.append("uv")
    elif spec.kind is EnvKind.JAR:
        required.append("java")
    elif spec.kind is EnvKind.CONTAINER:
        required.append("docker|podman")
    elif spec.kind is EnvKind.SOURCE:
        if any(isinstance(s, Mapping) and s.get("git") for s in pin.get("sources") or []):
            required.append("git")
        for step in pin.get("build") or []:
            run_cmd = step.get("run") if isinstance(step, Mapping) else None
            if isinstance(run_cmd, list) and run_cmd:
                exe = str(run_cmd[0])
                if not exe.startswith(".") and "/" not in exe and exe not in required:
                    required.append(exe)
    for item in pin.get("prereqs") or []:
        name = str(item)
        if name not in required:
            required.append(name)

    missing: list[str] = []
    for req in required:
        if req == "java":
            if locate_java() is None:
                missing.append("java")
        elif req == "docker|podman":
            if locate_container_runtime() is None:
                missing.append("docker|podman")
        elif shutil.which(req) is None:
            missing.append(req)

    downloads = spec.kind in (EnvKind.NATIVE, EnvKind.JAR, EnvKind.ARCHIVE)
    download_pinned = (
        not downloads or bool(pin.get("url")) or isinstance(pin.get("archive"), Mapping)
    )
    return {
        "required": required,
        "missing": missing,
        "download_pinned": download_pinned,
        "ready": not missing and download_pinned and bool(pin),
    }


def _frozen_env_status(root: Path) -> dict[str, Any]:
    """Status of the repository's frozen environments (.venv, .gnn-venv, .bpl-venv)."""
    envs: dict[str, Any] = {}
    venv_py = _bin(root / ".venv", "python")
    envs["project_venv"] = {
        "path": ".venv",
        "present": venv_py.is_file(),
        "shebang_ok": _shebang_ok(_bin(root / ".venv", "gnn-connector"))
        if _bin(root / ".venv", "gnn-connector").is_file()
        else None,
    }
    gnn_pin: dict[str, Any] = {}
    try:
        gnn_pin = json.loads((root / ".github" / "gnn-pin.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        gnn_pin = {}
    gnn_py = _bin(root / ".gnn-venv", "python")
    envs["gnn_venv"] = {
        "path": ".gnn-venv",
        "present": gnn_py.is_file(),
        "pinned_tag": gnn_pin.get("tag"),
        "pinned_commit": gnn_pin.get("commit"),
    }
    bpl_pin = read_pin(BPL, root)
    bpl_exe = _bin(root / ".bpl-venv", "bplc")
    envs["bpl_venv"] = {
        "path": ".bpl-venv",
        "present": bpl_exe.is_file(),
        "shebang_ok": _shebang_ok(bpl_exe) if bpl_exe.is_file() else None,
        "pinned_version": bpl_pin.get("version"),
        "pinned_commit": bpl_pin.get("commit"),
    }
    return envs


def environment_report(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Versioned report separating host prerequisites, frozen environments,
    record/replay evidence, real-tool conformance, and unavailable tools (#153)."""
    import platform

    host_tools = {}
    for cmd in ("uv", "git", "java", "cc", "gcc", "make", "cmake", "perl", "docker", "podman"):
        host_tools[cmd] = shutil.which(cmd) if cmd != "java" else locate_java()

    record_replay: dict[str, Any] = {}
    real_tool: dict[str, Any] = {}
    unavailable: dict[str, Any] = {}
    fixtures_dir = root / "tests" / "fixtures"

    for spec in specs():
        runs_path = fixtures_dir / spec.name / "runs.json"
        if runs_path.is_file():
            try:
                store = RunStore.load(runs_path, spec.name)
                record_replay[spec.name] = {
                    "path": str(runs_path.relative_to(root)),
                    "runs": len(store.runs),
                    "has_identity": store.identity is not None,
                    "sha256": file_sha256(runs_path),
                }
            except ValueError as exc:
                record_replay[spec.name] = {
                    "path": str(runs_path.relative_to(root)),
                    "error": str(exc),
                }
        prereq = host_prerequisites(spec, root)
        found = locate(spec, root)
        if found is not None:
            rec = tool_record(spec, found)
            entry: dict[str, Any] = {
                "kind": spec.kind.value,
                "marker": spec.test_marker,
                "origin": found.origin,
                "path": found.path,
                "identity": rec,
                "matches_pin": bool(rec.get("matches_pin")),
            }
            if spec.kind is EnvKind.UV_VENV:
                entry["shebang_ok"] = _shebang_ok(Path(found.path))
            real_tool[spec.name] = entry
        else:
            pin = read_pin(spec, root)
            reason = (
                f"missing host prerequisites: {', '.join(prereq['missing'])}"
                if prereq["missing"]
                else (
                    str(pin.get("obtain") or "no download pinned")
                    if not prereq["download_pinned"]
                    else spec.missing_reason()
                )
            )
            unavailable[spec.name] = {
                "kind": spec.kind.value,
                "marker": spec.test_marker,
                "reason": reason,
                "missing_prerequisites": prereq["missing"],
                "download_pinned": prereq["download_pinned"],
                "has_replay": spec.name in record_replay,
            }

    return {
        "schema": REPORT_SCHEMA,
        "host_prerequisites": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "tools": host_tools,
        },
        "frozen_environments": _frozen_env_status(root),
        "record_replay_evidence": record_replay,
        "real_tool_conformance": real_tool,
        "unavailable_tools": unavailable,
        "counts": {
            "registered": len(specs()),
            "with_replay": len(record_replay),
            "available": len(real_tool),
            "unavailable": len(unavailable),
        },
    }


def build_all(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Attempt to build every buildable pinned tool, summarizing built/unavailable/failed (#153)."""
    built: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    failed: dict[str, str] = {}
    for spec in specs():
        if spec.builder:
            continue
        prereq = host_prerequisites(spec, root)
        if not prereq["download_pinned"]:
            pin = read_pin(spec, root)
            unavailable[spec.name] = str(pin.get("obtain") or "no download pinned")
            continue
        if prereq["missing"]:
            unavailable[spec.name] = f"missing host prerequisites: {', '.join(prereq['missing'])}"
            continue
        try:
            built[spec.name] = build(spec, root)
        except BuildError as exc:
            failed[spec.name] = str(exc)
    return {
        "schema": REPORT_SCHEMA,
        "built": built,
        "unavailable": unavailable,
        "failed": failed,
        "counts": {
            "built": len(built),
            "unavailable": len(unavailable),
            "failed": len(failed),
        },
    }
