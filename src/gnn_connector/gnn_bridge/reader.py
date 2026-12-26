"""Read GNN models through the pinned GNN parser in a leased child process.

GNN-Connector never imports ``gnn`` in its own process (GC-ARCH-001/002). The
interpreter that hosts GNN is found in this order:

1. ``GNN_CONNECTOR_GNN_PYTHON`` (an explicit interpreter path; ``none`` disables GNN),
2. ``<project>/.gnn-venv/bin/python`` created by ``./run.sh gnn-env`` from
   ``.github/gnn-pin.json``,
3. the current interpreter, if it can import ``gnn``.

If none is found, reads return ``unavailable`` with the reason, never a guess.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import (
    EXPLICIT_PROFILES,
    calendar_profile,
    is_calendar_version,
)
from gnn_connector.core.schemas import retained_run_validator, schema_errors
from gnn_connector.runtime.lease import LeaseLimits, LeaseRecord, resolve_executable, run_lease

PROBE = Path(__file__).resolve().parent / "probe.py"
ENV_VAR = "GNN_CONNECTOR_GNN_PYTHON"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PARSER_LIMITS = LeaseLimits(cpu_seconds=120, memory_mb=4096, wall_seconds=300)
SUPPORTED_EXTRACTION_MAJOR = "1."
#: Readers whose records the bridge adapts: GNN's ``gnn.model_record`` contract
#: and the probe's own composition (GNN builds without it). Calendar-version
#: readers also require the qualified public model-record contract and source revision.
SUPPORTED_RECORD_READERS = frozenset({"gnn-model-record/v1", "composed"})
CAPABILITIES_SCHEMA = "gnn-capabilities/v1"


@dataclass(frozen=True)
class GNNInterpreter:
    python: str
    origin: str  # env | project-venv | current


def _venv_python(root: Path) -> Path:
    return root / ".gnn-venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def locate_interpreter(project_root: Path | None = None) -> GNNInterpreter | None:
    explicit = os.environ.get(ENV_VAR)
    if explicit is not None and explicit.lower() in ("", "none", "off"):
        return None  # explicitly disabled (hermetic tests, air-gapped use)
    if explicit:
        return GNNInterpreter(explicit, "env")
    for root in (project_root, Path.cwd(), PROJECT_ROOT):
        if root is not None and _venv_python(root).exists():
            return GNNInterpreter(str(_venv_python(root)), "project-venv")
    if importlib.util.find_spec("gnn") is not None:
        return GNNInterpreter(sys.executable, "current")
    return None


@dataclass
class GNNReadResult:
    outcome: Outcome
    record: dict[str, Any] | None = None
    diagnostics: list[Diagnostic] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    lease: LeaseRecord | None = None
    interpreter: GNNInterpreter | None = None

    @property
    def tool(self) -> dict[str, Any]:
        gnn = (self.record or {}).get("gnn", {})
        return {
            "name": "gnn",
            "version": gnn.get("version"),
            "commit": gnn.get("commit"),
            "interpreter": self.interpreter.origin if self.interpreter else None,
        }


def _probe_command(args: list[str], interpreter: GNNInterpreter) -> list[str]:
    return [interpreter.python, "-I", str(PROBE), *args]


def _run_probe(args: list[str], interpreter: GNNInterpreter) -> LeaseRecord:
    return run_lease(_probe_command(args, interpreter), limits=PARSER_LIMITS)


@cache
def gnn_identity(python: str) -> dict[str, Any] | None:
    lease = _run_probe(["--identity"], GNNInterpreter(python, "probe"))
    if not lease.ok:
        return None
    try:
        data = json.loads(lease.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _matches_reader(result: GNNReadResult) -> bool:
    # An interpreter path can be reused by a different installation between
    # admission and the leased operation. Bind the response to the selected pair.
    if result.interpreter is None:
        return False
    selected = gnn_identity(result.interpreter.python)
    actual = result.tool
    return bool(
        selected
        and selected.get("version")
        and all(selected.get(key) == actual.get(key) for key in ("version", "commit"))
    )


def read_gnn(path: Path, *, project_root: Path | None = None, strict: bool = True) -> GNNReadResult:
    """Parse and extract one GNN Markdown model with the pinned parser."""
    interpreter = locate_interpreter(project_root)
    if interpreter is None:
        return GNNReadResult(
            Outcome.UNAVAILABLE,
            reasons=[f"no GNN interpreter: set {ENV_VAR} or run ./run.sh gnn-env"],
        )
    lease = _run_probe([str(Path(path).resolve())], interpreter)
    if not lease.ok:
        stderr = lease.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
        return GNNReadResult(
            Outcome.FAILED,
            reasons=[
                f"GNN probe failed (exit {lease.exit_code}, timed_out={lease.timed_out}): "
                + (lease.error or " | ".join(stderr))
            ],
            lease=lease,
            interpreter=interpreter,
        )
    try:
        record = json.loads(lease.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        record = None
    if not isinstance(record, dict):
        return GNNReadResult(
            Outcome.FAILED,
            reasons=["GNN probe returned an invalid response"],
            lease=lease,
            interpreter=interpreter,
        )
    result = GNNReadResult(Outcome.OK, record, lease=lease, interpreter=interpreter)
    problems = schema_errors("gnn-record", record)
    if problems:
        result.outcome = Outcome.FAILED
        result.reasons.extend(f"gnn-record: {p}" for p in problems)
        return result
    if not _matches_reader(result):
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append("GNN model record differs from the selected reader identity")
        return result
    reader = record["gnn"].get("reader")
    if reader is not None and reader not in SUPPORTED_RECORD_READERS:
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append(
            f"GNN model record {reader} is not a supported contract "
            f"({', '.join(sorted(SUPPORTED_RECORD_READERS))})"
        )
        return result
    identity = record["gnn"]
    package_version = identity.get("version")
    if package_version and is_calendar_version(package_version):
        profile = calendar_profile(package_version, identity.get("commit"))
        if (
            reader != "gnn-model-record/v1"
            or profile is None
            or (profile in EXPLICIT_PROFILES and interpreter.origin != "env")
        ):
            result.outcome = Outcome.UNAVAILABLE
            result.reasons.append(
                "GNN calendar reader lacks a qualified source revision, selection or model record"
            )
            return result
    version = identity.get("extraction_schema_version")
    if version is not None and not str(version).startswith(SUPPORTED_EXTRACTION_MAJOR):
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append(f"GNN extraction schema {version} is not 1.x")
        return result
    for message in record["parse"]["errors"]:
        result.diagnostics.append(error("GC-GNN-001", f"GNN parser: {message}"))
    for message in record["parse"]["warnings"]:
        result.diagnostics.append(warning("GC-GNN-002", f"GNN parser: {message}"))
    for message in record.get("extraction_errors", []):
        result.diagnostics.append(
            (error if strict else warning)("GC-GNN-003", f"GNN extraction: {message}")
        )
    if record.get("extraction") is None:
        result.diagnostics.append(error("GC-GNN-004", "GNN extraction produced no state space"))
    for message in (record.get("compliance") or {}).get("errors", []):
        result.diagnostics.append(
            (error if strict else warning)(
                "GC-GNN-011",
                f"GNN compliance: {message}",
                repair_hint="GNN requires GNNSection, GNNVersionAndFlags, ModelName, "
                "ModelAnnotation, StateSpaceBlock, Connections, InitialParameterization, "
                "Time and Footer with content",
            )
        )
    verdict = record.get("typecheck") or {}
    if verdict.get("verdict") is not True:
        result.diagnostics.append(
            (error if strict else warning)(
                "GC-GNN-010",
                f"GNN type checker did not return clean True (got {verdict.get('raw')})",
                repair_hint="GNN requires GNNSection, GNNVersionAndFlags, ModelName, "
                "StateSpaceBlock and Connections",
            )
        )
    if record.get("model_kinds") is None:
        result.diagnostics.append(
            warning("GC-GNN-005", f"model kinds unavailable: {record.get('model_kinds_error')}")
        )
    return result


def typecheck_gnn(paths: list[Path], *, project_root: Path | None = None) -> GNNReadResult:
    """Run GNN's type checker; only the boolean ``True`` is a clean verdict."""
    interpreter = locate_interpreter(project_root)
    if interpreter is None:
        return GNNReadResult(
            Outcome.UNAVAILABLE,
            reasons=[f"no GNN interpreter: set {ENV_VAR} or run ./run.sh gnn-env"],
        )
    lease = _run_probe(["--typecheck", *(str(Path(p).resolve()) for p in paths)], interpreter)
    if not lease.ok:
        return GNNReadResult(
            Outcome.FAILED,
            reasons=["GNN type checker did not run"],
            lease=lease,
            interpreter=interpreter,
        )
    try:
        verdict = json.loads(lease.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        verdict = None
    if not isinstance(verdict, dict):
        return GNNReadResult(
            Outcome.FAILED,
            reasons=["GNN type checker returned an invalid response"],
            lease=lease,
            interpreter=interpreter,
        )
    if verdict.get("verdict") is True:
        return GNNReadResult(Outcome.OK, verdict, lease=lease, interpreter=interpreter)
    return GNNReadResult(
        Outcome.FAILED,
        verdict,
        diagnostics=[error("GC-GNN-010", f"GNN type checker returned {verdict.get('raw')}")],
        reasons=["GNN type check is not clean"],
        lease=lease,
        interpreter=interpreter,
    )


def run_format_probe(args: list[str], *, project_root: Path | None = None) -> GNNReadResult:
    """Run one of the probe's format modes and return its JSON as ``record``.

    ``args`` is ``["--formats"]``, ``["--export-format", FORMAT, FILE]`` or
    ``["--import-format", FORMAT, FILE]``; GNN's own serializer or parser for
    FORMAT runs in the leased child, never in this process.
    """
    interpreter = locate_interpreter(project_root)
    if interpreter is None:
        return GNNReadResult(
            Outcome.UNAVAILABLE,
            reasons=[f"no GNN interpreter: set {ENV_VAR} or run ./run.sh gnn-env"],
        )
    lease = _run_probe(args, interpreter)
    if not lease.ok:
        stderr = lease.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        return GNNReadResult(
            Outcome.FAILED,
            reasons=[
                f"GNN format probe failed (exit {lease.exit_code}, timed_out={lease.timed_out}): "
                + (lease.error or " | ".join(stderr))
            ],
            lease=lease,
            interpreter=interpreter,
        )
    try:
        payload = json.loads(lease.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    if not isinstance(payload, dict) or (
        args[0] == "--render" and not isinstance(payload.get("gnn"), dict)
    ):
        return GNNReadResult(
            Outcome.FAILED,
            reasons=["GNN probe returned an invalid response"],
            lease=lease,
            interpreter=interpreter,
        )
    result = GNNReadResult(Outcome.OK, payload, lease=lease, interpreter=interpreter)
    if args[0] in ("--export-format", "--import-format", "--render") and not _matches_reader(
        result
    ):
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append("GNN probe differs from the selected reader identity")
    return result


_CAPABILITIES: dict[tuple[str, str | None], tuple[Outcome, dict[str, Any] | None, str]] = {}


def _capabilities(python: str, kinds: str | None) -> tuple[Outcome, dict[str, Any] | None, str]:
    """One capability answer per (interpreter, kind set); a failed probe is not kept."""
    key = (python, kinds)
    if key not in _CAPABILITIES:
        answer = _probe_capabilities(python, kinds)
        if answer[0] is Outcome.FAILED:
            return answer
        _CAPABILITIES[key] = answer
    return _CAPABILITIES[key]


def _probe_capabilities(
    python: str, kinds: str | None
) -> tuple[Outcome, dict[str, Any] | None, str]:
    args = ["--capabilities"] if kinds is None else ["--capabilities", kinds]
    lease = _run_probe(args, GNNInterpreter(python, "probe"))
    if not lease.ok:
        stderr = lease.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        return (
            Outcome.FAILED,
            None,
            f"GNN capability probe failed (exit {lease.exit_code}, timed_out={lease.timed_out}): "
            + (lease.error or " | ".join(stderr)),
        )
    try:
        payload = json.loads(lease.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    if not isinstance(payload, dict):
        return Outcome.FAILED, None, "GNN capability probe returned an invalid response"
    if not payload.get("available"):
        return Outcome.UNAVAILABLE, None, str(payload.get("reason") or "no gnn.capabilities")
    document = payload.get("document")
    if not isinstance(document, dict):
        return Outcome.FAILED, None, "GNN capability probe returned an invalid response"
    if document.get("schema") != CAPABILITIES_SCHEMA:
        return (
            Outcome.UNAVAILABLE,
            None,
            f"GNN capability document {document.get('schema')} is not {CAPABILITIES_SCHEMA}",
        )
    return Outcome.OK, document, ""


def gnn_capabilities(
    kinds: tuple[str, ...] | None = None, *, project_root: Path | None = None
) -> GNNReadResult:
    """GNN's ``gnn-capabilities/v1`` document (what ``gnn capabilities`` prints), read in
    the leased child; with ``kinds``, its ``admission`` entry answers which render
    frameworks admit that model-kind set (``gnn capabilities --kinds``).

    ``unavailable`` when there is no GNN interpreter or the GNN build has no
    capability document (GNN 5.4.x); the answer is then unknown, never guessed.
    Answers are cached per interpreter and kind set."""
    interpreter = locate_interpreter(project_root)
    if interpreter is None:
        return GNNReadResult(
            Outcome.UNAVAILABLE,
            reasons=[f"no GNN interpreter: set {ENV_VAR} or run ./run.sh gnn-env"],
        )
    outcome, document, reason = _capabilities(
        interpreter.python, None if kinds is None else ",".join(sorted(kinds))
    )
    return GNNReadResult(
        outcome, document, reasons=[reason] if reason else [], interpreter=interpreter
    )


def run_render_probe(
    framework: str, path: Path, *, project_root: Path | None = None
) -> GNNReadResult:
    """Render one GNN Markdown model with GNN's renderer for ``framework`` in the leased child.

    The probe (``--render FRAMEWORK FILE``) calls ``gnn.render.process_render``
    for exactly that framework and returns GNN's verdict (``status``: success,
    unsupported or failed, with GNN's message), the rendered artifacts' text and
    GNN's render receipt; no renderer code runs in this process.
    """
    args = ["--render", framework, str(path.resolve())]
    result = run_format_probe(args, project_root=project_root)
    if result.outcome.succeeded:
        lease, interpreter = result.lease, result.interpreter
        if (
            not lease
            or not interpreter
            or lease.command != _probe_command(args, interpreter)
            or not lease.executable
            or lease.executable != resolve_executable(interpreter.python)
        ):
            result.outcome = Outcome.FAILED
            result.reasons.append("GNN render lease does not match the requested command")
    return result


class GNNRunEvidenceError(ValueError):
    """The pinned reader could not verify retained GNN evidence."""


def replay_gnn_run(directory: Path, run_id: str | None) -> dict[str, Any]:
    """Check the retained run in the checkout's pinned reader and return its binding."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise GNNRunEvidenceError("--gnn-run-dir requires --gnn-run-id")
    pin_path = PROJECT_ROOT / ".github/gnn-pin.json"
    if not pin_path.is_file():
        raise GNNRunEvidenceError(
            "GNN run replay requires a Connector checkout with its reader pin"
        )
    try:
        revision = json.loads(pin_path.read_text(encoding="utf-8"))["commit"]
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise GNNRunEvidenceError("GNN run replay requires a valid reader pin") from exc
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(c not in "0123456789abcdef" for c in revision)
    ):
        raise GNNRunEvidenceError("GNN run replay requires a valid reader pin")
    interpreter = locate_interpreter(PROJECT_ROOT)
    if interpreter is None:
        raise GNNRunEvidenceError("GNN run replay requires ./run.sh gnn-env")
    lease = _run_probe(["--replay", str(directory), run_id, revision], interpreter)
    if not lease.ok or lease.truncated:
        raise GNNRunEvidenceError("GNN run evidence could not be verified")
    try:
        record: dict[str, Any] = json.loads(lease.stdout)
    except (ValueError, UnicodeError) as exc:
        raise GNNRunEvidenceError("GNN run replay returned invalid evidence") from exc
    if not retained_run_validator().is_valid(record):
        raise GNNRunEvidenceError("GNN run replay returned invalid evidence")
    if record["gnn"]["commit"] != revision or record["replay"]["run_id"] != run_id:
        raise GNNRunEvidenceError("GNN run replay identity mismatch")
    return record
