"""Find and run the pinned BPL compiler ``bplc`` in leased child processes.

BPL never runs in this process (GC-ARCH-002). ``bplc`` is the ``bpl`` entry of
the tool registry (:data:`gnn_connector.runtime.tools.BPL`); it is found in this
order:

1. ``GNN_CONNECTOR_BPL`` (an explicit ``bplc`` path; ``none``/``off``/empty disables BPL),
2. ``<project>/.bpl-venv/bin/bplc`` created by ``./run.sh bpl-env`` from
   ``.github/bpl-pin.json``,
3. ``bplc`` on ``PATH``.

Every run goes through :func:`gnn_connector.runtime.tools.run`: a fresh scratch
directory as its working directory (``bplc`` writes ``artifacts/<command>/...``
relative to it), an argv list, rlimits and the lease environment allowlist, so
no API key reaches BPL. ``TZ=UTC`` is set because ``bplc simulate`` stamps
traces with naive local time (``datetime.now()``): pinning the zone makes those
stamps UTC. Only the subcommands in :data:`ALLOWED` run; ``sop-generate`` (BPL's
LLM workflow) never does. Captured runs for the hermetic suite live in
``tests/fixtures/bpl/runs.json`` (``scripts/refresh_bpl_fixtures.py``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseLimits, LeaseRecord

SPEC = tools.BPL
ENV_VAR = SPEC.env_var
PROJECT_ROOT = tools.PROJECT_ROOT
PIN_PATH = PROJECT_ROOT / SPEC.pin_file
ALLOWED = SPEC.subcommands or frozenset()
DEFAULT_LIMITS = SPEC.profile.limits()
LEASE_ENV = dict(SPEC.lease_env)
TRACE_TIMEZONE = "UTC"
IDENTITY_PROBE = tools.DISTRIBUTION_PROBE
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]")

Bplc = tools.Location  # path, origin: env | project-venv | path


def locate_bplc(project_root: Path | None = None) -> Bplc | None:
    return tools.locate(SPEC, project_root)


def pinned_commit() -> str | None:
    value = tools.read_pin(SPEC).get("commit")
    return str(value) if value else None


@cache
def bplc_identity(path: str) -> dict[str, Any]:
    """``{version, commit}`` of the ``bpl`` distribution beside ``bplc`` (``bplc`` has
    no ``--version``); empty when the interpreter cannot be found or asked."""
    return tools.probe_identity(SPEC, Bplc(path, "env"))


def tool_record(bplc: Bplc) -> dict[str, Any]:
    identity = bplc_identity(bplc.path)
    commit = identity.get("commit")
    return {
        "name": "bplc",
        "version": identity.get("version"),
        "commit": commit,
        "matches_pin": commit is not None and commit == pinned_commit(),
        "origin": bplc.origin,
    }


@dataclass
class BplcRun:
    """One ``bplc`` invocation: lease, stdout manifest, upstream diagnostics, files."""

    subcommand: str
    lease: LeaseRecord
    manifest: dict[str, Any] | None = None
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)
    unparsed_stderr: str = ""

    @property
    def exit_code(self) -> int | None:
        return self.lease.exit_code


def source_filename(name: str) -> str:
    stem = _SAFE_NAME.sub("_", Path(name).name) or "protocol"
    if stem[0] in ".-":  # never an option or a hidden file
        stem = "_" + stem
    return stem if stem.endswith(".bpl") else f"{stem}.bpl"


def _parse_streams(run: BplcRun) -> None:
    for line in run.lease.stdout.decode("utf-8", "replace").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            run.manifest = value
    leftovers = []
    for line in run.lease.stderr.decode("utf-8", "replace").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            if line.strip():
                leftovers.append(line)
            continue
        if isinstance(value, dict) and isinstance(value.get("diagnostics"), list):
            run.diagnostics.extend(d for d in value["diagnostics"] if isinstance(d, dict))
        else:
            leftovers.append(line)
    run.unparsed_stderr = "\n".join(leftovers[-20:])


def run_bplc(
    bplc: Bplc,
    subcommand: str,
    *,
    source: bytes,
    source_name: str,
    args: Sequence[str] = (),
    outputs: Sequence[str] = (),
    limits: LeaseLimits = DEFAULT_LIMITS,
) -> BplcRun:
    """Run ``bplc <subcommand> <source> <args> --json-errors`` in a scratch directory.

    ``outputs`` are file names (relative to the scratch directory) read back after
    the run, e.g. the ``--trace`` file of ``simulate``.
    """
    if subcommand not in ALLOWED:
        raise ValueError(f"bplc {subcommand!r} is not an allowed subcommand")
    filename = source_filename(source_name)
    ran = tools.run(
        SPEC,
        [subcommand, filename, *args, "--json-errors"],
        inputs={filename: source},
        outputs=outputs,
        limits=limits,
        location=bplc,
    )
    if ran.lease is None:  # pragma: no cover - a located tool always runs
        raise RuntimeError(ran.problem() or "bplc did not run")
    run = BplcRun(subcommand, ran.lease, files=ran.files)
    _parse_streams(run)
    return run
