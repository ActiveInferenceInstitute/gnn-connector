# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Run the continuous-time VerifyTAPN on an export's own net and text queries."""

from __future__ import annotations

import json
import os
import platform
import re
from pathlib import Path
from typing import Any

from gnn_connector.connectors.checkers import MAX_ARTIFACT_BYTES
from gnn_connector.core.diagnostics import error
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseLimits

PIN = json.loads((Path(__file__).parents[1] / "data/tools/tapaal-pin.json").read_text("utf-8"))
ENGINE = tools.ToolSpec(
    name="tapaal",
    kind=tools.EnvKind.NATIVE,
    executable="verifytapn64",
    env_var="GNN_CONNECTOR_TAPAAL",
    flags=("--version", "-k"),
    path_lookup=False,
    display=PIN["engine"],
    license=PIN["license"],
)
LIMITS = LeaseLimits(cpu_seconds=15, memory_mb=512, wall_seconds=30, output_bytes=1024 * 1024)
MISSING = f"{ENGINE.label} {PIN['version']} (set {ENGINE.env_var} to the pinned verifytapn64)"
DEFAULT_BOUND = 8


def locate() -> tuple[tools.Location, str] | None:
    """Only an explicit, executable, digest-matched file for this host. Never search PATH."""
    release = PIN["platforms"].get(f"{platform.system()}-{platform.machine()}")
    path = Path(os.environ.get(ENGINE.env_var, ""))
    if not release or not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        return None
    try:
        digest = file_hash(path)
    except OSError:
        return None
    if digest != "sha256:" + release["sha256"]:
        return None
    return tools.Location(str(path), "env"), digest


# Both answers exit zero. A search that discarded markings can also exit zero
# with a negative answer and a maximum of ">k". Accept one complete 1.3.3 report.
_REPORT = re.compile(
    r"Using Maximum Cover Search\nk-bound is: (?P<bound>[0-9]+)\n"
    r"Generating no trace\nSymmetry Reduction is ON\nUntimed place optimization is ON\n"
    r"Using local maximum constants for extrapolation\nUsing default marking factory\n"
    r"Model file is: model\.xml\nQuery file is: (?P<query>[a-z]+\.q)\n+"
    r"STATS\n  discovered markings:\s+[0-9]+\n  explored markings:\s+[0-9]+\n"
    r"  stored markings:\s+[0-9]+\n+TRANSITION STATISTICS\n"
    r"(?:<[a-zA-Z0-9_]+:[0-9]+>\s+)*"
    r"Query is (?P<negative>NOT )?satisfied\.\n"
    r"Max number of tokens found in any reachable marking: (?P<exceeded>>?)(?P<tokens>[0-9]+)\n"
)


def parse_report(stdout: str, query: str, bound: int) -> tuple[bool, int] | None:
    """Return satisfaction and peak tokens, or None for an incomplete bounded search."""
    match = _REPORT.fullmatch(stdout)
    if not match or match["query"] != query or match["bound"] != str(bound):
        raise ValueError("incomplete or unexpected VerifyTAPN report")
    tokens = int(match["tokens"])
    if match["exceeded"] or tokens > bound:
        return None
    return not match["negative"], tokens


def _run(
    result: OperationResult,
    location: tools.Location,
    key: str,
    args: list[str],
    inputs: dict[str, bytes] | None = None,
) -> str:
    run = tools.run(ENGINE, args, location=location, inputs=inputs, limits=LIMITS)
    if run.lease is not None:
        result.data.setdefault("leases", {})[key] = run.lease.to_dict()
    if problem := run.problem():
        raise ValueError(f"{key}: {problem}")
    if run.lease is None or not run.lease.ok or run.lease.truncated or run.stderr:
        raise ValueError(f"{key}: invalid VerifyTAPN run (exit {run.exit_code}, check lease)")
    return run.stdout


def evaluate_queries(
    result: OperationResult, model: Artifact, queries: list[Artifact], bound: int
) -> None:
    """Attach answers only after every generated query has a conclusive result."""
    if any(len(a.data) > MAX_ARTIFACT_BYTES for a in (model, *queries)):
        result.outcome = Outcome.REFUSED
        result.reasons.append(f"VerifyTAPN inputs must each fit in {MAX_ARTIFACT_BYTES} bytes")
        return
    engine = locate()
    if engine is None:
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append(MISSING)
        return
    location, digest = engine
    answers: dict[str, dict[str, Any]] = {}
    result.data["k_bound"] = bound
    try:
        banner = _run(result, location, "version", ["--version"])
        if banner.splitlines() != [f"{ENGINE.label} {PIN['version']}", "Licensed under GPLv2."]:
            result.outcome = Outcome.UNAVAILABLE
            result.reasons.append(f"unexpected engine identity, expected {MISSING}")
            return
        result.tools.append(
            {
                "name": ENGINE.label,
                "version": PIN["version"],
                "sha256": digest,
                "origin": location.origin,
                "matches_pin": True,
            }
        )
        for query in queries:
            if locate() != engine:
                result.outcome = Outcome.UNAVAILABLE
                result.reasons.append("VerifyTAPN changed after the version check")
                return
            name = query.name.removesuffix(".q")
            stdout = _run(
                result,
                location,
                name,
                ["-k", str(bound), model.name, query.name],
                {model.name: model.data, query.name: query.data},
            )
            answer = parse_report(stdout, query.name, bound)
            if answer is None:
                result.outcome = Outcome.REFUSED
                result.reasons.append(f"{query.name}: search exceeded k_bound={bound}")
                return
            satisfied, tokens = answer
            answers[name] = {
                "satisfied": satisfied,
                "max_tokens": tokens,
                "model_hash": model.hash,
                "query_hash": query.hash,
            }
    except (OSError, ValueError) as exc:
        result.outcome = Outcome.FAILED
        result.diagnostics.append(error("GC-TAPAAL-006", str(exc)))
        result.reasons.append(str(exc))
        return
    result.data["query_results"] = answers
