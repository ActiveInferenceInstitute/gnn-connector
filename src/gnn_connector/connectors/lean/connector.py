"""``lean.certificate``: machine-checked well-formedness certificates in Lean 4 (W2, #46).

Export states a discrete model's normalized tensors as natural-number
numerators over a common denominator (:mod:`connectors.formal.certificate`)
and prints a Lean 4 module (:mod:`.certificate`) whose lemmas (one per column,
one per tensor, the dimensions, and a bundle named by the model hash) are
proved by ``decide +kernel`` in core Lean, without Mathlib.
``validate_target`` checks the module with the pinned Lean (``lean --json``)
in a lease; a lemma that does not hold is reported by name.
"""

from __future__ import annotations

import json

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.formal import common, prover
from gnn_connector.connectors.lean.certificate import module
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

FILE = "Certificate.lean"


def lean_messages(run: tools.ToolRun, file: str) -> list[prover.Message]:
    """``lean --json`` prints one JSON object per message (``severity``, ``pos``, ``data``)."""
    out = []
    for line in run.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        pos = item.get("pos") or {}
        out.append(
            prover.Message(
                int(pos.get("line") or 0),
                str(item.get("severity") or "error"),
                " ".join(str(item.get("data") or "").split()),
            )
        )
    if run.exit_code not in (0, None) and not out:
        text = " ".join((run.stderr or run.stdout).split())[:300]
        out.append(prover.Message(0, "error", text or f"lean exited {run.exit_code}"))
    return out


LEAN = prover.Prover(
    namespace="LEAN",
    tool="lean",
    file=FILE,
    media_type="text/x-lean4",
    render=lambda stated, per_column: module(stated, per_column=per_column),
    args=lambda file: ["-j1", "-s8192", "--json", file],
    messages=lean_messages,
)


class LeanCertificateConnector(common.ToolCheckedConnector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        return prover.export(self.id, LEAN, self.claimed_level("export"), cir, opts)

    def validate_target(self, artifact: Artifact) -> OperationResult:
        return prover.validate(self.id, LEAN, artifact)
