"""``coq.certificate``: the ``lean.certificate`` statement for Coq/Rocq users (W2, #121).

Export prints the well-formedness statement of :mod:`connectors.formal.certificate`
as a Coq file over the standard library (:mod:`.certificate`): tensors as
lists of ``Q``, lemmas per column and per tensor, non-negativity, leading
dimensions, and a bundle named by the model hash, all proved by
``vm_compute``. ``validate_target`` compiles it with ``coqc`` in a lease;
``coqc`` stops at the first lemma that does not hold and names it.
"""

from __future__ import annotations

import re

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.coq.certificate import vernacular
from gnn_connector.connectors.formal import common, prover
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

FILE = "Certificate.v"
_MESSAGE = re.compile(
    r'^File "[^"]*", line (?P<line>\d+), characters [^:]*:\n'
    r"(?P<kind>Error|Warning):\s*(?P<text>.*?)(?=\n\S|\Z)",
    re.MULTILINE | re.DOTALL,
)


def coq_messages(run: tools.ToolRun, file: str) -> list[prover.Message]:
    """``coqc`` reports ``File "...", line L, characters a-b:`` then ``Error: ...``."""
    text = (run.stderr + "\n" + run.stdout).strip()
    out = [
        prover.Message(
            int(found["line"]),
            "error" if found["kind"] == "Error" else "warning",
            " ".join(found["text"].split()),
        )
        for found in _MESSAGE.finditer(text)
    ]
    if run.exit_code not in (0, None) and not out:
        out.append(prover.Message(0, "error", " ".join(text.split())[:300] or "coqc failed"))
    return out


COQ = prover.Prover(
    namespace="COQ",
    tool="coq",
    file=FILE,
    media_type="text/x-coq",
    render=lambda stated, per_column: vernacular(stated, per_column=per_column),
    args=lambda file: ["-q", file],
    messages=coq_messages,
)


class CoqCertificateConnector(common.ToolCheckedConnector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        return prover.export(self.id, COQ, self.claimed_level("export"), cir, opts)

    def validate_target(self, artifact: Artifact) -> OperationResult:
        return prover.validate(self.id, COQ, artifact)
