"""``gnn.render``: GNN's own renderers, driven in the leased GNN child.

GNN renders models to executable frameworks (PyMDP, RxInfer.jl,
ActiveInference.jl, JAX, DisCoPy, PyTorch, NumPyro, Stan, bnlearn, cpomdp,
THRML, ngc-learn). This connector does not re-implement any of them (ADR
0005): as ``gnn.format`` drives GNN's serializers, it emits the CIR as GNN
Markdown (``gnn_bridge.emit``) and asks the probe (``--render FRAMEWORK FILE``)
to run GNN's Step 11 entry point, ``gnn.render.process_render``, for exactly
the framework of the typed option ``framework``. What comes back is GNN's:

* ``status`` ``success``: the rendered files GNN's receipt lists, as
  artifacts, plus ``render_receipt.json`` (GNN's receipt with scratch paths as
  ``<input>``/``<output>`` and its timestamps and run id removed);
* ``status`` ``unsupported`` (GNN refused the model for that framework, for
  example ``unsupported-continuous-state``): ``unsupported`` with GNN's reason;
* ``status`` ``failed``: ``failed`` with GNN's message.

No claim goes beyond GNN's receipt: the artifact is GNN's, its fidelity is what
GNN states.

Admission (``api.admit``, pipeline C3) answers before rendering from GNN's
capability document: ``gnn capabilities --kinds`` (``gnn.capabilities``, GNN
6.0.0 onwards) says whether the requested framework admits the model's kind
set, with the reason under GNN's own refusal prefix when it does not. GNN
decides at the kind level, so an admitted model can still be refused by the
render itself (missing matrices, a planning horizon or an agent coupling the
renderer does not take). On a GNN build without a capability document the
render's own refusal remains the only answer.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.gnn_reader import GnnReaderConnector
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult
from gnn_connector.core.diagnostics import warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.emit import emit_gnn, representable
from gnn_connector.gnn_bridge.reader import (
    CAPABILITIES_SCHEMA,
    gnn_capabilities,
    locate_interpreter,
    run_render_probe,
)

DEFAULT_FRAMEWORK = "pymdp"
# The frameworks the manifest's ``framework`` option offers: GNN's render set
# (``framework_sets.render`` of its capability document), in its render order;
# ``tests/integration/test_gnn_render_gnn.py`` pins this tuple to the pinned GNN.
FRAMEWORKS = (
    "pymdp",
    "rxinfer",
    "activeinference_jl",
    "jax",
    "discopy",
    "pytorch",
    "numpyro",
    "stan",
    "bnlearn",
    "cpomdp",
    "thrml",
    "ngclearn",
)
MEDIA_TYPES = {
    ".py": "text/x-python",
    ".jl": "text/x-julia",
    ".stan": "text/x-stan",
    ".toml": "application/toml",
}


def _framework(opts: Options | None) -> str:
    return str((opts.params if opts else {}).get("framework") or DEFAULT_FRAMEWORK)


class GnnRenderConnector(GnnReaderConnector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        """The generic admission, then GNN's own kind-level answer for the framework.

        ``gnn capabilities --kinds`` runs in the leased GNN child; nothing renders.
        A model GNN refuses for the framework is ``unsupported`` with GNN's reason;
        without model kinds, or on a GNN build without a capability document, the
        check is recorded as not answered and the render decides."""
        result = super().admit(request)
        if result.outcome is not Outcome.OK:
            return result
        framework = str(request.params.get("framework") or DEFAULT_FRAMEWORK)

        def record(passed: bool, detail: str) -> None:
            result.checks.append({"check": "gnn_capabilities", "passed": passed, "detail": detail})

        if not request.model_kinds:
            record(True, f"{framework}: no model kinds to admit; the render decides")
            return result
        answer = gnn_capabilities(request.model_kinds)
        kinds = ",".join(sorted(request.model_kinds))
        if answer.outcome is Outcome.UNAVAILABLE and answer.interpreter is not None:
            record(True, f"{framework}: {'; '.join(answer.reasons)}; the render decides")
            return result
        if not answer.outcome.succeeded or answer.record is None:
            result.outcome = answer.outcome
            result.reasons.extend(answer.reasons)
            record(False, "; ".join(answer.reasons))
            return result
        admission = answer.record.get("admission") or {}
        refusal = (admission.get("refusals") or {}).get(framework)
        if framework in (admission.get("admissible") or []):
            record(True, f"{framework} admits {kinds} ({CAPABILITIES_SCHEMA})")
            return result
        result.outcome = Outcome.UNSUPPORTED
        reason = refusal or f"GNN's capability document does not admit {kinds} for {framework}"
        result.reasons.append(reason)
        record(False, reason)
        return result

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        framework = _framework(opts)
        if framework not in FRAMEWORKS:
            return OperationResult.failed("export", self.id, f"unknown framework {framework!r}")
        if locate_interpreter() is None:
            return OperationResult(
                "export",
                self.id,
                Outcome.UNAVAILABLE,
                reasons=["no GNN interpreter: GNN's renderers run only in the leased child"],
            )
        try:
            text = emit_gnn(cir)
        except ValueError as exc:
            return OperationResult.failed("export", self.id, f"cannot emit GNN: {exc}")
        stem = "model"
        with tempfile.TemporaryDirectory(prefix="gnn-connector-render-") as work:
            source = Path(work) / f"{stem}.gnn.md"
            source.write_text(text, encoding="utf-8")
            run = run_render_probe(framework, source)
        result = OperationResult("export", self.id, run.outcome, reasons=list(run.reasons))
        if run.lease is not None:
            result.data["leases"] = [run.lease.to_dict()]
        if run.interpreter is not None:
            result.tools = [run.tool]
        payload = run.record or {}
        if not run.outcome.succeeded:
            return result
        status = payload.get("status")
        message = str(payload.get("message") or "")
        receipt = payload.get("receipt") or {}
        result.data.update(
            {
                "framework": framework,
                "status": status,
                "message": message,
                "receipt": receipt,
            }
        )
        if status == "unsupported":
            result.outcome = Outcome.UNSUPPORTED
            result.reasons = [message or f"GNN refuses to render this model for {framework}"]
            return result
        if status != "success" or not payload.get("artifacts"):
            result.outcome = Outcome.FAILED
            result.reasons = [message or f"GNN's {framework} renderer produced nothing"]
            return result
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        dropped = sorted(set(cir.nodes) - representable(cir))
        if dropped:
            loss.add(
                LossItem(
                    "LOSS-GNN-NODES-NOT-REPRESENTED",
                    LossSeverity.INFO,
                    f"{len(dropped)} non-variable node(s) have no GNN section and are not rendered",
                    scope=",".join(dropped),
                )
            )
        for note in payload.get("warnings") or []:
            result.diagnostics.append(warning("GC-GNN-040", f"GNN {framework} renderer: {note}"))
        result.artifacts = [  # flat names: the receipt keeps GNN's output layout
            Artifact(
                Path(str(item["path"])).name,
                MEDIA_TYPES.get(Path(str(item["path"])).suffix, "text/plain"),
                str(item["text"]),
            )
            for item in payload["artifacts"]
        ]
        result.data["artifact_paths"] = [str(item["path"]) for item in payload["artifacts"]]
        result.artifacts.append(
            Artifact(
                "render_receipt.json",
                "application/json",
                json.dumps(receipt, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            )
        )
        # The probe reads one source and framework. A missing file can leave a
        # proper subset of the receipt's outputs, even if every basename matches.
        files = list((receipt.get("file_results") or {}).values())
        frameworks = (files[0].get("framework_results") or {}) if len(files) == 1 else {}
        verdict = frameworks.get(framework) or {}
        outputs = verdict.get("output_files") or []
        identities = verdict.get("artifact_identities") or []
        actual = {
            f"<output>/{path}": artifact.hash.removeprefix("sha256:")
            for path, artifact in zip(
                result.data["artifact_paths"], result.artifacts[:-1], strict=True
            )
        }
        result.data["receipt_matches_artifacts"] = (
            len(outputs) == len(identities) == len(actual) == len(payload["artifacts"])
            and set(outputs) == actual.keys()
            and {item.get("path"): item.get("sha256") for item in identities} == actual
        )
        result.loss = loss
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()
