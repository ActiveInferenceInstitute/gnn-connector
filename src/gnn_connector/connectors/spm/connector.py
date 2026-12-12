"""``spm.mdp``: SPM's discrete active-inference ``MDP`` structure in MATLAB .mat files.

SPM's ``spm_MDP_VB_X`` (and ``spm_MDP_check``, ``spm_MDP_VB_XXX``) take an
``MDP`` struct with cell arrays ``A{g}``, ``B{f}``, ``C{g}``, ``D{f}``, an
optional ``E``, Dirichlet counts ``a b c d e`` and settings such as ``T``.
The MAT file is read and written only in the pinned ``spm`` tool environment
(scipy.io for MAT v5, h5py for MAT v7.3), in a lease; no MATLAB and no SPM code
runs, and no function handle is ever evaluated. :mod:`.mdp` maps the decoded
value tree to GNN-CIR and back; :func:`.mdp.projection` is what the claimed L2
preserves.
"""

from __future__ import annotations

import base64
import binascii
import json
import time
from pathlib import Path
from typing import Any

from gnn_connector.cir.factor import FactorError
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import toolscript
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.spm import mdp
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "spm"
SCRIPT = "spm_mat.py"
MEDIA_TYPE = "application/x-matlab-data"
DEFAULT_MAX_BYTES = 16 * 1024 * 1024
LAYOUTS = ("full", "domain")


def _params(opts: Options | None) -> dict[str, Any]:
    return dict(opts.params) if opts else {}


def sniff(data: bytes) -> str | None:
    """Why ``data`` is not a MAT v5 or v7.3 file (None when its header says it is)."""
    if len(data) < 128:
        return "not a MAT file: shorter than the 128-byte header"
    if data[:4] == b"\x00\x00\x00\x00":
        return "MAT v4 files are not supported"
    if data[126:128] not in (b"IM", b"MI"):
        return "not a MAT v5 or v7.3 file: no endian indicator at byte 126"
    return None


class SpmMdpConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = _params(opts)
        limit = int(params.get("max_bytes") or DEFAULT_MAX_BYTES)
        if len(src.data) > limit:
            return OperationResult.refused(
                "import", self.id, [f"{src.name} is {len(src.data)} bytes; the cap is {limit}"]
            )
        problem = sniff(src.data)
        if problem:
            return OperationResult.failed("import", self.id, f"{src.name}: {problem}")
        run = toolscript.run_script(TOOL, SCRIPT, ["read", "model.mat"], {"model.mat": src.data})
        result = OperationResult("import", self.id, run.outcome, inputs=[src.ref()])
        result.tools = run.tool
        if not run.ok or run.payload is None:
            result.reasons.append(run.reason or "the MAT reader produced nothing")
            return result
        payload = run.payload
        variables = payload.get("variables") or {}
        try:
            struct = mdp.select_struct(variables, params.get("variable"), params.get("index"))
            model = mdp.read_mdp(
                struct,
                reduce=bool(params.get("reduce", True)),
            )
        except mdp.MdpError as exc:
            result.outcome = Outcome.FAILED
            result.reasons.append(str(exc))
            result.diagnostics.append(error("GC-SPM-001", str(exc)))
            return result
        stem = Path(src.name).name.rsplit(".", 1)[0] or "model"
        name = str(params.get("model_name") or f"{stem} (SPM MDP)")
        graph = mdp.to_cir(
            model,
            Origin(self.id, src.hash),
            model_name=name,
            annotation=f"Imported by gnn-connector spm.mdp from the MDP structure in {src.name} "
            f"(MAT {payload.get('format')}).",
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(graph.loss))
        result.outcome = Outcome.OK
        result.cir = graph
        result.loss = loss
        result.diagnostics.extend(validate(graph))
        result.data = {
            "format": payload.get("format"),
            "variable": params.get("variable") or "MDP",
            "factors": [f.name for f in model.factors],
            "modalities": [m.name for m in model.modalities],
            "control_groups": [[model.factors[f].name for f in g] for g in model.groups],
            "horizon": model.horizon,
            "model_kinds": graph.metadata.get("model_kinds"),
        }
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = _params(opts)
        layout = str(params.get("layout") or "full")
        if layout not in LAYOUTS:
            return OperationResult.failed("export", self.id, f"unknown layout {layout!r}")
        if not mdp.categorical_only(cir):
            return OperationResult.unsupported(
                "export",
                self.id,
                "SPM's MDP is discrete: the model has continuous variables or no categorical "
                "hidden-state factor",
            )
        horizon = params.get("horizon")
        try:
            exported = mdp.from_cir(
                cir, layout=layout, horizon=int(horizon) if horizon is not None else None
            )
        except FactorError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        variable = str(params.get("variable") or "MDP")
        spec = {"variables": {variable: exported.struct}}
        run = toolscript.run_script(
            TOOL,
            SCRIPT,
            ["write", "spec.json"],
            {"spec.json": json.dumps(spec, sort_keys=True).encode("utf-8")},
        )
        result = OperationResult("export", self.id, run.outcome)
        result.tools = run.tool
        if not run.ok or run.payload is None:
            result.reasons.append(run.reason or "the MAT writer produced nothing")
            return result
        try:
            data = base64.b64decode(run.payload["mat_base64"], validate=True)
        except (KeyError, binascii.Error) as exc:
            return OperationResult.failed("export", self.id, f"the MAT writer's output: {exc}")
        loss = LossReport(self.id, "export", self.claimed_level("export"), list(exported.loss))
        if run.payload.get("loads_back") is not True:
            result.outcome = Outcome.FAILED
            result.reasons.append(
                "the written file does not load back with the same arrays: "
                + json.dumps(run.payload.get("checked"))
            )
            return result
        name = str(params.get("name") or "model.mat")
        result.outcome = Outcome.OK
        result.artifacts = [Artifact(name, MEDIA_TYPE, data)]
        result.loss = loss
        result.data = {**exported.data, "variable": variable, "loads_back": True}
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return mdp.projection(graph, level.rank)
