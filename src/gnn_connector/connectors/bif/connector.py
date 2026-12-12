"""``bif.bayesnet``: discrete Bayesian networks in BIF and XMLBIF 0.3, import and export.

Parsing and writing are pure Python here (:mod:`.network`; XML through
defusedxml); :mod:`.mapping` maps networks to GNN-CIR and back. pgmpy, the
reference reader, runs only in the pinned ``pgmpy`` tool environment, in a
lease, for :meth:`validate_target`: it must read the exported file to the
same variables, parent orders and CPTs. Import and export need no tool.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import toolscript
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.bif import mapping
from gnn_connector.connectors.bif.network import (
    Network,
    NetworkError,
    parse_bif,
    parse_xmlbif,
    write_bif,
    write_xmlbif,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error, info
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "pgmpy"
SCRIPT = "pgmpy_check.py"
FORMATS = {"bif": ("model.bif", "text/x-bif"), "xmlbif": ("model.xmlbif", "application/xml")}
DEFAULT_MAX_BYTES = 8 * 1024 * 1024


def _params(opts: Options | None) -> dict[str, Any]:
    return dict(opts.params) if opts else {}


def detect(name: str, data: bytes) -> str:
    """``xmlbif`` for XML (by extension or a leading ``<``), else ``bif``."""
    if Path(name).suffix.lower() in (".xml", ".xmlbif") or data.lstrip()[:1] == b"<":
        return "xmlbif"
    return "bif"


def parse(fmt: str, data: bytes) -> Network:
    if fmt == "xmlbif":
        return parse_xmlbif(data)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NetworkError(f"BIF text is not UTF-8: {exc}") from None
    return parse_bif(text)


def compare_networks(ours: Network, theirs: dict[str, Any]) -> list[str]:
    """Differences between our reading and pgmpy's (variables, states, parents, CPTs)."""
    problems = []
    names = sorted(v.name for v in ours.variables)
    if names != theirs.get("variables"):
        problems.append(f"variables: ours {names}, pgmpy {theirs.get('variables')}")
    for child, cpt in ours.cpts.items():
        other = (theirs.get("cpds") or {}).get(child)
        if other is None:
            problems.append(f"{child}: pgmpy has no CPD")
            continue
        if other["parents"] != cpt.parents:
            problems.append(f"{child}: parents {cpt.parents} vs pgmpy {other['parents']}")
        if other["states"] != ours.variable(child).states:
            problems.append(f"{child}: states differ from pgmpy's {other['states']}")
        table = other["table"]
        if len(table) != len(cpt.table) or not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
            for a, b in zip(cpt.table, table, strict=True)
        ):
            problems.append(f"{child}: CPT values differ from pgmpy's")
    if theirs.get("check_model") is not True:
        problems.append(f"pgmpy's check_model failed: {theirs.get('problem')}")
    return problems


class BifBayesnetConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Reading and writing BIF is pure text; only validation runs pgmpy.
        return evaluate(self.manifest, request, missing_tools=[])

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = _params(opts)
        limit = int(params.get("max_bytes") or DEFAULT_MAX_BYTES)
        if len(src.data) > limit:
            return OperationResult.refused(
                "import", self.id, [f"{src.name} is {len(src.data)} bytes; the cap is {limit}"]
            )
        fmt = str(params.get("format") or detect(src.name, src.data))
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        try:
            network = parse(fmt, src.data)
        except NetworkError as exc:
            result.outcome = Outcome.FAILED
            result.reasons.append(f"{src.name}: {exc}")
            result.diagnostics.append(error("GC-BIF-001", str(exc)))
            return result
        observations = params.get("observations")
        slices = params.get("slices") or list(mapping.SLICES)
        try:
            graph, loss_items = mapping.to_cir(
                network,
                Origin(self.id, src.hash),
                observations=list(observations) if observations is not None else None,
                slices=(str(slices[0]), str(slices[1])),
                model_name=params.get("model_name")
                or (None if network.name not in ("unknown", "UNTITLED") else Path(src.name).stem),
            )
        except mapping.MappingError as exc:
            return OperationResult.unsupported("import", self.id, str(exc))
        loss = LossReport(self.id, "import", self.claimed_level("import"), loss_items)
        for note in network.notes:
            result.diagnostics.append(info("GC-BIF-010", note))
        result.cir = graph
        result.loss = loss
        result.diagnostics.extend(validate(graph))
        result.data = {
            "format": fmt,
            "network": network.name,
            "variables": len(network.variables),
            "two_slice": "bif_slices" in graph.metadata,
        }
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = _params(opts)
        fmt = str(params.get("format") or "bif")
        if fmt not in FORMATS:
            return OperationResult.failed("export", self.id, f"unknown format {fmt!r}")
        try:
            written = mapping.network_of(cir)
        except mapping.MappingError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        name, media_type = FORMATS[fmt]
        text = write_bif(written.network) if fmt == "bif" else write_xmlbif(written.network)
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[Artifact(str(params.get("name") or name), media_type, text)],
            loss=LossReport(self.id, "export", self.claimed_level("export"), written.loss),
            data={
                "format": fmt,
                "variables": len(written.network.variables),
                "two_slice": any(
                    v.name.endswith(mapping.SLICES[1]) for v in written.network.variables
                ),
            },
        )
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """pgmpy (pinned, leased) reads ``artifact`` to the same network we read."""
        fmt = detect(artifact.name, artifact.data)
        try:
            ours = parse(fmt, artifact.data)
        except NetworkError as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        name = "model.xmlbif" if fmt == "xmlbif" else "model.bif"
        run = toolscript.run_script(TOOL, SCRIPT, [fmt, name], {name: artifact.data})
        result = OperationResult("validate_target", self.id, run.outcome)
        result.tools = run.tool
        if not run.ok or run.payload is None:
            result.reasons.append(run.reason or "pgmpy produced nothing")
            return result
        problems = compare_networks(ours, run.payload)
        result.data = {"reader": run.payload.get("reader"), "differences": problems}
        if problems:
            result.outcome = Outcome.FAILED
            result.reasons.extend(problems)
        return result

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            view = mapping.network_of(graph).network.comparable()
        except (mapping.MappingError, NetworkError) as exc:
            return {"error": str(exc)}
        if level < Level.L2:
            view.pop("distributions")
        return view
