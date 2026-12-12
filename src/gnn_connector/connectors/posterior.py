"""``arviz.posterior``: ingest ArviZ InferenceData (NetCDF) posteriors into a model.

The file is read only in the pinned ``arviz`` tool environment (netCDF4) by
``data/tools/arviz_read.py``, in a lease: groups, variables and attributes,
never pickled objects. The script summarizes every draw-bearing variable of
the groups asked for (mean, variance, sd, 5/50/95 % quantiles, split R-hat).

Here the posterior's variables are matched to the model's tensors and
variables by name: ``name_map`` first, then the names GNN's Stan renderer
writes (``A_est[s]`` is column ``s`` of ``A``, read transposed), then the same
name. A match needs the same element shape. For every match the ingest reports
a calibration summary (the declared values against the posterior: largest
absolute difference of the mean, share of declared entries inside the central
90 % interval, largest R-hat). Matched probability tensors (``A``, ``B``, ``D``,
``E``) give Dirichlet sufficient statistics: concentration parameters matched
to each column's posterior mean and variance (method of moments). With
``update`` (default true) they and the posterior mean go into a copy of the
model, which therefore has a new ``graph_id`` (SPEC 24.7); the model passed in
is never changed.
"""

from __future__ import annotations

import math
import time
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import toolscript
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import warning
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "arviz"
SCRIPT = "arviz_read.py"
SUMMARY_SCHEMA = "gnn-connector/posterior-summary/v1"
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_R_HAT = 1.01
# Parameters GNN's renderers write, by the tensor they estimate (verified in GNN 5.4.0's
# rendered Stan program: "array[S] simplex[O] A_est; // P(o | s) for each state s").
RENDERER_NAMES = {"A_est": ("A", "stan", True)}
PROBABILITY = {"A": "column", "B": "column", "D": "sum", "E": "sum"}


def _params(opts: Options | None) -> dict[str, Any]:
    return dict(opts.params) if opts else {}


def _nest(flat: list[Any], shape: list[int]) -> Any:
    if not shape:
        return flat[0]
    size = math.prod(shape[1:])
    return [_nest(flat[i * size : (i + 1) * size], shape[1:]) for i in range(shape[0])]


def _flatten(values: Any) -> list[Any]:
    if isinstance(values, list):
        return [x for v in values for x in _flatten(v)]
    return [values]


def _transpose(flat: list[Any], shape: list[int]) -> list[Any]:
    """Row-major ``flat`` of a 2-D ``shape`` -> row-major flat of its transpose."""
    rows, cols = shape
    return [flat[r * cols + c] for c in range(cols) for r in range(rows)]


def _shape(node: Node) -> list[int]:
    shape = node.get("shape")
    if isinstance(shape, list):
        return [int(s) for s in shape]
    dims = (node.get("domain") or {}).get("dim") or (node.get("domain") or {}).get("size")
    return [int(dims)] if isinstance(dims, int) and dims > 1 else []


def dirichlet_moments(
    mean: list[float], variance: list[float], shape: list[int], normalization: str
) -> tuple[list[float] | None, list[float]]:
    """Concentration parameters per column (axis 0 for ``column``, all for ``sum``).

    ``alpha0 + 1 = m (1 - m) / v`` averaged over the column's informative entries;
    ``alpha = m * alpha0``. Returns (flat alpha or None, the alpha0 of every column).
    """
    if normalization == "sum":
        columns = [list(range(len(mean)))]
    else:
        stride = math.prod(shape[1:]) if len(shape) > 1 else 1
        columns = [[c + i * stride for i in range(shape[0])] for c in range(stride)]
    alpha = [0.0] * len(mean)
    totals: list[float] = []
    for cells in columns:
        estimates = [
            mean[i] * (1 - mean[i]) / variance[i] - 1
            for i in cells
            if variance[i] is not None and variance[i] > 0 and 0 < mean[i] < 1
        ]
        if not estimates or sum(estimates) / len(estimates) <= 0:
            return None, totals
        alpha0 = sum(estimates) / len(estimates)
        totals.append(alpha0)
        total = sum(mean[i] for i in cells)
        for i in cells:
            alpha[i] = mean[i] / total * alpha0
    return alpha, totals


class ArvizPosteriorConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = _params(opts)
        limit = int(params.get("max_bytes") or DEFAULT_MAX_BYTES)
        if len(src.data) > limit:
            return OperationResult.refused(
                "ingest", self.id, [f"{src.name} is {len(src.data)} bytes; the cap is {limit}"]
            )
        if src.data[:4] != b"\x89HDF" and src.data[:3] != b"CDF":
            return OperationResult.failed(
                "ingest", self.id, f"{src.name} is not a NetCDF file (InferenceData is NetCDF)"
            )
        groups = [str(g) for g in (params.get("groups") or ["posterior"])]
        run = toolscript.run_script(
            TOOL, SCRIPT, ["posterior.nc", ",".join(groups)], {"posterior.nc": src.data}
        )
        result = OperationResult("ingest", self.id, run.outcome, inputs=[src.ref()])
        result.tools = run.tool
        if not run.ok or run.payload is None:
            result.reasons.append(run.reason or "the NetCDF reader produced nothing")
            return result
        payload = run.payload
        found = payload.get("groups") or {}
        if "posterior" not in found:
            return OperationResult.failed(
                "ingest", self.id, f"{src.name} has no posterior group (groups: {sorted(found)})"
            )
        model = params.get("model_cir")
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        threshold = float(params.get("r_hat_threshold") or DEFAULT_R_HAT)
        summaries: dict[str, Any] = {}
        for group in groups:
            for name, var in sorted(((found.get(group) or {}).get("variables") or {}).items()):
                summary = var.get("summary")
                if summary is None or "skipped" in summary:
                    if summary is not None:
                        loss.add(
                            LossItem(
                                "LOSS-ARVIZ-SKIPPED",
                                LossSeverity.WARN,
                                f"{group}/{name}: {summary['skipped']}",
                                f"{group}/{name}",
                            )
                        )
                    continue
                summaries[f"{group}/{name}"] = {"group": group, "name": name, **summary}
        missing = [g for g in groups if g not in found]
        if missing:
            loss.add(LossItem("LOSS-ARVIZ-GROUP", LossSeverity.INFO, f"absent groups: {missing}"))
        unread = sorted(set(found) - set(groups))
        if unread:
            loss.add(
                LossItem(
                    "LOSS-ARVIZ-GROUP",
                    LossSeverity.INFO,
                    "groups listed, not summarized: " + ", ".join(unread),
                    ",".join(unread),
                )
            )
        loss.add(
            LossItem(
                "LOSS-ARVIZ-DRAWS",
                LossSeverity.INFO,
                "draws are kept as summaries (moments, quantiles, R-hat), not one by one",
            )
        )
        for key, summary in sorted(summaries.items()):
            worst = max((r for r in summary["r_hat"] if r is not None), default=None)
            if worst is not None and worst > threshold:
                result.diagnostics.append(
                    warning(
                        "GC-ARVIZ-010",
                        f"{key}: split R-hat {worst:.3f} above {threshold}: the chains disagree",
                    )
                )
        matches = self._match(model, summaries, params.get("name_map") or {}, loss)
        record = {
            "schema": SUMMARY_SCHEMA,
            "graph_id": model.graph_id if isinstance(model, CIRGraph) else None,
            "source": src.ref(),
            "file_attrs": payload.get("attrs"),
            "group_attrs": {g: (found.get(g) or {}).get("attrs") for g in groups if g in found},
            "variables": {key: _readable(summary) for key, summary in sorted(summaries.items())},
            "matches": [m["record"] for m in matches],
        }
        result.artifacts = [
            Artifact("posterior_summary.json", "application/json", pretty_json(record))
        ]
        result.outcome = Outcome.OK
        result.loss = loss
        result.data = {
            "groups": sorted(found),
            "variables": sorted(summaries),
            "matched": {m["record"]["variable"]: m["record"]["node"] for m in matches},
            "calibration": {m["record"]["node"]: m["record"]["calibration"] for m in matches},
        }
        if isinstance(model, CIRGraph) and params.get("update", True):
            updated = self._update(model, matches, src, loss)
            if updated is not None:
                result.cir = updated
                result.diagnostics.extend(validate(updated))
                result.data["model_hash_before"] = model.graph_id
                result.data["model_hash_after"] = updated.graph_id
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def _match(
        self,
        model: Any,
        summaries: dict[str, Any],
        name_map: dict[str, str],
        loss: LossReport,
    ) -> list[dict[str, Any]]:
        if not isinstance(model, CIRGraph):
            names = sorted(s["name"] for s in summaries.values() if s["group"] == "posterior")
            if names:
                loss.add(
                    LossItem(
                        "LOSS-ARVIZ-UNMATCHED",
                        LossSeverity.INFO,
                        "no model_cir: nothing to match " + ", ".join(names),
                    )
                )
            return []
        nodes = {
            str(n.get("name")): n
            for n in model.nodes.values()
            if n.kind in (NodeKind.DISTRIBUTION, NodeKind.VARIABLE)
        }
        matches = []
        for key, summary in sorted(summaries.items()):
            if summary["group"] != "posterior":
                continue
            name = summary["name"]
            via, transpose = "name", False
            if name in name_map:
                target, via = str(name_map[name]), "name_map"
            elif name in RENDERER_NAMES and RENDERER_NAMES[name][0] in nodes:
                target, renderer, transpose = RENDERER_NAMES[name]
                via = f"gnn.render {renderer}"
            else:
                target = name
            node = nodes.get(target)
            if node is None:
                loss.add(
                    LossItem(
                        "LOSS-ARVIZ-UNMATCHED",
                        LossSeverity.INFO,
                        f"{key} matches no model tensor or variable",
                        key,
                    )
                )
                continue
            element = list(summary["element_shape"])
            expected = _shape(node)
            if transpose and len(element) == 2:
                element = element[::-1]
            if element != expected:
                loss.add(
                    LossItem(
                        "LOSS-ARVIZ-SHAPE",
                        LossSeverity.WARN,
                        f"{key} has element shape {summary['element_shape']}; "
                        f"{target} is {expected}",
                        key,
                    )
                )
                continue
            stats = {
                field: (
                    _transpose(summary[field], summary["element_shape"])
                    if transpose
                    else list(summary[field])
                )
                for field in ("mean", "variance", "q05", "q50", "q95", "r_hat")
            }
            matches.append(
                {
                    "node": node,
                    "stats": stats,
                    "shape": expected,
                    "record": {
                        "variable": key,
                        "node": node.id,
                        "via": via,
                        "transposed": transpose,
                        "calibration": _calibration(node, stats),
                    },
                }
            )
        return matches

    def _update(
        self, model: CIRGraph, matches: list[dict[str, Any]], src: Source, loss: LossReport
    ) -> CIRGraph | None:
        updates = []
        graph = model.copy()
        for match in matches:
            node = match["node"]
            family = node.get("family")
            if node.kind is not NodeKind.DISTRIBUTION or family not in PROBABILITY:
                continue
            stats, shape = match["stats"], match["shape"]
            norm = PROBABILITY[str(family)]
            if any(x is None for x in stats["mean"]) or any(x is None for x in stats["variance"]):
                continue
            alpha, totals = dirichlet_moments(stats["mean"], stats["variance"], shape, norm)
            if alpha is None:
                loss.add(
                    LossItem(
                        "LOSS-ARVIZ-DIRICHLET",
                        LossSeverity.WARN,
                        f"{node.get('name')}: a column has no informative variance; "
                        "no concentration parameters",
                        str(node.get("name")),
                    )
                )
                continue
            mean = _normalized(stats["mean"], shape, norm)
            graph.nodes[node.id].attrs["values"] = _nest(mean, shape)
            name = f"dirichlet_{node.get('name')}"
            attrs = {
                "name": name,
                "family": "other",
                "normalization": "none",
                "dtype": "float",
                "dimensions": shape,
                "shape": shape,
                "values": _nest([round(a, 12) for a in alpha], shape),
                "description": f"Dirichlet concentration of {node.get('name')} matched to the "
                "posterior's moments (arviz.posterior)",
            }
            if f"d:{name}" in graph.nodes:
                graph.nodes[f"d:{name}"].attrs.update(attrs)
            else:
                graph.add_node(
                    Node(f"d:{name}", NodeKind.DISTRIBUTION, Origin(self.id, src.hash), attrs)
                )
            updates.append(
                {
                    "tensor": str(node.get("name")),
                    "concentration": name,
                    "alpha0": [round(t, 6) for t in totals],
                }
            )
        if not updates:
            return None
        graph.metadata["learning_update"] = {
            "connector": self.id,
            "source": src.ref(),
            "from_graph_id": model.graph_id,
            "method": "posterior mean; Dirichlet concentration by the method of moments",
            "updates": updates,
        }
        kinds = list(graph.metadata.get("model_kinds") or [])
        if "learning" not in kinds:
            graph.metadata["model_kinds"] = [*kinds, "learning"]
        return graph


def _normalized(mean: list[float], shape: list[int], norm: str) -> list[float]:
    if norm == "sum":
        total = sum(mean)
        return [m / total for m in mean]
    stride = math.prod(shape[1:]) if len(shape) > 1 else 1
    out = list(mean)
    for c in range(stride):
        cells = [c + i * stride for i in range(shape[0])]
        total = sum(mean[i] for i in cells)
        for i in cells:
            out[i] = mean[i] / total
    return out


def _calibration(node: Node, stats: dict[str, list[Any]]) -> dict[str, Any]:
    declared = node.get("values")
    r_hats = [r for r in stats["r_hat"] if r is not None]
    out: dict[str, Any] = {"r_hat_max": max(r_hats) if r_hats else None}
    if not isinstance(declared, list):
        return out
    flat = [float(x) for x in _flatten(declared)]
    if len(flat) != len(stats["mean"]) or any(x is None for x in stats["mean"]):
        return out
    inside = sum(
        1
        for x, lo, hi in zip(flat, stats["q05"], stats["q95"], strict=True)
        if lo is not None and hi is not None and lo <= x <= hi
    )
    out["max_abs_mean_error"] = max(abs(m - x) for m, x in zip(stats["mean"], flat, strict=True))
    out["coverage_90"] = inside / len(flat)
    return out


def _readable(summary: dict[str, Any]) -> dict[str, Any]:
    shape = list(summary["element_shape"])
    out = {
        "group": summary["group"],
        "chains": summary["chains"],
        "draws": summary["draws"],
        "dims": summary["element_dims"],
        "shape": shape,
    }
    for field in ("mean", "sd", "q05", "q50", "q95", "r_hat"):
        out[field] = _nest(list(summary[field]), shape) if shape else summary[field][0]
    return out


__all__ = ["ArvizPosteriorConnector", "dirichlet_moments"]
