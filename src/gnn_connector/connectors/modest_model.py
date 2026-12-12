"""``modest.model``: Modest process-algebraic probabilistic timed models (#116).

Audited against the Modest language specification (``docs/audits/modest.model.md``).
Uses :mod:`gnn_connector.connectors.formal.common` for exact rational tensors
(L2 fidelity on discrete ``B`` and ``D``), optional ``clock`` duration guards,
and ``Pmax``/``Pmin`` properties. Optionally attaches a companion ``model.jani``
artifact produced by ``jani.model`` when ``emit_jani=true``.

``validate_target`` checks Modest syntax (header, balanced braces, declared
actions and processes, exact rational ``palt`` branch sums == 1) and reports the
unpinned Modest Toolset (``mcsta``/``modes``) as ``unavailable``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import (
    Mangler,
    artifact_problem,
    comment_safe,
    header_line,
    read_header,
)
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.exact import ExactModel
from gnn_connector.core.diagnostics import Diagnostic, error, info
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.registry.loader import load_registry

MEDIA_TYPE = "text/x-modest"
RESERVED = frozenset(
    {
        "action", "alt", "bool", "break", "clock", "const", "do", "else", "exception",
        "false", "float", "if", "int", "invariant", "par", "palt", "patient", "process",
        "property", "real", "relabel", "restrict", "return", "stop", "tau", "throw",
        "true", "try", "urgent", "when", "with", "Pmax", "Pmin", "Emax", "Emin", "c",
    }
)  # fmt: skip

_PALT_START = re.compile(r"\bpalt\s*\{")
_PALT_WEIGHT = re.compile(r":\s*(\d+(?:/\d+)?)\s*:")
_PROC_DECL = re.compile(r"^\s*process\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_PROP_DECL = re.compile(r"^\s*property\s+([A-Za-z_][A-Za-z0-9_]*)\s*=")


def _fmt_frac(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _parse_predicates(
    raw_list: Any,
    model: ExactModel,
    fids: Sequence[str],
    *,
    kind: str,
) -> tuple[list[tuple[str, str]], list[Diagnostic]]:
    """Parse ``goal`` or ``forbid`` dicts into ``[(prop_id, modest_expr)]``."""
    if raw_list is None:
        return [], []
    items = list(raw_list) if isinstance(raw_list, list) else [raw_list]
    by_name = {f.name: i for i, f in enumerate(model.factors)}
    out: list[tuple[str, str]] = []
    for idx, raw in enumerate(items, start=1):
        if not isinstance(raw, Mapping) or not raw:
            return [], [error("GC-MODEST-001", f"{kind} {idx}: expected non-empty object")]
        clauses: list[str] = []
        for k, v in sorted(raw.items()):
            if k not in by_name:
                return [], [error("GC-MODEST-001", f"{kind} {idx}: unknown factor {k!r}")]
            pos = by_name[k]
            factor = model.factors[pos]
            if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < factor.size:
                val_idx = v
            elif isinstance(v, str) and factor.labels and v in factor.labels:
                val_idx = list(factor.labels).index(v)
            else:
                return [], [error("GC-MODEST-001", f"{kind} {idx}: {k} has no value {v!r}")]
            clauses.append(f"({fids[pos]} == {val_idx})")
        prefix = "Goal" if kind == "goal" else "Safe"
        out.append((f"{prefix}_{idx}", " && ".join(clauses)))
    return out, []


def _parse_durations(
    raw_list: Any, model: ExactModel
) -> tuple[dict[tuple[int, int], tuple[int, int | None]], list[Diagnostic]]:
    """Parse ``durations`` into ``{(control_group_idx, action_val): (min_t, max_t)}``."""
    if not raw_list:
        return {}, []
    out: dict[tuple[int, int], tuple[int, int | None]] = {}
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping) or "action" not in item:
            return {}, [error("GC-MODEST-001", f"duration[{idx}]: missing action")]
        act = item["action"]
        lo = int(item.get("min", 0))
        hi = int(item["max"]) if item.get("max") is not None else None
        if hi is not None and hi < lo:
            return {}, [error("GC-MODEST-001", f"duration[{idx}]: max {hi} < min {lo}")]
        matched = False
        for g_idx, grp in enumerate(model.controls):
            if isinstance(act, int) and not isinstance(act, bool) and 0 <= act < grp.size:
                out[(g_idx, act)] = (lo, hi)
                matched = True
                break
            if isinstance(act, str) and grp.labels and act in grp.labels:
                out[(g_idx, list(grp.labels).index(act))] = (lo, hi)
                matched = True
                break
        if not matched:
            return {}, [error("GC-MODEST-001", f"duration[{idx}]: unknown action {act!r}")]
    return out, []


def render_modest(
    cir: CIRGraph,
    model: ExactModel,
    *,
    connector: str,
    version: str,
    goals: Sequence[tuple[str, str]],
    forbids: Sequence[tuple[str, str]],
    durations: Mapping[tuple[int, int], tuple[int, int | None]],
) -> tuple[str, dict[str, Any]]:
    """Render ``ExactModel`` to Modest language text and embedded header."""
    names = Mangler(RESERVED)
    fids = [names.name("factor", f.name, size=f.size) for f in model.factors]
    ctrl_names = [g.name for g in model.controls]
    act_ids: dict[tuple[int, int], str] = {}
    for g_idx, grp in enumerate(model.controls):
        for a_val in range(grp.size):
            lbl = (
                grp.labels[a_val]
                if grp.labels and a_val < len(grp.labels)
                else f"{grp.name}_{a_val}"
            )
            act_ids[(g_idx, a_val)] = names.name(
                "action", f"{grp.name}_{a_val}", prefix="act_", label=lbl
            )
    proc_ids = [names.name("process", f.name, prefix="Proc_") for f in model.factors]

    header = {
        "header": "1",
        "connector": connector,
        "cir": cir.graph_id,
        "factors": [
            {"id": fid, "name": f.name, "size": f.size}
            for fid, f in zip(fids, model.factors, strict=True)
        ],
        "processes": proc_ids,
        "properties": [pid for pid, _ in [*goals, *forbids]],
        "has_clock": bool(durations),
    }

    lines: list[str] = [
        f"// {header_line(header)}",
        f"// Generated by GNN-Connector {connector} {version} from "
        f"{comment_safe(str(cir.metadata.get('model_name') or 'GNN model'))!r}",
        f"// ({cir.graph_id}); exact rational transition probabilities from B and D.",
        "",
    ]

    if act_ids:
        lines.append("action " + ", ".join(act_ids[k] for k in sorted(act_ids)) + ";")
    if durations:
        lines.append("clock c;")

    # State variables (initial deterministic value, or 0 before Init palt)
    need_init_palt: list[tuple[int, list[tuple[int, Fraction]]]] = []
    for pos, (fid, factor) in enumerate(zip(fids, model.factors, strict=True)):
        d_entries = (
            [(i, factor.d[i]) for i in range(factor.size) if factor.d[i] > 0]
            if factor.d is not None
            else [(i, Fraction(1, factor.size)) for i in range(factor.size)]
        )
        init_val = d_entries[0][0] if len(d_entries) == 1 else 0
        lines.append(f"int(0..{factor.size - 1}) {fid} = {init_val};")
        if len(d_entries) > 1:
            need_init_palt.append((pos, d_entries))
    lines.append("")

    # Properties
    for pid, expr in goals:
        lines.append(f"property {pid} = Pmax(<> ({expr}));")
    for pid, expr in forbids:
        lines.append(f"property {pid} = Pmin([] (!({expr})));")
    if goals or forbids:
        lines.append("")

    # Per-factor processes
    for fid, pid, factor in zip(fids, proc_ids, model.factors, strict=True):
        ctrl_idx: int | None = (
            ctrl_names.index(factor.control) if factor.control in ctrl_names else None
        )
        lines.append(f"process {pid}()")
        lines.append("{")
        lines.append("  alt {")
        for prev in range(factor.size):
            for a_val in range(factor.n_actions):
                branches = [
                    (nxt, factor.b[nxt][prev][a_val])
                    for nxt in range(factor.size)
                    if factor.b[nxt][prev][a_val] > 0
                ]
                if not branches:
                    continue
                act_tok = act_ids[(ctrl_idx, a_val)] if ctrl_idx is not None else "tau"
                timing_guard = ""
                clock_reset = ""
                if ctrl_idx is not None and (ctrl_idx, a_val) in durations:
                    lo, hi = durations[(ctrl_idx, a_val)]
                    timing_guard = f" && c >= {lo}" + (f" && c <= {hi}" if hi is not None else "")
                    clock_reset = "; c = 0"
                palt_arms = " ".join(
                    f":{_fmt_frac(prob)}: {{= {fid} = {nxt}{clock_reset} =}}"
                    for nxt, prob in branches
                )
                lines.append(
                    f"  :: when({fid} == {prev}{timing_guard}) {act_tok} "
                    f"palt {{ {palt_arms} }}; {pid}()"
                )
        lines.append("  }")
        lines.append("}")
        lines.append("")

    # Entry composition
    if need_init_palt:
        lines.append("process Init()")
        lines.append("{")
        for pos, entries in need_init_palt:
            fid = fids[pos]
            arms = " ".join(f":{_fmt_frac(prob)}: {{= {fid} = {val} =}}" for val, prob in entries)
            lines.append(f"  palt {{ {arms} }};")
        lines.append("  par {")
        for pid in proc_ids:
            lines.append(f"  :: {pid}()")
        lines.append("  }")
        lines.append("}")
        lines.append("")
        lines.append("Init()")
    elif len(proc_ids) == 1:
        lines.append(f"{proc_ids[0]}()")
    else:
        lines.append("par {")
        for pid in proc_ids:
            lines.append(f":: {pid}()")
        lines.append("}")

    return "\n".join(lines) + "\n", header


def _check_modest_syntax(text: str, header: Mapping[str, Any]) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    if text.count("{") != text.count("}"):
        diags.append(error("GC-MODEST-002", "unbalanced '{' and '}' braces"))
    declared_procs = {m.group(1) for ln in text.splitlines() if (m := _PROC_DECL.match(ln))}
    expected_procs = set(header.get("processes") or [])
    missing_procs = sorted(expected_procs - declared_procs)
    if missing_procs:
        diags.append(
            error("GC-MODEST-002", f"missing declared process(es): {', '.join(missing_procs)}")
        )
    declared_props = {m.group(1) for ln in text.splitlines() if (m := _PROP_DECL.match(ln))}
    expected_props = set(header.get("properties") or [])
    missing_props = sorted(expected_props - declared_props)
    if missing_props:
        diags.append(
            error("GC-MODEST-002", f"missing declared property(ies): {', '.join(missing_props)}")
        )
    palt_bodies: list[str] = []
    for match in _PALT_START.finditer(text):
        pos = match.end()
        depth = 1
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        palt_bodies.append(text[match.end() : pos - 1])
    for idx, body in enumerate(palt_bodies, start=1):
        weights = [Fraction(w) for w in _PALT_WEIGHT.findall(body)]
        if not weights:
            diags.append(error("GC-MODEST-002", f"palt block {idx} has no rational weights"))
        elif sum(weights, Fraction(0)) != Fraction(1):
            diags.append(
                error(
                    "GC-MODEST-002",
                    f"palt block {idx} weights sum to {sum(weights, Fraction(0))}, not 1",
                )
            )
    return diags


class ModestModelConnector(Connector):
    """Export discrete GNN-CIR models to Modest (.modest) and optional JANI."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        p = common.params(opts)
        level = self.claimed_level("export")
        model = common.model_for(self.id, "export", cir, p, level)
        if isinstance(model, OperationResult):
            return model

        names = Mangler(RESERVED)
        fids = [names.name("factor", f.name, size=f.size) for f in model.factors]
        goals, gdiags = _parse_predicates(p.get("goal"), model, fids, kind="goal")
        if gdiags:
            return OperationResult.failed("export", self.id, gdiags[0].message, gdiags)
        forbids, fdiags = _parse_predicates(p.get("forbid"), model, fids, kind="forbid")
        if fdiags:
            return OperationResult.failed("export", self.id, fdiags[0].message, fdiags)
        durations, ddiags = _parse_durations(p.get("durations"), model)
        if ddiags:
            return OperationResult.failed("export", self.id, ddiags[0].message, ddiags)

        text, header = render_modest(
            cir,
            model,
            connector=self.id,
            version=self.manifest.version,
            goals=goals,
            forbids=forbids,
            durations=durations,
        )
        loss = LossReport(self.id, "export", level, list(model.loss))
        if model.modalities:
            loss.add(
                LossItem(
                    "LOSS-MODEST-OBSERVATIONS",
                    LossSeverity.WARN,
                    f"{len(model.modalities)} observation modality(ies) A omitted from Modest "
                    "MDP/PTA processes",
                )
            )
            if any(m.c is not None for m in model.modalities):
                loss.add(
                    LossItem(
                        "LOSS-MODEST-PREFERENCES",
                        LossSeverity.INFO,
                        "C preference vectors omitted from Modest processes",
                    )
                )
        dropped = common.not_in_view(cir, common.model_nodes(model))
        if dropped is not None:
            loss.add(dropped)

        artifacts = [Artifact("model.modest", MEDIA_TYPE, text)]
        if p.get("emit_jani"):
            jani_res = (
                load_registry(include_entry_points=False)
                .get("jani.model")
                .export(
                    cir,
                    Options(
                        params={
                            k: p[k]
                            for k in ("renormalize", "max_denominator", "max_states")
                            if k in p
                        }
                    ),
                )
            )
            if jani_res.outcome.succeeded and jani_res.artifacts:
                artifacts.append(jani_res.artifacts[0])

        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=artifacts,
            data={
                "processes": header["processes"],
                "properties": header["properties"],
                "has_clock": header["has_clock"],
                "emitted_jani": any(a.name.endswith(".jani") for a in artifacts),
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        diags = _check_modest_syntax(text, header)
        if diags:
            return OperationResult.failed("validate_target", self.id, diags[0].message, diags)
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            diagnostics=[
                info(
                    "GC-MODEST-010",
                    "Modest Toolset (mcsta/modes) is unavailable: proprietary toolset not pinned",
                )
            ],
            data={
                "structure": "ok",
                "processes": header.get("processes") or [],
                "properties": header.get("properties") or [],
                "modest_toolset": {
                    "outcome": "unavailable",
                    "reason": "no pinned modest toolset binary (mcsta/modes)",
                },
            },
        ).settle()
