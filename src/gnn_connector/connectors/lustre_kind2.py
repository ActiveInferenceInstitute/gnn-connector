"""``lustre.kind2``: synchronous dataflow plant & finite-memory controllers for Kind 2 (#118).

Audited against Lustre v6 and Kind 2 2.x syntax (``docs/audits/lustre.kind2.md``).
Builds on the shared qualitative support service (:mod:`gnn_connector.connectors.checkers`)
and consumes finite-memory ``controller`` annotations (:mod:`gnn_connector.cir.annotations`, #145):

* ``node plant``: nondeterministic support abstraction of ``D``, ``B`` and ``A``
  using constrained oracle streams (``assert``);
* ``node controller``: finite-memory observation-history shift register
  (``-1 -> pre(...)``) of length ``window`` and deterministic ``if/then/else`` table;
* ``node main`` (``--%MAIN;``): closed-loop composition of plant and controller
  with boolean safety observers (``--%PROPERTY Safe_i;``) for every ``forbid``
  predicate and reachability observers for ``goal`` predicates.

``validate_target`` checks Lustre syntax/pragma structure and runs exact bounded
closed-loop BFS over ``(plant_state, obs_history)`` against the header's embedded
support model and controller table, returning counterexamples and witnesses as
validated CIR ``trace`` annotations. External ``kind2`` execution is reported as
``unavailable`` (no pinned Kind 2 binary in this environment).
"""

from __future__ import annotations

import itertools
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.annotations import (
    AnnotationSet,
    References,
    annotations_of,
    validate_annotations,
)
from gnn_connector.cir.factor import ravel, unravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import (
    Finding,
    Mangler,
    Predicate,
    Prepared,
    artifact_problem,
    attach_findings,
    comment_safe,
    header_line,
    prepare,
    read_header,
)
from gnn_connector.core.diagnostics import Diagnostic, error, info
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/x-lustre"
DEFAULT_MAX_STATES = 4096
DEFAULT_MAX_DEPTH = 64

# Lustre v6 / Kind 2 keywords
RESERVED = frozenset(
    {
        "and", "assert", "bool", "const", "contract", "current", "div", "else", "elsif",
        "enum", "false", "fby", "function", "if", "import", "imported", "int", "let",
        "merge", "mod", "mode", "node", "not", "or", "pre", "real", "returns", "struct",
        "tel", "then", "true", "type", "var", "when", "with", "xor", "plant", "controller",
        "main", "init_ok", "trans_ok", "obs_ok", "step_ok",
    }
)  # fmt: skip

_NODE_DECL = re.compile(r"^\s*node\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_PROP_PRAGMA = re.compile(r"^\s*--%PROPERTY\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")


@dataclass(frozen=True)
class _CompiledController:
    annotation_id: str
    window: int
    obs_indices: tuple[int, ...]  # indices into prepared.model.modalities
    ctrl_indices: tuple[int, ...]  # indices into prepared.model.controls
    default_action: tuple[int, ...]  # aligned with ctrl_indices
    entries: tuple[tuple[tuple[tuple[int, ...], ...], tuple[int, ...]], ...]  # (history, action)

    def to_header(self) -> dict[str, Any]:
        return {
            "id": self.annotation_id,
            "window": self.window,
            "obs_indices": list(self.obs_indices),
            "ctrl_indices": list(self.ctrl_indices),
            "default_action": list(self.default_action),
            "entries": [
                {"history": [list(step) for step in hist], "action": list(act)}
                for hist, act in self.entries
            ],
        }


def _select_controller(
    cir: CIRGraph, params: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, list[Diagnostic]]:
    """Locate and validate a ``controller`` annotation from params or ``cir.annotations``."""
    inline = params.get("controller_data")
    wanted_id = params.get("controller")
    chosen: dict[str, Any] | None = None
    if inline is not None:
        if not isinstance(inline, Mapping):
            return None, [error("GC-LUSTRE-001", "controller_data must be an object")]
        chosen = dict(inline)
    else:
        ann_set = annotations_of(cir)
        controllers = ann_set.of_kind("controller") if ann_set is not None else []
        if wanted_id is not None:
            chosen = next((c for c in controllers if c.get("id") == str(wanted_id)), None)
            if chosen is None:
                return None, [
                    error(
                        "GC-LUSTRE-001",
                        f"controller annotation {wanted_id!r} not found on CIR graph",
                    )
                ]
        elif controllers:
            chosen = controllers[0]
    if chosen is None:
        return None, []
    check_set = AnnotationSet.for_graph(cir)
    check_set.add(chosen)
    diags = validate_annotations(cir, check_set)
    if diags:
        return None, [
            error("GC-LUSTRE-001", f"invalid controller annotation: {d.message}") for d in diags
        ]
    return chosen, []


def _compile_controller(
    prepared: Prepared, raw: Mapping[str, Any]
) -> tuple[_CompiledController | None, list[Diagnostic]]:
    """Map CIR node refs in ``raw`` controller annotation onto model modality/control indices."""
    refs = References(prepared.graph)
    mod_by_node: dict[str, int] = {}
    for m_idx, mod in enumerate(prepared.model.modalities):
        nid = refs.node_id(mod.name)
        if nid is not None:
            mod_by_node[nid] = m_idx
    ctrl_by_node: dict[str, int] = {}
    for g_idx, grp in enumerate(prepared.model.controls):
        nid = refs.node_id(grp.name)
        if nid is not None:
            ctrl_by_node[nid] = g_idx

    obs_nodes = [str(r["node"]) for r in raw.get("observations") or []]
    act_nodes = [str(r["node"]) for r in raw.get("actions") or []]
    obs_indices: list[int] = []
    for nid in obs_nodes:
        if nid not in mod_by_node:
            return None, [
                error(
                    "GC-LUSTRE-001",
                    f"controller observation {nid!r} is not an observation modality of the model",
                )
            ]
        obs_indices.append(mod_by_node[nid])
    ctrl_indices: list[int] = []
    for nid in act_nodes:
        if nid not in ctrl_by_node:
            return None, [
                error(
                    "GC-LUSTRE-001",
                    f"controller action {nid!r} is not a control group of the model",
                )
            ]
        ctrl_indices.append(ctrl_by_node[nid])

    def parse_assign(
        items: Sequence[Mapping[str, Any]], expected_nodes: list[str]
    ) -> tuple[int, ...]:
        by_node = {str(r["node"]): int(r["value"]) for r in items}
        return tuple(by_node[nid] for nid in expected_nodes)

    try:
        default_act = parse_assign(raw["default"], act_nodes)
        entries: list[tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]] = []
        for entry in raw.get("entries") or []:
            hist = tuple(parse_assign(step, obs_nodes) for step in entry.get("history") or [])
            act = parse_assign(entry["action"], act_nodes)
            entries.append((hist, act))
    except KeyError as exc:
        return None, [error("GC-LUSTRE-001", f"controller entry missing required node {exc}")]

    return (
        _CompiledController(
            annotation_id=str(raw["id"]),
            window=int(raw["window"]),
            obs_indices=tuple(obs_indices),
            ctrl_indices=tuple(ctrl_indices),
            default_action=default_act,
            entries=tuple(entries),
        ),
        [],
    )


def _obs_support(prepared: Prepared) -> dict[int, list[tuple[int, ...]]]:
    """Map state index -> list of possible joint observations (support of A)."""
    model = prepared.model
    if not model.modalities:
        return {s: [()] for s in range(prepared.lts.n_states)}
    pos = {f.name: i for i, f in enumerate(model.factors)}
    out: dict[int, list[tuple[int, ...]]] = {}
    for s_idx, state in enumerate(prepared.lts.states):
        per_mod: list[list[int]] = []
        for mod in model.modalities:
            digits = [state[pos[name]] for name in mod.depends_on]
            vals: list[int] = []
            for k in range(mod.size):
                cell: Any = mod.a[k]
                for d in digits:
                    cell = cell[d]
                if float(cell) > 0.0:
                    vals.append(k)
            per_mod.append(vals or [0])
        out[s_idx] = list(itertools.product(*per_mod))
    return out


# --------------------------------------------------------------- rendering
def _disj(exprs: Sequence[str]) -> str:
    if not exprs:
        return "false"
    if len(exprs) == 1:
        return exprs[0]
    return "(" + " or ".join(exprs) + ")"


def _conj(exprs: Sequence[str]) -> str:
    if not exprs:
        return "true"
    if len(exprs) == 1:
        return exprs[0]
    return "(" + " and ".join(exprs) + ")"


def _state_pred_expr(prepared: Prepared, pred: Predicate) -> str:
    parts = [f"({prepared.factor_ids[f]} = {v})" for f, v in pred.terms]
    for pname in pred.props:
        states = prepared.props_holding(pname)
        if not states:
            parts.append("false")
        else:
            clauses = [
                _conj(
                    [
                        f"({fid} = {prepared.lts.states[s][i]})"
                        for i, fid in enumerate(prepared.factor_ids)
                    ]
                )
                for s in states
            ]
            parts.append(_disj(clauses))
    return _conj(parts)


def render_lustre(
    prepared: Prepared,
    compiled: _CompiledController | None,
    connector: str,
    version: str,
    max_depth: int,
) -> tuple[str, dict[str, Any]]:
    """Generate Kind 2 Lustre v6 text and the embedded verification header."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    fids, cids = prepared.factor_ids, prepared.control_ids
    mids = [names.name("obs", m.name, prefix="o_", size=m.size) for m in model.modalities]
    obs_sup = _obs_support(prepared)

    # Embed compact support model + controller in header so validate_target is self-contained.
    header_data = prepared.header(
        connector,
        modalities=[
            {"id": mid, "name": m.name, "size": m.size}
            for mid, m in zip(mids, model.modalities, strict=True)
        ],
        initial=list(lts.initial),
        states=[list(s) for s in lts.states],
        action_radices=list(lts.action_radices),
        transitions=[list(t) for t in lts.transitions],
        obs_support={str(k): [list(o) for o in v] for k, v in obs_sup.items()},
        prop_states={p.ident: p.states(lts) for p in prepared.properties()},
        controller=compiled.to_header() if compiled is not None else None,
        max_depth=max_depth,
    )

    lines: list[str] = [
        f"-- {header_line(header_data)}",
        f"-- Generated by GNN-Connector {connector} {version} from {prepared.model_name!r}",
        f"-- ({prepared.graph.graph_id}); qualitative support abstraction for Kind 2.",
        "",
    ]

    # 1. Plant node
    plant_inputs = [
        *[f"{cid}: int" for cid in cids],
        *[f"oracle_{fid}: int" for fid in fids],
        *[f"oracle_{mid}: int" for mid in mids],
    ]
    plant_outputs = [
        *[f"{fid}: int" for fid in fids],
        *[f"{mid}: int" for mid in mids],
    ]
    lines.append(f"node plant({'; '.join(plant_inputs)}) returns ({'; '.join(plant_outputs)});")
    lines.append("var")
    lines.append("  init_ok: bool;")
    lines.append("  trans_ok: bool;")
    if mids:
        lines.append("  obs_ok: bool;")
    lines.append("let")
    for fid in fids:
        lines.append(f"  {fid} = oracle_{fid};")
    for mid in mids:
        lines.append(f"  {mid} = oracle_{mid};")

    init_clauses = [
        _disj([f"({fid} = {v})" for v in prepared.initial_values(i)]) for i, fid in enumerate(fids)
    ]
    lines.append(f"  init_ok = ({_conj(init_clauses)}) -> true;")

    trans_per_factor: list[str] = []
    for pos, fid in enumerate(fids):
        group = prepared.control_of(pos)
        cases: list[str] = []
        for (prev, a), nxts in sorted(prepared.successors(pos).items()):
            guard = f"(pre({fid}) = {prev})"
            if group is not None:
                guard = f"({guard} and (pre({cids[group]}) = {a}))"
            rhs = _disj([f"({fid} = {nxt})" for nxt in nxts])
            cases.append(f"({guard} => {rhs})")
        trans_per_factor.append(_conj(cases))
    lines.append(f"  trans_ok = true -> {_conj(trans_per_factor)};")
    lines.append("  assert init_ok;")
    lines.append("  assert trans_ok;")

    if mids:
        obs_clauses: list[str] = []
        for s_idx, state in enumerate(lts.states):
            st_guard = _conj([f"({fid} = {val})" for fid, val in zip(fids, state, strict=True)])
            allowed_obs = _disj(
                [
                    _conj([f"({mid} = {ov})" for mid, ov in zip(mids, ovec, strict=True)])
                    for ovec in obs_sup[s_idx]
                ]
            )
            obs_clauses.append(f"({st_guard} => {allowed_obs})")
        lines.append(f"  obs_ok = {_conj(obs_clauses)};")
        lines.append("  assert obs_ok;")
    lines.append("tel;")
    lines.append("")

    # 2. Controller node (when present)
    if compiled is not None:
        ctrl_in = [f"{mids[m_idx]}: int" for m_idx in compiled.obs_indices]
        ctrl_out = [f"{cids[g_idx]}: int" for g_idx in compiled.ctrl_indices]
        lines.append(f"node controller({'; '.join(ctrl_in)}) returns ({'; '.join(ctrl_out)});")
        lines.append("var")
        # Shift register variables: h_<slot>_<obs_idx> where slot 0 = current, slot k = k steps ago
        for slot in range(compiled.window):
            for m_idx in compiled.obs_indices:
                lines.append(f"  h_{slot}_{mids[m_idx]}: int;")
        lines.append("let")
        for m_idx in compiled.obs_indices:
            mid = mids[m_idx]
            lines.append(f"  h_0_{mid} = {mid};")
            for slot in range(1, compiled.window):
                lines.append(f"  h_{slot}_{mid} = -1 -> pre(h_{slot - 1}_{mid});")

        for out_pos, g_idx in enumerate(compiled.ctrl_indices):
            cid = cids[g_idx]
            expr = str(compiled.default_action[out_pos])
            # Build nested if/then/else (longest histories matched first)
            ordered = sorted(compiled.entries, key=lambda e: len(e[0]))
            for hist, act in ordered:
                conds: list[str] = []
                hlen = len(hist)
                for step_pos, obs_vals in enumerate(hist):
                    # oldest-first: hist[-1] is slot 0 (newest), hist[0] is slot hlen - 1
                    slot = hlen - 1 - step_pos
                    for obs_pos, m_idx in enumerate(compiled.obs_indices):
                        conds.append(f"(h_{slot}_{mids[m_idx]} = {obs_vals[obs_pos]})")
                if hlen < compiled.window:
                    # Ensure older slots are uninitialized (-1) for short prefix match
                    for m_idx in compiled.obs_indices:
                        conds.append(f"(h_{hlen}_{mids[m_idx]} = -1)")
                guard = _conj(conds)
                expr = f"(if {guard} then {act[out_pos]} else {expr})"
            lines.append(f"  {cid} = {expr};")
        lines.append("tel;")
        lines.append("")

    # 3. Main closed-loop (or open-loop) verification node
    controlled_cids = (
        {cids[g_idx] for g_idx in compiled.ctrl_indices} if compiled is not None else set()
    )
    free_cids = [cid for cid in cids if cid not in controlled_cids]
    main_inputs = [
        *[f"in_{cid}: int" for cid in free_cids],
        *[f"oracle_{fid}: int" for fid in fids],
        *[f"oracle_{mid}: int" for mid in mids],
    ]
    main_outputs = [
        *[f"{fid}: int" for fid in fids],
        *[f"{mid}: int" for mid in mids],
        *[f"{cid}: int" for cid in cids],
        *[f"{p.ident}: bool" for p in prepared.forbid],
        *[f"{g.ident}: bool" for g in prepared.goal],
    ]
    lines.append(f"node main({'; '.join(main_inputs)}) returns ({'; '.join(main_outputs)});")
    lines.append("let")
    lines.append("  --%MAIN;")
    for cid in free_cids:
        lines.append(f"  {cid} = in_{cid};")
        g_idx = cids.index(cid)
        lines.append(f"  assert ({cid} >= 0 and {cid} < {model.controls[g_idx].size});")

    plant_call_args = [
        *cids,
        *[f"oracle_{fid}" for fid in fids],
        *[f"oracle_{mid}" for mid in mids],
    ]
    plant_lhs = ", ".join([*fids, *mids])
    lines.append(f"  ({plant_lhs}) = plant({', '.join(plant_call_args)});")

    if compiled is not None:
        ctrl_lhs = ", ".join(cids[g_idx] for g_idx in compiled.ctrl_indices)
        ctrl_args = ", ".join(mids[m_idx] for m_idx in compiled.obs_indices)
        lines.append(f"  ({ctrl_lhs}) = controller({ctrl_args});")

    for pred in prepared.forbid:
        bad = _state_pred_expr(prepared, pred)
        lines.append(f"  -- forbid: {comment_safe(pred.text)}")
        lines.append(f"  {pred.ident} = not ({bad});")
        lines.append(f"  --%PROPERTY {pred.ident};")
    for goal in prepared.goal:
        reached = _state_pred_expr(prepared, goal)
        lines.append(f"  -- goal: {comment_safe(goal.text)}")
        lines.append(f"  {goal.ident} = {reached};")

    lines.append("tel;")
    return "\n".join(lines) + "\n", header_data


# ------------------------------------------------------- structural & BFS check
def _check_lustre_syntax(text: str, header: Mapping[str, Any]) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    nodes: list[str] = []
    depth = 0
    has_main_pragma = False
    prop_pragmas: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line == "--%MAIN;":
            has_main_pragma = True
            continue
        pm = _PROP_PRAGMA.match(line)
        if pm:
            prop_pragmas.append(pm.group(1))
            continue
        if line.startswith("--"):
            continue
        nm = _NODE_DECL.match(line)
        if nm:
            nodes.append(nm.group(1))
            depth += 1
        elif line == "tel;":
            if depth <= 0:
                diags.append(error("GC-LUSTRE-002", f"line {lineno}: unmatched 'tel;'"))
            else:
                depth -= 1
    if depth != 0:
        diags.append(error("GC-LUSTRE-002", f"{depth} unclosed Lustre node block(s)"))
    if "main" not in nodes or not has_main_pragma:
        diags.append(error("GC-LUSTRE-002", "missing main node or --%MAIN; pragma"))
    expected_forbid = [
        str(p["id"]) for p in header.get("properties") or [] if p.get("kind") == "forbid"
    ]
    missing = [pid for pid in expected_forbid if pid not in prop_pragmas]
    if missing:
        diags.append(
            error("GC-LUSTRE-002", f"missing --%PROPERTY pragma(s) for: {', '.join(missing)}")
        )
    return diags


def _controller_action(
    ctrl: Mapping[str, Any],
    history: tuple[tuple[int, ...], ...],
    action_radices: Sequence[int],
) -> list[int]:
    """Return allowed joint action indices given observation history under ``ctrl``."""
    window = int(ctrl["window"])
    tail = history[-window:]
    chosen: tuple[int, ...] | None = None
    # Match exact window tail (longest entry first if any)
    for entry in ctrl.get("entries") or []:
        ehist = tuple(tuple(int(v) for v in step) for step in entry["history"])
        if ehist == tail or (
            len(ehist) < len(tail) and len(history) == len(ehist) and ehist == history
        ):
            chosen = tuple(int(v) for v in entry["action"])
            break
    if chosen is None:
        chosen = tuple(int(v) for v in ctrl["default_action"])

    ctrl_indices: list[int] = [int(i) for i in ctrl["ctrl_indices"]]
    fixed = dict(zip(ctrl_indices, chosen, strict=True))
    per_group = [[fixed[g]] if g in fixed else list(range(r)) for g, r in enumerate(action_radices)]
    if not action_radices:
        return [0]
    return [ravel(combo, tuple(action_radices)) for combo in itertools.product(*per_group)]


def _verify_closed_loop(header: Mapping[str, Any]) -> list[Finding]:
    """Exact bounded BFS over ``(state, obs_history)`` for forbid invariants and goal witnesses."""
    states: list[tuple[int, ...]] = [tuple(int(v) for v in s) for s in header.get("states") or []]
    initial: list[int] = [int(i) for i in header.get("initial") or []]
    action_radices = tuple(int(r) for r in header.get("action_radices") or [])
    transitions: dict[tuple[int, int], list[int]] = {}
    for s, a, t in header.get("transitions") or []:
        transitions.setdefault((int(s), int(a)), []).append(int(t))
    raw_obs = header.get("obs_support") or {}
    obs_support: dict[int, list[tuple[int, ...]]] = {
        int(k): [tuple(int(v) for v in o) for o in vlist] for k, vlist in raw_obs.items()
    }
    ctrl: Mapping[str, Any] | None = header.get("controller")
    max_depth = int(header.get("max_depth") or DEFAULT_MAX_DEPTH)
    prop_states: dict[str, set[int]] = {
        str(k): {int(x) for x in v} for k, v in (header.get("prop_states") or {}).items()
    }
    properties = list(header.get("properties") or [])
    if not properties:
        return []

    window = int(ctrl["window"]) if ctrl is not None else 0
    obs_indices = [int(i) for i in ctrl["obs_indices"]] if ctrl is not None else []

    def project_obs(obs: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(obs[i] for i in obs_indices)

    def all_actions_from(s_idx: int, hist: tuple[tuple[int, ...], ...]) -> list[int]:
        if ctrl is not None:
            return _controller_action(ctrl, hist, action_radices)
        return sorted({a for (src, a) in transitions if src == s_idx})

    # BFS state: (s_idx, hist_tuple) -> parent trace
    type NodeKey = tuple[int, tuple[tuple[int, ...], ...]]
    queue: deque[tuple[NodeKey, int]] = deque()
    parent: dict[NodeKey, tuple[NodeKey | None, int | None]] = {}

    for s0 in initial:
        if ctrl is not None:
            for obs0 in obs_support.get(s0, [()]):
                h0 = (project_obs(obs0),)
                key: NodeKey = (s0, h0)
                if key not in parent:
                    parent[key] = (None, None)
                    queue.append((key, 0))
        else:
            key = (s0, ())
            if key not in parent:
                parent[key] = (None, None)
                queue.append((key, 0))

    hit: dict[str, NodeKey] = {}

    def record_hits(key: NodeKey) -> None:
        s_idx = key[0]
        for prop in properties:
            pid = str(prop["id"])
            if pid not in hit and s_idx in prop_states.get(pid, set()):
                hit[pid] = key

    while queue:
        key, depth = queue.popleft()
        record_hits(key)
        if len(hit) == len(properties):
            break
        if depth >= max_depth:
            continue
        s_idx, hist = key
        for act in all_actions_from(s_idx, hist):
            for nxt in transitions.get((s_idx, act), []):
                if ctrl is not None:
                    for obs_n in obs_support.get(nxt, [()]):
                        nxt_hist = (*hist, project_obs(obs_n))[-window:]
                        nkey: NodeKey = (nxt, nxt_hist)
                        if nkey not in parent:
                            parent[nkey] = (key, act)
                            queue.append((nkey, depth + 1))
                else:
                    nkey = (nxt, ())
                    if nkey not in parent:
                        parent[nkey] = (key, act)
                        queue.append((nkey, depth + 1))

    def reconstruct(end_key: NodeKey) -> list[tuple[tuple[int, ...], tuple[int, ...] | None]]:
        chain: list[tuple[int, int | None]] = []
        cur: NodeKey | None = end_key
        incoming_act: int | None = None
        while cur is not None:
            prev_key, act_taken = parent[cur]
            chain.append((cur[0], incoming_act))
            incoming_act = act_taken
            cur = prev_key
        chain.reverse()
        steps: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []
        for s_idx, act in chain:
            digits = unravel(act, action_radices) if act is not None and action_radices else None
            steps.append((states[s_idx], digits))
        return steps

    findings: list[Finding] = []
    for prop in properties:
        pid = str(prop["id"])
        kind = str(prop["kind"])
        found_key = hit.get(pid)
        if kind == "forbid":
            if found_key is not None:
                findings.append(Finding(pid, "invariant", "violated", steps=reconstruct(found_key)))
            else:
                findings.append(Finding(pid, "invariant", "holds"))
        else:
            if found_key is not None:
                findings.append(
                    Finding(pid, "reachability", "reachable", steps=reconstruct(found_key))
                )
            else:
                findings.append(Finding(pid, "reachability", "unreachable"))
    return findings


# --------------------------------------------------------------- connector
class LustreKind2Connector(Connector):
    """Export discrete CIR + finite-memory controller to Lustre v6 for Kind 2."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED)
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared

        raw_ctrl, diags = _select_controller(cir, params)
        if diags:
            return OperationResult.failed("export", self.id, diags[0].message, diags)

        compiled: _CompiledController | None = None
        if raw_ctrl is not None:
            compiled, cdiags = _compile_controller(prepared, raw_ctrl)
            if cdiags:
                return OperationResult.failed("export", self.id, cdiags[0].message, cdiags)

        max_depth = int(params.get("max_depth") or DEFAULT_MAX_DEPTH)
        text, header_data = render_lustre(
            prepared, compiled, self.id, self.manifest.version, max_depth
        )
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        if compiled is not None:
            loss.add(
                LossItem(
                    "LOSS-CONTROLLER-WINDOW",
                    LossSeverity.INFO,
                    f"finite-memory controller uses observation window={compiled.window}; "
                    "full belief history is approximated by the bounded window",
                )
            )
        else:
            loss.add(
                LossItem(
                    "LOSS-LUSTRE-OPEN-LOOP",
                    LossSeverity.INFO,
                    "no controller annotation attached; exported open-loop plant with free actions",
                )
            )
        if any(f.labels for f in prepared.model.factors):
            loss.add(
                LossItem(
                    "LOSS-LUSTRE-LABELS",
                    LossSeverity.INFO,
                    "state labels are comments; streams range over integer indices 0..n-1",
                )
            )

        artifact = Artifact("model.lus", MEDIA_TYPE, text)
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[artifact],
            data={
                "identifiers": names.table(),
                "controller": compiled.annotation_id if compiled is not None else None,
                "window": compiled.window if compiled is not None else None,
                "properties": [p.to_dict() for p in prepared.properties()],
                "modalities": header_data["modalities"],
            },
        )
        if params.get("check"):
            checked = self.validate_target(artifact, cir=cir)
            result.diagnostics.extend(checked.diagnostics)
            result.data["validation"] = {"outcome": checked.outcome.value, **checked.data}
            if checked.cir is not None:
                result.cir = checked.cir
        return result.settle()

    def validate_target(self, artifact: Artifact, cir: CIRGraph | None = None) -> OperationResult:
        problem = artifact_problem(artifact, self.id)
        if problem is not None:
            return problem
        header = read_header(artifact) or {}
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")

        syntax_diags = _check_lustre_syntax(text, header)
        if syntax_diags:
            return OperationResult.failed(
                "validate_target", self.id, syntax_diags[0].message, syntax_diags
            )

        findings = _verify_closed_loop(header)
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            diagnostics=[
                info(
                    "GC-LUSTRE-010",
                    "external kind2 binary is unavailable: no pinned kind2 tool",
                )
            ],
            data={
                "structure": "ok",
                "controller": (header.get("controller") or {}).get("id"),
                "kind2_cli": {
                    "outcome": "unavailable",
                    "reason": "no pinned kind2 binary",
                },
            },
        )
        attach_findings(
            result,
            header,
            findings,
            cir=cir,
            source={
                "tool": "lustre.kind2",
                "version": self.manifest.version,
                "connector": self.id,
                "artifact_hash": artifact.hash,
            },
            prefix="lustre",
        )
        return result.settle()
