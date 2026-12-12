"""``BPLBinding`` GNN section (SPEC 21.3): parse and validate.

The section is a Markdown list whose items are YAML (``- key: value``). GNN
keeps unknown sections verbatim (verified for GNN 5.4.0: the parser stores
them in raw sections, and the bridge carries them in ``metadata.sections``),
so the binding round-trips through GNN untouched and is checked here.

Keys (audited against BPL 2.4.0, see ``docs/bpl_audit.md``):

* ``bpl_catalog``: ``"catalogs/bpl.intents.yaml@<catalog version or hash>"``;
* ``compliance_context``: ``Research`` | ``GLP`` | ``GMP`` (BPL ``ProtocolContext``);
* ``target_backend``: ``simulation`` | ``manual`` | ``liquid_handler``
  (``bplc`` targets ``simulation``, ``human``, ``biomek``);
* ``declarations``: ``{labware: [...], reagents: [...]}``, each item a mapping
  with ``name`` plus BPL declaration fields;
* ``unit_bindings``: ``{name: {dim, unit, bounds: [low, high]}}`` (units are
  GNN-Connector codes; the emitter maps them to BPL units);
* ``action_intent_map``: ``[{a: <action index>, intent, params}]`` or
  ``[{a, steps: [{intent, params}, ...]}]`` with an optional ``label``;
* ``observation_trace_map``, ``trust_policy``: used at trace ingest.

Shape problems become diagnostics, never exceptions; whether an intent or unit
exists in BPL is checked against the audited catalog when BPL is emitted.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import yaml

from gnn_connector.core import units
from gnn_connector.core.admission import Compliance
from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.discretize import DiscretizationError, from_declaration

SECTION = "BPLBinding"
TARGET_BACKENDS = ("simulation", "manual", "liquid_handler")
DECLARATION_KINDS = ("labware", "reagents")


@dataclass
class BPLBinding:
    data: dict[str, Any]
    diagnostics: list[Diagnostic] = field(default_factory=list)

    @property
    def compliance(self) -> str:
        return str(self.data.get("compliance_context", "Research"))

    @property
    def target_backend(self) -> str:
        return str(self.data.get("target_backend", "simulation"))

    @property
    def unit_bindings(self) -> dict[str, dict[str, Any]]:
        raw = self.data.get("unit_bindings") or {}
        return {str(k): dict(v or {}) for k, v in raw.items()} if isinstance(raw, dict) else {}

    @property
    def declarations(self) -> dict[str, list[dict[str, Any]]]:
        raw = self.data.get("declarations") or {}
        if not isinstance(raw, dict):
            return {}
        return {
            kind: [dict(item) for item in raw.get(kind) or [] if isinstance(item, dict)]
            for kind in DECLARATION_KINDS
        }

    def action_steps(self) -> dict[int, list[dict[str, Any]]]:
        """Action index -> the intent calls it lowers to (well-formed entries only)."""
        out: dict[int, list[dict[str, Any]]] = {}
        for entry in self.data.get("action_intent_map") or []:
            if not isinstance(entry, dict) or not _is_index(entry.get("a")):
                continue
            steps = entry.get("steps")
            calls = steps if isinstance(steps, list) else [entry]
            out[int(entry["a"])] = [
                {"intent": c.get("intent"), "params": c.get("params") or {}}
                for c in calls
                if isinstance(c, dict)
            ]
        return out

    def action_label(self, action: int) -> str | None:
        for entry in self.data.get("action_intent_map") or []:
            if isinstance(entry, dict) and entry.get("a") == action and entry.get("label"):
                return str(entry["label"])
        return None

    @property
    def catalog_pin(self) -> str | None:
        text = str(self.data.get("bpl_catalog") or "")
        return text.rsplit("@", 1)[1] if "@" in text else None


def bounds_ok(bounds: Any) -> bool:
    """``[low, high]`` with numeric, ordered ends."""
    if not isinstance(bounds, list) or len(bounds) != 2:
        return False
    try:
        return float(bounds[0]) <= float(bounds[1])
    except (TypeError, ValueError):
        return False


def _is_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def parse_binding(text: str) -> BPLBinding:
    """Parse the section body; problems become diagnostics, never exceptions."""
    lines = []
    for raw in text.splitlines():
        stripped = raw.rstrip()  # YAML handles comments itself
        if stripped.startswith("- "):
            lines.append(stripped[2:])
        elif stripped.strip():
            lines.append(stripped)
    try:
        data = yaml.safe_load("\n".join(lines)) or {}
    except yaml.YAMLError as exc:
        return BPLBinding({}, [error("GC-BPL-001", f"BPLBinding is not valid YAML: {exc}")])
    if not isinstance(data, dict):
        return BPLBinding({}, [error("GC-BPL-001", "BPLBinding must be a mapping of keys")])
    binding = BPLBinding(data)
    out = binding.diagnostics
    try:
        Compliance.parse(binding.compliance)
    except KeyError:
        out.append(
            error(
                "GC-BPL-002",
                f"compliance_context {binding.compliance!r} is not Research, GLP or GMP",
            )
        )
    if binding.target_backend not in TARGET_BACKENDS:
        out.append(
            error(
                "GC-BPL-003", f"target_backend {binding.target_backend!r} not in {TARGET_BACKENDS}"
            )
        )
    _check_units(data, out)
    for entry in data.get("observation_trace_map") or []:
        edges = entry.get("discretize") if isinstance(entry, dict) else None
        if isinstance(edges, dict):  # a core.discretize strategy declaration
            problem = _strategy_problem(edges)
            if problem:
                out.append(error("GC-BPL-006", f"observation {entry.get('factor')}: {problem}"))
        elif edges is not None and not _increasing(edges):
            out.append(
                error(
                    "GC-BPL-006",
                    f"observation {entry.get('factor')}: discretize edges must increase",
                )
            )
    if not str(data.get("bpl_catalog", "")).strip():
        out.append(warning("GC-BPL-007", "no bpl_catalog pinned"))
    _check_action_map(data, out)
    _check_declarations(data, out)
    return binding


def _increasing(edges: Any) -> bool:
    try:
        return isinstance(edges, list) and all(
            float(a) < float(b) for a, b in itertools.pairwise(edges)
        )
    except (TypeError, ValueError):
        return False


def _strategy_problem(declared: dict[str, Any]) -> str | None:
    """Why a strategy declaration cannot be built; a quantile fitted on readings is
    checked when the readings arrive."""
    window = declared.get("window")
    fitted_later = isinstance(window, dict) and "values" not in window
    if declared.get("strategy") == "quantile" and fitted_later:
        return None
    try:
        from_declaration(declared)
    except DiscretizationError as exc:
        return str(exc)
    return None


def _check_units(data: dict[str, Any], out: list[Diagnostic]) -> None:
    raw = data.get("unit_bindings") or {}
    if not isinstance(raw, dict):
        out.append(error("GC-BPL-004", "unit_bindings must be a mapping"))
        return
    for name, spec in raw.items():
        spec = spec if isinstance(spec, dict) else {}
        unit = spec.get("unit")
        if not unit or not units.is_known(str(unit)):
            out.append(error("GC-BPL-004", f"unit binding {name}: unknown unit {unit!r}"))
            continue
        bounds = spec.get("bounds")
        if bounds is not None and not bounds_ok(bounds):
            out.append(error("GC-BPL-005", f"unit binding {name}: bounds must be [low, high]"))
        dim = spec.get("dim")
        actual = units.resolve(str(unit)).dimension
        if dim is not None and str(dim) != actual:
            out.append(
                error(
                    "GC-BPL-008",
                    f"unit binding {name}: dim {dim!r} but unit {unit!r} measures {actual}",
                    repair_hint="make dim the dimension of the unit, or change the unit",
                )
            )


def _check_action_map(data: dict[str, Any], out: list[Diagnostic]) -> None:
    entries = data.get("action_intent_map")
    if entries is None:
        return
    if not isinstance(entries, list):
        out.append(error("GC-BPL-009", "action_intent_map must be a list"))
        return
    seen: set[int] = set()
    for number, entry in enumerate(entries):
        where = f"action_intent_map[{number}]"
        if not isinstance(entry, dict) or not _is_index(entry.get("a")):
            out.append(error("GC-BPL-009", f"{where}: needs an action index 'a' (int >= 0)"))
            continue
        if entry["a"] in seen:
            out.append(error("GC-BPL-009", f"{where}: action {entry['a']} is mapped twice"))
        seen.add(entry["a"])
        steps = entry.get("steps")
        calls = steps if isinstance(steps, list) else [entry]
        if not calls:
            out.append(error("GC-BPL-009", f"{where}: steps is empty"))
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get("intent"), str):
                out.append(error("GC-BPL-009", f"{where}: every step needs an intent name"))
            elif not isinstance(call.get("params") or {}, dict):
                out.append(error("GC-BPL-009", f"{where}: params must be a mapping"))


def _check_declarations(data: dict[str, Any], out: list[Diagnostic]) -> None:
    raw = data.get("declarations")
    if raw is None:
        return
    if not isinstance(raw, dict) or set(raw) - set(DECLARATION_KINDS):
        out.append(
            error("GC-BPL-017", f"declarations must be a mapping with keys {DECLARATION_KINDS}")
        )
        return
    for kind in DECLARATION_KINDS:
        items = raw.get(kind) or []
        if not isinstance(items, list) or not all(
            isinstance(i, dict) and isinstance(i.get("name"), str) for i in items
        ):
            out.append(error("GC-BPL-017", f"declarations.{kind}: a list of {{name: ...}} items"))
