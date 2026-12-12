"""``jani.model``: JANI model interchange (JSON) for discrete CIR models (W2, #37).

* Export: the exact model (:mod:`connectors.formal.exact`) as a JANI ``dtmc``
  or ``mdp``: one automaton per factor synchronizing on every action, or the
  flat form; probabilities as exact ``/`` expressions; reachability properties
  for the preferred observations; the exact model in the ``x-gnn-connector``
  map (:mod:`.model`).
* Import: small finite networks (:mod:`.network`): every state is enumerated,
  each action must be a single distribution per state, and the result is the
  flat model of :mod:`cir.factor` with its factorization (restored from the
  map, or detected) in ``metadata.factorization``.
* ``validate_target``: the structural schema
  (``data/schemas/jani-model.schema.json``), then, for an exported model, the
  network's exact transition system against the one ``B`` defines.
  Building with a model checker is ``storm.check``'s job.

Fidelity (L2): the flat transition semantics, ``B`` and ``D`` as exact
rationals over the joint states and actions (:meth:`JaniConnector.projection`).
"""

from __future__ import annotations

import json
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from gnn_connector.cir.factor import FactorError, FlatModel, factor, flatten, ravel
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.exact import ExactError, ExactModel, exact_model
from gnn_connector.connectors.formal.views import View
from gnn_connector.connectors.jani.model import (
    MAP_KEY,
    JaniError,
    build,
    plan_from_map,
)
from gnn_connector.connectors.jani.network import (
    Explored,
    Network,
    NetworkError,
    StateKey,
    choices,
    explore,
    initial_states,
    parse_network,
)
from gnn_connector.connectors.prism.model import START, Plan, expected, factor_vars
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/json"
FILE = "model.jani"
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schemas" / "jani-model.schema.json"
MAX_BYTES = 16 * 1024 * 1024
MAX_ERRORS = 20


@cache
def schema_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def schema_problems(document: Any) -> list[str]:
    """Structural schema violations, sorted (empty when the document fits)."""
    found = sorted(
        schema_validator().iter_errors(document), key=lambda e: [str(p) for p in e.absolute_path]
    )
    return [f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message[:200]}" for e in found]


def dumps(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


def loads(data: bytes) -> Any:
    """JSON within the size cap (ValueError for anything else)."""
    if len(data) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES} bytes")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, RecursionError) as exc:
        raise ValueError(str(exc)) from exc


class JaniConnector(Connector):
    # ------------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        p = common.params(opts)
        level = self.claimed_level("export")
        model = common.model_for(self.id, "export", cir, p, level)
        if isinstance(model, OperationResult):
            return model
        try:
            out = build(
                model,
                model_type=str(p.get("model_type", "auto")),
                layout=str(p.get("layout", "factored")),
                max_states=int(p.get("max_states", 4096)),
                describe={"connector": self.id, "version": self.manifest.version},
            )
        except (JaniError, ExactError) as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        problems = schema_problems(out.document)
        if problems:  # pragma: no cover - the writer and the schema disagree: a defect
            return OperationResult.failed("export", self.id, f"schema: {problems[0]}")
        loss = LossReport(self.id, "export", level, [*model.loss, *out.loss])
        if model.modalities:
            loss.add(
                LossItem(
                    "LOSS-JANI-OBSERVATION",
                    LossSeverity.WARN,
                    "JANI 1 has no observations: A is not part of the model (it travels in the "
                    "x-gnn-connector map; prism.export keeps it as a POMDP)",
                    scope=",".join(m.a_node for m in model.modalities),
                    recoverable_via="x-gnn-connector map",
                )
            )
        if any(m.c is not None for m in model.modalities):
            loss.add(
                LossItem(
                    "LOSS-JANI-PREFERENCES",
                    LossSeverity.INFO,
                    "C is not a JANI reward; the properties ask for its preferred observations",
                    scope=",".join(m.c_node for m in model.modalities if m.c_node),
                    recoverable_via="x-gnn-connector map",
                )
            )
        if out.plan.start:
            loss.add(
                LossItem(
                    "LOSS-JANI-START-STATE",
                    LossSeverity.INFO,
                    "JANI has no initial distribution: a start edge draws D, so step bounds "
                    "count one extra step",
                )
            )
        dropped = common.not_in_view(cir, common.model_nodes(model))
        if dropped is not None:
            loss.add(dropped)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact(FILE, MEDIA_TYPE, dumps(out.document))],
            data={
                "jani": {
                    "type": out.plan.model_type,
                    "layout": out.plan.layout,
                    "automata": [a["name"] for a in out.document["automata"]],
                    "actions": [a["name"] for a in out.document["actions"]],
                    "properties": [item["name"] for item in out.properties],
                    **model.summary(),
                }
            },
        ).settle()

    # --------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            document = loads(artifact.data)
        except ValueError as exc:
            return OperationResult.failed("validate_target", self.id, f"not JANI JSON: {exc}")
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        problems = schema_problems(document)
        result.data["schema"] = {
            "name": "jani-model (structural subset)",
            "valid": not problems,
            "problems": problems[:MAX_ERRORS],
        }
        if problems:
            result.diagnostics.append(error("GC-JANI-001", f"schema: {problems[0]}"))
            return result.settle()
        try:
            network = parse_network(document)
        except NetworkError as exc:
            result.diagnostics.append(
                warning("GC-JANI-005", f"valid JANI, but not explored here: {exc}")
            )
            return result.settle()
        mapping = document.get(MAP_KEY) if isinstance(document, dict) else None
        if not isinstance(mapping, dict):
            result.diagnostics.append(
                warning("GC-JANI-002", "no x-gnn-connector map: transitions not compared with B")
            )
            return result.settle()
        try:
            view, plan = plan_from_map(mapping)
            comparison = compare(network, view, plan)
        except (KeyError, TypeError, ValueError) as exc:
            return OperationResult.failed(
                "validate_target", self.id, f"unreadable or inconsistent map: {exc}"
            )
        result.data["comparison"] = comparison
        if not comparison["equal"]:
            result.diagnostics.append(
                error("GC-JANI-004", f"transitions differ from B: {comparison['mismatches'][0]}")
            )
        return result.settle()

    # ------------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            document = loads(src.data)
        except ValueError as exc:
            return OperationResult.failed("import", self.id, f"not JANI JSON: {exc}")
        problems = schema_problems(document)
        if problems:
            return OperationResult.failed(
                "import",
                self.id,
                f"not a JANI model: {problems[0]}",
                [error("GC-JANI-001", p) for p in problems[:MAX_ERRORS]],
            )
        try:
            network = parse_network(document)
        except NetworkError as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        level = self.claimed_level("import")
        loss = LossReport(self.id, "import", level)
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        mapping = document.get(MAP_KEY)
        try:
            if isinstance(mapping, dict):
                try:
                    view, plan = plan_from_map(mapping)
                except (KeyError, TypeError, ValueError) as exc:
                    result.diagnostics.append(warning("GC-JANI-003", f"map ignored: {exc}"))
                    flat = read_explored(network, loss)
                else:
                    flat = read_mapped(network, view, plan, loss)
            else:
                flat = read_explored(network, loss)
        except NetworkError as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        for what in network.ignored:
            loss.add(LossItem("LOSS-JANI-NOT-IMPORTED", LossSeverity.INFO, f"{what} not imported"))
        graph = flat.to_cir(Origin(self.id, src.hash))
        graph.metadata["model_name"] = str(document.get("name") or src.name)
        graph.metadata["model_kind"] = "discrete"
        result.cir, result.loss = graph, loss
        result.data["jani"] = {
            "type": network.model_type,
            "states": len(flat.states),
            "actions": list(flat.actions),
            "factorization": bool(flat.factorization),
        }
        return result.settle()

    # -------------------------------------------------------------- fidelity
    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return flat_semantics(graph)


# ------------------------------------------------------------------ helpers
def _key(network: Network, values: dict[str, int]) -> StateKey:
    locations = tuple(0 for _ in network.automata)
    return locations, tuple(values.get(name, 0) for name in network.names)


def _only(options: list[dict[StateKey, Fraction]], where: str) -> dict[StateKey, Fraction]:
    distinct = {tuple(sorted(o.items())) for o in options}
    if len(distinct) != 1:
        raise NetworkError(f"{where}: {len(distinct)} different choices (nondeterminism)")
    return options[0]


def compare(network: Network, view: View, plan: Plan) -> dict[str, Any]:
    """The network's exact transition system against the one the map's exact model defines."""
    order = [v.name for v in plan.variables]
    missing = [n for n in order if n not in network.names]
    if missing:
        return {"equal": False, "rows": 0, "mismatches": [f"no variable {missing}"]}
    initial, rows = expected(view, plan)
    dtmc = plan.model_type == "dtmc"

    def values(key: StateKey) -> tuple[int, ...]:
        named = dict(zip(network.names, key[1], strict=True))
        return tuple(named[n] for n in order)

    start = [_key(network, dict(zip(order, s, strict=True))) for s in initial]
    explored = explore(network, start)
    found: dict[tuple[tuple[int, ...], str | None], dict[tuple[int, ...], Fraction]] = {}
    for state, table in explored.choices.items():
        for label, options in table.items():
            for dist in options:
                key = (values(state), None if dtmc else label)
                if key in found:
                    raise ValueError(f"several choices for {key}")
                found[key] = {values(nxt): p for nxt, p in dist.items()}
    mismatches = [
        f"state {dict(zip(order, key[0], strict=True))} action {key[1]}: "
        f"expected {rows.get(key)}, JANI {found.get(key)}"
        for key in sorted(set(rows) | set(found), key=repr)
        if rows.get(key) != found.get(key)
    ]
    return {
        "equal": not mismatches,
        "rows": len(rows),
        "states": len(explored.states),
        "exact": True,
        "mismatches": mismatches[:MAX_ERRORS],
    }


def read_mapped(network: Network, view: View, plan: Plan, loss: LossReport) -> FlatModel:
    """A network exported here: every joint state of the map's factors, in their order."""
    original = view.original
    fvars = factor_vars(plan)
    live = {START: 1} if plan.start else {}
    states = view.model.states()
    radices = view.model.state_radices
    n = len(states)
    k = len(view.action_names)
    b = [[[Fraction(0)] * k for _ in range(n)] for _ in range(n)]
    for state in states:
        source = _key(network, {**live, **{v.name: d for v, d in zip(fvars, state, strict=True)}})
        table = choices(network, source)
        for a, label in enumerate(view.action_names):
            if plan.model_type == "dtmc":
                options = [o for opts in table.values() for o in opts]
            else:
                options = table.get(label) or []
            if not options:
                raise NetworkError(f"action {label} is not enabled in state {state}")
            for nxt, p in _only(options, f"state {state}").items():
                named = dict(zip(network.names, nxt[1], strict=True))
                digits = tuple(named[v.name] for v in fvars)
                b[ravel(digits, radices)][ravel(state, radices)][a] = p
    d: list[Fraction] | None = None
    if plan.start:
        zero = _key(network, {START: 0, **{v.name: 0 for v in fvars}})
        first = _only(choices(network, zero).get(START) or [], "the start state")
        d = [Fraction(0)] * n
        for nxt, p in first.items():
            named = dict(zip(network.names, nxt[1], strict=True))
            d[ravel(tuple(named[v.name] for v in fvars), radices)] = p
    elif plan.init == "values":
        (init,) = initial_states(network)
        named = dict(zip(network.names, init[1], strict=True))
        d = [Fraction(0)] * n
        d[ravel(tuple(named[v.name] for v in fvars), radices)] = Fraction(1)
    else:
        loss.add(_initial_set_loss())
    labelled = flatten(original.structure, max_states=max(original.n_states, 1))
    flat = FlatModel(b, d, None, None, labelled.states, labelled.actions, None, {})
    record = original.structure.factorization()
    record["observations"] = []
    try:
        factor(flat, record)  # the network must be exactly the product the map records
    except (FactorError, KeyError, TypeError, ValueError) as exc:
        loss.add(
            LossItem(
                "LOSS-JANI-NOT-A-PRODUCT",
                LossSeverity.WARN,
                f"the network is not the product its map records ({exc}); imported flat",
            )
        )
        record = {}
    return FlatModel(flat.b, flat.d, None, None, flat.states, flat.actions, None, record)


def read_explored(network: Network, loss: LossReport) -> FlatModel:
    """Any supported network: its reachable states, one distribution per action and state."""
    explored: Explored = explore(network)
    states = explored.states
    index = {s: i for i, s in enumerate(states)}
    labels = sorted(
        {label for table in explored.choices.values() for label in table},
        key=lambda a: "" if a is None else a,
    )
    dtmc = network.model_type == "dtmc"
    actions = ["noop"] if dtmc else [label or "tau" for label in labels]
    n, k = len(states), len(actions)
    b = [[[Fraction(0)] * k for _ in range(n)] for _ in range(n)]
    disabled = 0
    for state in states:
        table = explored.choices[state]
        columns: list[list[dict[StateKey, Fraction]]]
        if dtmc:
            columns = [[o for opts in table.values() for o in opts]]
        else:
            columns = [table.get(label) or [] for label in labels]
        for a, options in enumerate(columns):
            if not options:
                disabled += 1
                b[index[state]][index[state]][a] = Fraction(1)
                continue
            for nxt, p in _only(options, f"state {index[state]}").items():
                b[index[nxt]][index[state]][a] += p
    if disabled:
        loss.add(
            LossItem(
                "LOSS-JANI-DISABLED-ACTION",
                LossSeverity.WARN,
                f"{disabled} (state, action) pair(s) without a transition became self-loops",
            )
        )
    d: list[Fraction] | None = None
    if len(explored.initial) == 1:
        d = [Fraction(1) if s == explored.initial[0] else Fraction(0) for s in states]
    else:
        loss.add(_initial_set_loss())
    names = network.names
    located = any(len(a.locations) > 1 for a in network.automata)

    def label(state: StateKey) -> str:
        text = ",".join(f"{n}={v}" for n, v in zip(names, state[1], strict=True))
        if located:
            where = [a.locations[loc] for a, loc in zip(network.automata, state[0], strict=True)]
            text += "@" + ",".join(where)
        return text

    state_labels = tuple(label(s) for s in states)
    return FlatModel(b, d, None, None, state_labels, tuple(actions), None, {})


def _initial_set_loss() -> LossItem:
    return LossItem(
        "LOSS-JANI-INITIAL-SET",
        LossSeverity.WARN,
        "several initial states and no distribution over them: the imported model has no D",
    )


def flat_semantics(graph: CIRGraph) -> dict[str, Any]:
    """``B`` and ``D`` over joint states and actions, exact, keyed by their labels."""
    try:
        model: ExactModel = exact_model(graph)
    except ExactError as exc:
        return {"error": str(exc)}
    flat = flatten(model.structure, max_states=max(model.n_states, 1))
    states, actions = flat.states, flat.actions
    b = {
        states[j]: {
            actions[a]: {
                states[i]: str(Fraction(flat.b[i][j][a]))
                for i in range(len(states))
                if flat.b[i][j][a]
            }
            for a in range(len(actions))
        }
        for j in range(len(states))
    }
    d = (
        {states[i]: str(Fraction(p)) for i, p in enumerate(flat.d) if p}
        if flat.d is not None
        else None
    )
    return {"states": list(states), "actions": list(actions), "B": b, "D": d}
