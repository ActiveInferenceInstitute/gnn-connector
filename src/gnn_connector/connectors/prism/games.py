"""``prismgames.export``: concurrent stochastic games for PRISM-games with rPATL (W2, #115).

A GNN model with several control groups is read as a game: each control group
is one player choosing its action concurrently with the others, so the model
is a PRISM-games ``csg`` (verified against PRISM-games 3.2.4, see
``docs/audits/prismgames.export.md``)::

    csg
    player p_u_a m_r_a endplayer            (a player owns the modules of its factors)
    player p_u_b m_r_b endplayer
    module m_r_a
      r_a : [0..2] init 0;
      [u_a_advance] r_a=1 -> 1/2:(r_a'=1) + 1/2:(r_a'=2);   (B of a controlled factor)
    endmodule
    module m_c                               (an uncontrolled factor: no owner,
      c : [0..1] init 0;                      one command per joint action)
      [u_a_retreat,u_b_retreat] c=0 -> 9/10:(c'=0) + 1/10:(c'=1);
    endmodule
    label "goal_1" = r_a=2 & r_b=2;
    rewards "pref_p_u_a" ... endrewards      (expected preference of a player's modalities)

The transitions are the exact ``prod_f B_f`` of the factor service; numbers are
exact rationals. A CSG is fully observed: ``A`` becomes labels (``obs_<m>_<k>``,
``pref_<m>``) and ``C`` the shifted expected-preference rewards, as in
``prism.export``'s MDPs. A modality belongs to the player whose control group
drives every factor it reads; the others count for every player.

Generated rPATL properties: for each declared goal, what each player can
guarantee alone (``<<p>> Pmax=? [ F "goal_i" ]``) and what all players can
achieve together (``<<p1,p2>> Pmax=? [...]``); for each owned preference, the
owner's ``<<p>> Pmax=? [ F "pref_m" ]``; with a horizon, each player's
guaranteed preference (``<<p>> R{"pref_p"}max=? [ C<=H ]``) and the social
welfare of the players' Nash equilibrium (``<<p1:p2>>max=? (R{...}[C<=H] +
...)``).

``validate_target`` runs the pinned PRISM-games in leases: the exported
transition matrix (``-exportmodel``) must equal the exact product of ``B``
for every joint action, the properties are checked (values come back as
``value`` annotations, equilibria with each coalition's value), and the
strategies of the reachability properties (``-exportstrat strat.dot``) come
back as ``strategy`` annotations over the coalition's action variables.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.agents import MultiAgentView, agents_of
from gnn_connector.cir.annotations import AnnotationSet, attach
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import identifier
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.exact import ExactError, ExactModel, State
from gnn_connector.connectors.prism.model import (
    KEYWORDS,
    _distribution,
    _guard,
    _states_expr,
    number,
    prism_identifier,
)
from gnn_connector.connectors.prism.output import (
    PrismOutputError,
    parse_results,
    parse_states,
    parse_transitions,
)
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

TOOL = "prismgames"
MODEL_MEDIA_TYPE = "text/x-prism"
PROPS_MEDIA_TYPE = "text/x-prism-properties"
MODEL_FILE = "model.prism"
CHECK_FILE = "check.props"
STRATEGY_FILE = "strat.dot"
MAP_PREFIX = "// gnn-connector-map: "
MAP_SCHEMA = "gnn-connector/prismgames-map/v1"
GAME_KEYWORDS = KEYWORDS | {"csg", "smg", "player", "endplayer"}
DEFAULT_MAX_JOINT = 4096
MAX_STRATEGIES = 8
MAX_MISMATCHES = 20
TOLERANCE = Fraction(1, 10**12)  # PRISM-games exports doubles
_COALITION = re.compile(r"^Coalition results \(initial state\): \(([^)]*)\)")
_DOT_NODE = re.compile(r'^(\d+) \[label="\d+\\n\(([^)]*)\)"\];$')
_DOT_EDGE = re.compile(r'^(\d+) -> n\d+_\d+ +\[label="\d+:([^:"]+): ((?:\[[^\]]*\])+)--')


class GameError(ValueError):
    """The model cannot be written as a game (an unsupported combination)."""


class GoalError(ValueError):
    """A declared goal names an unknown factor or value."""


@dataclass(frozen=True)
class Player:
    name: str  # the PRISM player
    group: str  # the control group it owns
    node: str  # the group's action variable node
    labels: tuple[str, ...]  # PRISM action label per value


@dataclass
class GameExport:
    text: str
    props: str
    properties: list[dict[str, Any]]
    header: dict[str, Any]
    players: list[Player]
    loss: list[LossItem] = field(default_factory=list)


# ------------------------------------------------------------------ build
def players_of(model: ExactModel, taken: set[str]) -> list[Player]:
    out = []
    for g in model.controls:
        name = prism_identifier(f"p_{g.name}", taken)
        labels = tuple(
            prism_identifier(f"{g.name}_{g.labels[v] if g.labels else v}", taken)
            for v in range(g.size)
        )
        out.append(Player(name, g.name, g.node, labels))
    return out


def owner(model: ExactModel, modality: Any) -> str | None:
    """The control group driving every factor a modality reads (None: none or several)."""
    groups = {next(f.control for f in model.factors if f.name == d) for d in modality.depends_on}
    return groups.pop() if len(groups) == 1 and None not in groups else None


def parse_goals(model: ExactModel, raw: Any) -> list[dict[int, int]]:
    """Option ``goal``: ``{factor: index or label}`` objects (or a list of them)."""
    items = raw if isinstance(raw, list) else ([] if raw is None else [raw])
    position = {f.name: i for i, f in enumerate(model.factors)}
    goals = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, Mapping) or not item:
            raise GoalError(f"goal {n}: expected an object of factor values")
        terms: dict[int, int] = {}
        for key, value in item.items():
            if key not in position:
                raise GoalError(f"goal {n}: {key!r} is not a hidden-state factor")
            f = model.factors[position[key]]
            if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < f.size:
                terms[position[key]] = value
            elif isinstance(value, str) and f.labels and value in f.labels:
                terms[position[key]] = f.labels.index(value)
            else:
                raise GoalError(f"goal {n}: {key} has no value {value!r}")
        goals.append(terms)
    return goals


def build(
    model: ExactModel,
    *,
    goals: Sequence[dict[int, int]] = (),
    max_joint: int = DEFAULT_MAX_JOINT,
    describe: Mapping[str, Any] | None = None,
    agent_view: MultiAgentView | None = None,
) -> GameExport:
    if not model.controls:
        raise GameError("a game needs players: the model has no control group (no actions)")
    taken: set[str] = set(GAME_KEYWORDS)
    variables = [prism_identifier(f.name, taken) for f in model.factors]
    players = players_of(model, taken)
    by_group = {p.group: p for p in players}
    joint = model.actions()
    if len(joint) * max(f.size for f in model.factors) > max_joint and any(
        f.control is None for f in model.factors
    ):
        raise GameError(f"more than {max_joint} joint commands for an uncontrolled factor")
    loss: list[LossItem] = list(model.loss)
    initial = model.initial_state()
    lines = ["csg", ""]
    modules: dict[str, list[str]] = {p.name: [] for p in players}
    body: list[str] = []
    for f, var in zip(model.factors, variables, strict=True):
        module = prism_identifier(f"m_{var}", taken)
        init = f" init {initial[model.factors.index(f)]}" if initial is not None else ""
        body += [f"module {module}", f"  {var} : [0..{f.size - 1}]{init};"]
        if f.control is not None:
            player = by_group[f.control]
            modules[player.name].append(module)
            for a, label in enumerate(player.labels):
                for value in range(f.size):
                    body.append(f"  [{label}] {var}={value} -> {_column(f, value, a, var)};")
        else:
            for action in joint:
                label = ",".join(p.labels[d] for p, d in zip(players, action, strict=True))
                for value in range(f.size):
                    body.append(f"  [{label}] {var}={value} -> {_column(f, value, 0, var)};")
        body += ["endmodule", ""]
    for p in players:
        lines.append(f"player {p.name} {', '.join(modules[p.name])} endplayer")
    lines.append("")
    if initial is None:
        parts = []
        for f, var in zip(model.factors, variables, strict=True):
            support = [(i,) for i, q in enumerate(f.d or ()) if q != 0] if f.d else None
            if support is not None and len(support) < f.size:
                parts.append(f"({_states_expr([var], support, f.size)})")
        lines += [f"init {_guard(parts)} endinit", ""]
        loss.append(
            LossItem(
                "LOSS-PRISMGAMES-INITIAL-SUPPORT",
                LossSeverity.WARN,
                "D is not a point mass: every state of its support is initial (init ... "
                "endinit), its probabilities are dropped and values are per initial state",
            )
        )
    lines += body
    label_lines, prefs = _labels(model, variables)
    goal_names = []
    for n, terms in enumerate(goals, start=1):
        name = f"goal_{n}"
        goal_names.append(name)
        expr = " & ".join(f"{variables[i]}={v}" for i, v in sorted(terms.items()))
        label_lines.append(f'label "{name}" = {expr};')
    lines += [*label_lines, ""] if label_lines else []
    reward_names = _rewards(model, variables, players, lines)
    items = properties(model, players, goal_names, prefs, reward_names, initial is not None)
    if model.modalities:
        loss.append(
            LossItem(
                "LOSS-PRISMGAMES-OBSERVATIONS",
                LossSeverity.WARN,
                "a CSG is fully observed: A becomes labels (possible observations) and the "
                "expected-preference rewards",
                scope=",".join(m.a_node for m in model.modalities),
            )
        )
    shared = [m.name for m in model.modalities if m.c is not None and owner(model, m) is None]
    if shared:
        loss.append(
            LossItem(
                "LOSS-PRISMGAMES-SHARED-PREFERENCE",
                LossSeverity.INFO,
                f"{', '.join(shared)} read factors of several players (or none): their "
                "preferences count for every player",
            )
        )
    if any(m.c is not None for m in model.modalities):
        loss.append(
            LossItem(
                "LOSS-PRISMGAMES-PREFERENCE-SHIFTED",
                LossSeverity.INFO,
                "rewards are E[C - min C] per modality (PRISM-games rewards are non-negative; "
                "log-preferences are shift-invariant)",
            )
        )
    declared_agents = bool(
        agent_view is not None
        and agent_view.has_declared_agents
        and all(agent_view.owner_of_action(p.node) is not None for p in players)
    )
    if not declared_agents:
        loss.append(
            LossItem(
                "LOSS-PRISMGAMES-PLAYERS",
                LossSeverity.INFO,
                "each control group is one player choosing concurrently (GNN has no agent "
                f"declaration): {', '.join(f'{p.name} <- {p.group}' for p in players)}",
            )
        )
    header = {
        "schema": MAP_SCHEMA,
        "graph_id": model.graph_id,
        "model": model.to_dict(),
        "variables": variables,
        "players": [
            {"name": p.name, "group": p.group, "node": p.node, "labels": list(p.labels)}
            for p in players
        ],
        "properties": items,
        "initial_state": list(initial) if initial is not None else None,
        **({"generator": dict(describe)} if describe else {}),
    }
    comment = [
        f"// Generated by GNN-Connector from {_comment(model.name)!r} ({model.graph_id});",
        "// regenerate it, do not edit it.",
    ]
    text = "\n".join([*comment, MAP_PREFIX + json.dumps(header, sort_keys=True), "", *lines])
    props = "\n".join([*comment, "", *(f"{item['text']};" for item in items)]) + "\n"
    return GameExport(text.rstrip() + "\n", props, items, header, players, loss)


def _comment(text: str) -> str:
    return "".join(ch if ch.isprintable() else " " for ch in text)[:120]


def _column(f: Any, value: int, action: int, var: str) -> str:
    column = f.column(value, action)
    return _distribution([(p, [(var, nxt)]) for nxt, p in enumerate(column) if p != 0])


def _labels(model: ExactModel, variables: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """``obs_<m>_<k>`` (the observation is possible) and ``pref_<m>`` labels."""
    position = {f.name: i for i, f in enumerate(model.factors)}
    lines: list[str] = []
    prefs: dict[str, str] = {}
    for m in model.modalities:
        base = identifier(m.name)
        deps = [variables[position[d]] for d in m.depends_on]
        total = 1
        for d in m.depends_on:
            total *= model.factors[position[d]].size
        for k in range(m.size):
            tuples = {
                tuple(model.digits(m, s))
                for s in model.states()
                if m.likelihood(k, model.digits(m, s)) != 0
            }
            lines.append(f'label "obs_{base}_{k}" = {_states_expr(deps, tuples, total)};')
        best = m.preferred
        if best is not None:
            tuples = {
                tuple(model.digits(m, s)) for s in model.states() if best in model.most_likely(m, s)
            }
            prefs[m.name] = f"pref_{base}"
            lines.append(f'label "pref_{base}" = {_states_expr(deps, tuples, total)};')
    return lines, prefs


def _rewards(
    model: ExactModel, variables: Sequence[str], players: Sequence[Player], lines: list[str]
) -> dict[str, str]:
    """One reward structure per player with preferences: its own and the shared modalities.

    The reward reads only the factors those modalities depend on.
    """
    position = {f.name: i for i, f in enumerate(model.factors)}
    out: dict[str, str] = {}
    for p in players:
        mine = [
            m for m in model.modalities if m.c is not None and owner(model, m) in (p.group, None)
        ]
        if not any(owner(model, m) == p.group for m in mine):
            continue
        name = f"pref_{p.name}"
        out[p.name] = name
        lines.append(f'rewards "{name}"')
        deps = sorted({position[d] for m in mine for d in m.depends_on})
        for digits in itertools.product(*(range(model.factors[i].size) for i in deps)):
            at = dict(zip(deps, digits, strict=True))
            value = Fraction(0)
            for m in mine:
                c = m.c or ()
                cell = [at[position[d]] for d in m.depends_on]
                value += sum(
                    (m.likelihood(k, cell) * (c[k] - m.offset) for k in range(m.size)),
                    Fraction(0),
                )
            if value != 0:
                guard = _guard(f"{variables[i]}={d}" for i, d in zip(deps, digits, strict=True))
                lines.append(f"  {guard} : {number(value)};")
        lines += ["endrewards", ""]
    return out


def properties(
    model: ExactModel,
    players: Sequence[Player],
    goals: Sequence[str],
    prefs: Mapping[str, str],
    rewards: Mapping[str, str],
    single_initial: bool,
) -> list[dict[str, Any]]:
    """rPATL queries: per-player guarantees, the grand coalition and Nash equilibria."""
    items: list[dict[str, Any]] = []
    names = [p.name for p in players]

    def reach(coalition: Sequence[str], label: str, note: str) -> None:
        text = f'<<{",".join(coalition)}>> Pmax=? [ F "{label}" ]'
        if not single_initial:
            text = f'filter(printall, {text}, "init")'
        items.append(
            {"text": text, "kind": "reach", "coalition": list(coalition), "note": note,
             "strategy": single_initial}
        )  # fmt: skip

    for goal in goals:
        for p in names:
            reach([p], goal, f"what {p} can guarantee alone against the others")
        if len(names) > 1:
            reach(names, goal, "what all players can achieve together")
    for m in model.modalities:
        group = owner(model, m)
        if m.name in prefs and group is not None:
            p = next(x.name for x in players if x.group == group)
            reach([p], prefs[m.name], f"{p} reaching its preferred observation of {m.name}")
    if model.horizon is not None and rewards:
        horizon = model.horizon
        for p, reward in rewards.items():
            text = f'<<{p}>> R{{"{reward}"}}max=? [ C<={horizon} ]'
            if not single_initial:
                text = f'filter(printall, {text}, "init")'
            items.append(
                {"text": text, "kind": "reward", "coalition": [p], "strategy": False,
                 "note": f"the expected preference {p} can guarantee over {horizon} steps"}
            )  # fmt: skip
        if len(rewards) > 1 and single_initial:
            sums = " + ".join(f'R{{"{r}"}}[C<={horizon}]' for r in rewards.values())
            coalitions = list(rewards)
            items.append(
                {"text": f"<<{':'.join(coalitions)}>>max=? ({sums})", "kind": "equilibrium",
                 "coalition": coalitions, "strategy": False,
                 "note": "social welfare of a Nash equilibrium of the players' preferences"}
            )  # fmt: skip
    return items


def read_header(text: str) -> dict[str, Any] | None:
    for line in text.splitlines()[:20]:
        if line.startswith(MAP_PREFIX):
            try:
                data = json.loads(line[len(MAP_PREFIX) :])
            except ValueError:
                return None
            return data if isinstance(data, dict) and data.get("schema") == MAP_SCHEMA else None
    return None


# ------------------------------------------------------------------ connector
class PrismGamesExportConnector(common.ToolCheckedConnector):
    """Export a concurrent stochastic game; validate and solve it with PRISM-games."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        p = common.params(opts)
        level = self.claimed_level("export")
        model = common.model_for(self.id, "export", cir, p, level)
        if isinstance(model, OperationResult):
            return model
        try:
            goals = parse_goals(model, p.get("goal"))
            out = build(
                model,
                goals=goals,
                max_joint=int(p.get("max_joint", DEFAULT_MAX_JOINT)),
                describe={"connector": self.id, "version": self.manifest.version},
                agent_view=agents_of(cir),
            )
        except GoalError as exc:
            return OperationResult.failed(
                "export", self.id, str(exc), [error("GC-PRISMGAMES-001", str(exc))]
            )
        except GameError as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        except ExactError as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        loss = LossReport(self.id, "export", level, out.loss)
        dropped = common.not_in_view(cir, common.model_nodes(model))
        if dropped is not None:
            loss.add(dropped)
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact(MODEL_FILE, MODEL_MEDIA_TYPE, out.text),
                Artifact("model.props", PROPS_MEDIA_TYPE, out.props),
            ],
            data={
                "prismgames": {
                    "players": [
                        {"name": x.name, "group": x.group, "actions": list(x.labels)}
                        for x in out.players
                    ],
                    "properties": [item["text"] for item in out.properties],
                    **model.summary(),
                }
            },
        )
        if p.get("check"):
            checked = self.validate_target(result.artifacts[0])
            result.tools.extend(t for t in checked.tools if t not in result.tools)
            result.diagnostics.extend(checked.diagnostics)
            result.data["validation"] = {"outcome": checked.outcome.value, **checked.data}
            if checked.outcome is Outcome.UNAVAILABLE:
                result.diagnostics.append(
                    warning("GC-PRISMGAMES-010", f"not checked: {'; '.join(checked.reasons)}")
                )
            elif not checked.outcome.succeeded:
                result.outcome = checked.outcome
                result.reasons.extend(checked.reasons)
            elif checked.data.get("annotations"):
                graph = cir.copy()
                result.diagnostics.extend(
                    attach(graph, AnnotationSet.from_dict(checked.data["annotations"]))
                )
                if graph.annotations:
                    result.cir = graph
        return result.settle()

    # --------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        text = common.artifact_text(artifact, "validate_target", self.id)
        if isinstance(text, OperationResult):
            return text
        header = read_header(text)
        if header is None:
            return OperationResult.failed(
                "validate_target",
                self.id,
                f"{artifact.name} has no {self.id} map: validate games this connector exported",
            )
        try:
            model = ExactModel.from_dict(header["model"])
            players = [
                Player(str(x["name"]), str(x["group"]), str(x["node"]), tuple(x["labels"]))
                for x in header["players"]
            ]
            variables = [str(v) for v in header["variables"]]
        except (KeyError, TypeError, ValueError) as exc:
            return OperationResult.failed(
                "validate_target", self.id, f"unreadable gnn-connector map: {exc}"
            )
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        build_run = tools.run(
            TOOL,
            [MODEL_FILE, "-exportmodel", "model.tra,sta"],
            inputs={MODEL_FILE: artifact.data},
            outputs=["model.tra", "model.sta"],
        )
        common.record_tool(result, build_run, "build")
        if build_run.outcome is not Outcome.OK:
            return common.did_not_run(result, build_run, "GC-PRISMGAMES-003")
        _, errors = parse_results(build_run.stdout)
        if build_run.exit_code != 0 or errors or "model.tra" not in build_run.files:
            reason = "; ".join(errors) or f"PRISM-games exited {build_run.exit_code}"
            result.diagnostics.append(error("GC-PRISMGAMES-002", f"not built: {reason}"))
            result.outcome = Outcome.FAILED
            result.reasons.append(f"PRISM-games rejected the game: {reason}")
            return result
        try:
            names, states = parse_states(build_run.files["model.sta"].decode("utf-8"))
            matrix = parse_transitions(build_run.files["model.tra"].decode("utf-8"))
        except (PrismOutputError, UnicodeDecodeError) as exc:
            return OperationResult.failed("validate_target", self.id, f"PRISM-games output: {exc}")
        comparison = compare(model, players, variables, names, states, matrix.rows)
        result.data["build"] = {"states": len(states), "variables": names}
        result.data["comparison"] = comparison
        if not comparison["equal"]:
            result.outcome = Outcome.FAILED
            result.reasons.append(
                "PRISM-games' transitions differ from the product of B "
                f"({len(comparison['mismatches'])} mismatch(es) shown)"
            )
            result.diagnostics.append(
                error("GC-PRISMGAMES-004", f"transitions differ: {comparison['mismatches'][0]}")
            )
            return result
        items = [dict(x) for x in header.get("properties") or []]
        if items:
            self._check(artifact, model, players, variables, names, header, items, result)
        return result.settle()

    def _check(
        self,
        artifact: Artifact,
        model: ExactModel,
        players: Sequence[Player],
        variables: Sequence[str],
        names: Sequence[str],
        header: Mapping[str, Any],
        items: Sequence[dict[str, Any]],
        result: OperationResult,
    ) -> None:
        props = ("\n".join(f"{item['text']};" for item in items) + "\n").encode()
        run = tools.run(
            TOOL, [MODEL_FILE, CHECK_FILE], inputs={MODEL_FILE: artifact.data, CHECK_FILE: props}
        )
        common.record_tool(result, run, "check")
        if run.outcome is not Outcome.OK:
            result.diagnostics.append(
                warning("GC-PRISMGAMES-007", f"properties not checked: {run.problem()}")
            )
            return
        found, errors = parse_results(run.stdout)
        for message in errors:
            result.diagnostics.append(warning("GC-PRISMGAMES-005", f"PRISM-games: {message}"))
        coalitions = coalition_results(run.stdout)
        version = tools.identity(TOOL, run.location).get("version") if run.location else None
        source = {
            "tool": "PRISM-games",
            "version": version,
            "connector": self.id,
            "artifact_hash": artifact.hash,
        }
        annotations = AnnotationSet(str(header.get("graph_id") or ""))
        rows = []
        position = [names.index(v) for v in variables] if set(variables) <= set(names) else []
        for index, (item, res) in enumerate(zip(items, found, strict=False)):
            row = {**res.to_dict(), "property": item["text"], "kind": item["kind"]}
            if item["kind"] == "equilibrium" and index in coalitions:
                row["coalition_values"] = dict(
                    zip(item["coalition"], coalitions[index], strict=False)
                )
            rows.append(row)
            if res.error is not None:
                result.diagnostics.append(
                    warning("GC-PRISMGAMES-006", f"PRISM-games could not check: {res.error}")
                )
                continue
            entries = _value_entries(model, res, position, header)
            if entries:
                annotations.add(
                    {
                        "id": f"prismgames.p{index}",
                        "kind": "value",
                        "source": source,
                        "property": item["text"],
                        "entries": entries,
                        "note": item.get("note", ""),
                    }
                )
        strategy_runs = [i for i, item in enumerate(items) if item.get("strategy")]
        for index in strategy_runs[:MAX_STRATEGIES]:
            strategy = self._strategy(artifact, model, players, variables, names, items, index)
            if isinstance(strategy, str):
                result.diagnostics.append(warning("GC-PRISMGAMES-008", strategy))
            elif strategy is not None:
                annotations.add({**strategy, "source": source})
        result.data["results"] = rows
        if annotations.annotations:
            result.data["annotations"] = annotations.to_dict()

    def _strategy(
        self,
        artifact: Artifact,
        model: ExactModel,
        players: Sequence[Player],
        variables: Sequence[str],
        names: Sequence[str],
        items: Sequence[dict[str, Any]],
        index: int,
    ) -> dict[str, Any] | str | None:
        props = ("\n".join(f"{item['text']};" for item in items) + "\n").encode()
        run = tools.run(
            TOOL,
            [MODEL_FILE, CHECK_FILE, "-prop", str(index + 1), "-exportstrat", STRATEGY_FILE],
            inputs={MODEL_FILE: artifact.data, CHECK_FILE: props},
            outputs=[STRATEGY_FILE],
        )
        if run.outcome is not Outcome.OK or STRATEGY_FILE not in run.files:
            return f"no strategy for {items[index]['text']}: {run.problem() or 'none exported'}"
        try:
            dot = run.files[STRATEGY_FILE].decode("utf-8")
        except UnicodeDecodeError:
            return "the strategy file is not UTF-8"
        entries = strategy_entries(dot, model, players, variables, names, items[index]["coalition"])
        if not entries:
            return None
        return {
            "id": f"prismgames.strategy.p{index}",
            "kind": "strategy",
            "property": items[index]["text"],
            "entries": entries,
            "note": "PRISM-games' optimal strategy of the coalition "
            + ",".join(items[index]["coalition"]),
        }


# ------------------------------------------------------------------ output
def coalition_results(stdout: str) -> dict[int, list[float]]:
    """``Coalition results (initial state): (a,b)`` per property index."""
    out: dict[int, list[float]] = {}
    index = -1
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Model checking: "):
            index += 1
            continue
        found = _COALITION.match(stripped)
        if found and index >= 0:
            try:
                out[index] = [float(x) for x in found[1].split(",")]
            except ValueError:
                continue
    return out


def expected_rows(
    model: ExactModel, players: Sequence[Player]
) -> dict[tuple[State, str], dict[State, Fraction]]:
    """Every reachable (state, joint action label) row: the exact product of ``B``."""
    rows: dict[tuple[State, str], dict[State, Fraction]] = {}
    for state in model.reachable():
        for action in model.actions():
            label = ",".join(p.labels[d] for p, d in zip(players, action, strict=True))
            rows[(state, f"[{label}]")] = model.transition(state, action)
    return rows


def compare(
    model: ExactModel,
    players: Sequence[Player],
    variables: Sequence[str],
    names: Sequence[str],
    states: Mapping[int, tuple[int, ...]],
    rows: Mapping[tuple[int, str | None], Mapping[int, Fraction]],
) -> dict[str, Any]:
    missing = [v for v in variables if v not in names]
    if missing:
        return {"equal": False, "rows": 0, "mismatches": [f"PRISM-games has no variable {missing}"]}
    position = [names.index(v) for v in variables]

    def mine(index: int) -> State:
        return tuple(states[index][i] for i in position)

    found: dict[tuple[State, str], dict[State, Fraction]] = {}
    for (src, label), row in rows.items():
        key = (mine(src), str(label))
        target = found.setdefault(key, {})
        for dst, p in row.items():
            target[mine(dst)] = target.get(mine(dst), Fraction(0)) + p
    want = expected_rows(model, players)
    mismatches = []
    for key in sorted(set(want) | set(found), key=repr):
        a, b = want.get(key), found.get(key)
        if a is None or b is None:
            mismatches.append(
                f"state {key[0]} action {key[1]}: {'missing' if b is None else 'extra'}"
            )
            continue
        if any(
            abs(a.get(s, Fraction(0)) - b.get(s, Fraction(0))) > TOLERANCE for s in set(a) | set(b)
        ):
            mismatches.append(f"state {key[0]} action {key[1]}: expected {a}, PRISM-games {b}")
    return {
        "equal": not mismatches,
        "rows": len(want),
        "states": len({k[0] for k in want}),
        "mismatches": mismatches[:MAX_MISMATCHES],
    }


def _value_entries(
    model: ExactModel, res: Any, position: Sequence[int], header: Mapping[str, Any]
) -> list[dict[str, Any]]:
    entries = []
    for values, value in sorted(res.states.items()):
        if position and len(values) >= len(position):
            state = tuple(values[i] for i in position)
            entries.append({"state": model.state_assignment(state), "value": value})
    initial = header.get("initial_state")
    if not entries and res.value is not None and initial is not None:
        entries.append({"state": model.state_assignment(tuple(initial)), "value": res.value})
    return entries


def strategy_entries(
    dot: str,
    model: ExactModel,
    players: Sequence[Player],
    variables: Sequence[str],
    names: Sequence[str],
    coalition: Sequence[str],
) -> list[dict[str, Any]]:
    """The coalition's action distribution per state, from PRISM-games' ``.dot`` strategy.

    Each edge label is ``i:p: [a][b]--[c]``: the coalition's actions (one bracket per
    member, possibly joint labels ``[a,b]``), the probability ``p`` the coalition
    plays them and, after ``--``, the opponents' actions; one edge per opponent
    action, so the coalition's distribution is read once per distinct action.
    """
    if not set(variables) <= set(names):
        return []
    position = [names.index(v) for v in variables]
    member = [p for p in players if p.name in coalition]
    by_label = {label: (p, v) for p in member for v, label in enumerate(p.labels)}
    state_of: dict[str, State] = {}
    chosen: dict[str, dict[tuple[int, ...], float]] = {}
    for line in dot.splitlines()[:2_000_000]:
        line = line.strip()
        node = _DOT_NODE.match(line)
        if node:
            try:
                values = tuple(int(v) for v in node[2].split(","))
            except ValueError:
                continue
            if len(values) == len(names):
                state_of[node[1]] = tuple(values[i] for i in position)
            continue
        edge = _DOT_EDGE.match(line)
        if not edge:
            continue
        try:
            p = float(edge[2])
        except ValueError:
            continue
        labels = [x for part in re.findall(r"\[([^\]]*)\]", edge[3]) for x in part.split(",")]
        digits: dict[str, int] = {}
        for label in labels:
            if label in by_label:
                owner_, value = by_label[label]
                digits[owner_.name] = value
        if len(digits) != len(member):
            continue
        key = tuple(digits[x.name] for x in member)
        chosen.setdefault(edge[1], {})[key] = p
    entries = []
    for node_id, distribution in sorted(chosen.items(), key=lambda kv: int(kv[0])):
        state = state_of.get(node_id)
        total = sum(distribution.values())
        if state is None or abs(total - 1.0) > 1e-6:
            continue
        actions = [
            {
                "action": [{"node": x.node, "value": d} for x, d in zip(member, key, strict=True)],
                "probability": min(1.0, max(0.0, q / total)),
            }
            for key, q in sorted(distribution.items())
            if q > 0
        ]
        entries.append({"state": model.state_assignment(state), "actions": actions})
    return entries
