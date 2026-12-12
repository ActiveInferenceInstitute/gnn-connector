"""``gambit.efg``: Gambit extensive-form games (.efg) for multi-agent CIR (#53).

Audited against Gambit EFG 2 format (``docs/audits/gambit.efg.md``). Uses the
multi-agent CIR convention (:mod:`gnn_connector.cir.agents`, #144):

* ``Agent`` nodes (ordered by ``metadata.agents.order``, fallback to control
  groups when none are declared) become players;
* ``D``, ``A`` and ``B`` become exact-rational chance nodes (``c``);
* each agent's ``controls`` action variables and ``observes`` modalities define
  personal decision nodes (``p``) grouped into information sets encoding both
  imperfect observation and simultaneous/sequential move order;
* each agent's ``prefers`` edges to ``C`` distributions accumulate terminal
  rational payoffs (``t``).

Pure-strategy Nash equilibria are computed directly over bounded trees and
attached as validated ``strategy`` annotations when ``solve=true``. No external
Gambit binary is pinned here, so ``validate_target`` checks EFG 2 structure,
exact chance sums, information-set consistency, and payoff arity, and reports
``gambit_cli`` as ``unavailable``.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.agents import AgentSpec, agents_of, assign_agents, validate_agents
from gnn_connector.cir.annotations import AnnotationSet, attach, validate_annotations
from gnn_connector.cir.factor import FactoredModel, FactorError, factored_model
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, Span, error, info
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/x-gambit-efg"
DEFAULT_MAX_NODES = 4096
MAX_IMPORT_BYTES = 16 * 1024 * 1024
MAX_IMPORT_NODES = 100_000
MAX_IMPORT_DEPTH = 256
MAX_SOLVE_PROFILES = 4096
MAX_DENOMINATOR = 1_000_000
_SAFE_SLUG = re.compile(r"[^A-Za-z0-9_]+")


class _NodeCapError(ValueError):
    """Raised when unrolling exceeds ``max_nodes``."""


class _ParseError(ValueError):
    """Raised on EFG 2 syntax or structural errors."""

    def __init__(self, code: str, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.line = line


# ------------------------------------------------------------------ game IR
@dataclass(frozen=True)
class ChanceNode:
    label: str
    infoset_id: int
    infoset_label: str
    actions: tuple[str, ...]
    probabilities: tuple[Fraction, ...]
    children: tuple[GameNode, ...]


@dataclass(frozen=True)
class PlayerNode:
    label: str
    player: int  # 1-based player index
    infoset_id: int  # 1-based per player
    infoset_label: str
    actions: tuple[str, ...]
    children: tuple[GameNode, ...]


@dataclass(frozen=True)
class TerminalNode:
    label: str
    outcome_id: int
    outcome_label: str
    payoffs: tuple[Fraction, ...]


GameNode = ChanceNode | PlayerNode | TerminalNode


@dataclass(frozen=True)
class EFGGame:
    title: str
    players: tuple[str, ...]
    root: GameNode
    comment: str = ""
    number_format: str = "R"

    def stats(self) -> dict[str, int]:
        counts = {"chance": 0, "player": 0, "terminal": 0, "total": 0}
        infosets: set[tuple[int, int]] = set()
        stack: list[GameNode] = [self.root]
        while stack:
            node = stack.pop()
            counts["total"] += 1
            if isinstance(node, ChanceNode):
                counts["chance"] += 1
                stack.extend(node.children)
            elif isinstance(node, PlayerNode):
                counts["player"] += 1
                infosets.add((node.player, node.infoset_id))
                stack.extend(node.children)
            else:
                counts["terminal"] += 1
        counts["infosets"] = len(infosets)
        return counts


# --------------------------------------------------------------- formatting
def _q(text: str) -> str:
    cleaned = str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{cleaned}"'


def _fmt_frac(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _to_frac(value: float | int | str | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(str(value)).limit_denominator(MAX_DENOMINATOR)


def render_efg(game: EFGGame) -> str:
    """Serialize an :class:`EFGGame` to Gambit EFG 2 R text."""
    players = " ".join(_q(p) for p in game.players)
    header = f"EFG 2 {game.number_format} {_q(game.title)} {{ {players} }}"
    if game.comment:
        header += f" {_q(game.comment)}"
    lines = [header]
    stack: list[GameNode] = [game.root]
    while stack:
        node = stack.pop()
        if isinstance(node, ChanceNode):
            pairs = " ".join(
                f"{_q(act)} {_fmt_frac(prob)}"
                for act, prob in zip(node.actions, node.probabilities, strict=True)
            )
            lines.append(
                f"c {_q(node.label)} {node.infoset_id} {_q(node.infoset_label)} {{ {pairs} }} 0"
            )
            stack.extend(reversed(node.children))
        elif isinstance(node, PlayerNode):
            acts = " ".join(_q(act) for act in node.actions)
            lines.append(
                f"p {_q(node.label)} {node.player} {node.infoset_id} "
                f"{_q(node.infoset_label)} {{ {acts} }} 0"
            )
            stack.extend(reversed(node.children))
        else:
            pays = " ".join(_fmt_frac(p) for p in node.payoffs)
            lines.append(
                f"t {_q(node.label)} {node.outcome_id} {_q(node.outcome_label)} {{ {pays} }}"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ parsing
@dataclass(frozen=True)
class _Tok:
    kind: str  # WORD | STR | LBRACE | RBRACE | NUM
    value: str
    line: int


def _tokenize(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    n = len(text)
    i = 0
    line = 1
    while i < n:
        ch = text[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "{":
            tokens.append(_Tok("LBRACE", "{", line))
            i += 1
            continue
        if ch == "}":
            tokens.append(_Tok("RBRACE", "}", line))
            i += 1
            continue
        if ch == '"':
            start_line = line
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    buf.append("\n" if nxt == "n" else nxt)
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    closed = True
                    break
                if c == "\n":
                    line += 1
                buf.append(c)
                i += 1
            if not closed:
                raise _ParseError("GC-GAMBIT-001", "unterminated string literal", start_line)
            tokens.append(_Tok("STR", "".join(buf), start_line))
            continue
        if ch == ",":
            i += 1
            continue
        start = i
        while i < n and text[i] not in ' \t\r\n{}",':
            i += 1
        word = text[start:i]
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?(?:/\d+)?)", word):
            tokens.append(_Tok("NUM", word, line))
        else:
            tokens.append(_Tok("WORD", word, line))
    return tokens


def _parse_rational(raw: str, line: int) -> Fraction:
    try:
        return Fraction(raw)
    except (ValueError, ZeroDivisionError) as exc:
        raise _ParseError("GC-GAMBIT-001", f"invalid rational {raw!r}", line) from exc


class _EFGParser:
    def __init__(self, tokens: list[_Tok], max_nodes: int = MAX_IMPORT_NODES) -> None:
        self.tokens = tokens
        self.pos = 0
        self.max_nodes = max_nodes
        self.node_count = 0
        self.n_players = 0
        self.infoset_actions: dict[tuple[int, int], tuple[str, ...]] = {}

    def peek(self) -> _Tok | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> _Tok:
        tok = self.peek()
        if tok is None:
            raise _ParseError("GC-GAMBIT-001", "unexpected end of EFG file")
        if expected is not None and tok.kind != expected:
            raise _ParseError(
                "GC-GAMBIT-001", f"expected {expected}, got {tok.kind} ({tok.value!r})", tok.line
            )
        self.pos += 1
        return tok

    def take_int(self) -> int:
        tok = self.take("NUM")
        try:
            return int(tok.value)
        except ValueError as exc:
            raise _ParseError(
                "GC-GAMBIT-001", f"expected integer, got {tok.value!r}", tok.line
            ) from exc

    def parse(self) -> EFGGame:
        magic = self.take("WORD")
        if magic.value != "EFG":
            raise _ParseError("GC-GAMBIT-001", "file must start with 'EFG'", magic.line)
        version = self.take_int()
        if version != 2:
            raise _ParseError("GC-GAMBIT-001", f"unsupported EFG version {version}", magic.line)
        fmt = self.take("WORD")
        if fmt.value not in ("R", "D"):
            raise _ParseError(
                "GC-GAMBIT-001", f"expected EFG number format R or D, got {fmt.value!r}", fmt.line
            )
        title = self.take("STR").value
        self.take("LBRACE")
        players: list[str] = []
        while (tok := self.peek()) is not None and tok.kind != "RBRACE":
            players.append(self.take("STR").value)
        self.take("RBRACE")
        if not players:
            raise _ParseError("GC-GAMBIT-002", "EFG game declares no players", magic.line)
        self.n_players = len(players)
        comment = ""
        if (nxt := self.peek()) is not None and nxt.kind == "STR":
            comment = self.take("STR").value
        root = self._parse_node(depth=0)
        if (extra := self.peek()) is not None:
            raise _ParseError(
                "GC-GAMBIT-001", f"unexpected trailing token {extra.value!r}", extra.line
            )
        return EFGGame(
            title=title,
            players=tuple(players),
            root=root,
            comment=comment,
            number_format=fmt.value,
        )

    def _parse_node(self, depth: int) -> GameNode:
        if depth > MAX_IMPORT_DEPTH:
            raise _ParseError("GC-GAMBIT-001", f"tree depth exceeds cap ({MAX_IMPORT_DEPTH})")
        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise _ParseError("GC-GAMBIT-001", f"node count exceeds cap ({self.max_nodes})")
        kind_tok = self.take("WORD")
        kind = kind_tok.value
        label = self.take("STR").value
        if kind == "c":
            iset_id = self.take_int()
            iset_label = self.take("STR").value
            self.take("LBRACE")
            actions: list[str] = []
            probs: list[Fraction] = []
            while (tok := self.peek()) is not None and tok.kind != "RBRACE":
                act = self.take("STR").value
                ptok = self.take("NUM")
                prob = _parse_rational(ptok.value, ptok.line)
                if prob < 0:
                    raise _ParseError(
                        "GC-GAMBIT-003", f"negative chance probability {prob}", ptok.line
                    )
                actions.append(act)
                probs.append(prob)
            self.take("RBRACE")
            if not actions:
                raise _ParseError("GC-GAMBIT-003", "chance node has no branches", kind_tok.line)
            if sum(probs, Fraction(0)) != Fraction(1):
                raise _ParseError(
                    "GC-GAMBIT-003",
                    f"chance node probabilities sum to {sum(probs, Fraction(0))}, not 1",
                    kind_tok.line,
                )
            _outcome = self.take_int()
            children = tuple(self._parse_node(depth + 1) for _ in actions)
            return ChanceNode(
                label=label,
                infoset_id=iset_id,
                infoset_label=iset_label,
                actions=tuple(actions),
                probabilities=tuple(probs),
                children=children,
            )
        if kind == "p":
            player = self.take_int()
            if not 1 <= player <= self.n_players:
                raise _ParseError(
                    "GC-GAMBIT-002",
                    f"player index {player} outside 1..{self.n_players}",
                    kind_tok.line,
                )
            iset_id = self.take_int()
            iset_label = self.take("STR").value
            self.take("LBRACE")
            actions_p: list[str] = []
            while (tok := self.peek()) is not None and tok.kind != "RBRACE":
                actions_p.append(self.take("STR").value)
            self.take("RBRACE")
            if not actions_p:
                raise _ParseError("GC-GAMBIT-002", "player node has no actions", kind_tok.line)
            key = (player, iset_id)
            acts_tuple = tuple(actions_p)
            prev = self.infoset_actions.get(key)
            if prev is None:
                self.infoset_actions[key] = acts_tuple
            elif len(prev) != len(acts_tuple):
                raise _ParseError(
                    "GC-GAMBIT-002",
                    f"player {player} infoset {iset_id} has inconsistent action counts "
                    f"({len(prev)} vs {len(acts_tuple)})",
                    kind_tok.line,
                )
            _outcome_p = self.take_int()
            children_p = tuple(self._parse_node(depth + 1) for _ in actions_p)
            return PlayerNode(
                label=label,
                player=player,
                infoset_id=iset_id,
                infoset_label=iset_label,
                actions=acts_tuple,
                children=children_p,
            )
        if kind == "t":
            outcome_id = self.take_int()
            outcome_label = self.take("STR").value
            self.take("LBRACE")
            payoffs: list[Fraction] = []
            while (tok := self.peek()) is not None and tok.kind != "RBRACE":
                ptok = self.take("NUM")
                payoffs.append(_parse_rational(ptok.value, ptok.line))
            self.take("RBRACE")
            if len(payoffs) != self.n_players:
                raise _ParseError(
                    "GC-GAMBIT-004",
                    f"terminal outcome has {len(payoffs)} payoffs for {self.n_players} players",
                    kind_tok.line,
                )
            return TerminalNode(
                label=label,
                outcome_id=outcome_id,
                outcome_label=outcome_label,
                payoffs=tuple(payoffs),
            )
        raise _ParseError(
            "GC-GAMBIT-001", f"unknown EFG node type {kind!r} (expected c, p, or t)", kind_tok.line
        )


def parse_efg(text: str, *, max_nodes: int = MAX_IMPORT_NODES) -> EFGGame:
    """Parse EFG 2 text into an :class:`EFGGame`."""
    tokens = _tokenize(text)
    return _EFGParser(tokens, max_nodes=max_nodes).parse()


# -------------------------------------------------------- equilibrium solver
def _collect_infosets(game: EFGGame) -> dict[int, list[tuple[int, tuple[str, ...]]]]:
    """Per 1-based player, sorted list of ``(infoset_id, actions)``."""
    found: dict[int, dict[int, tuple[str, ...]]] = {p: {} for p in range(1, len(game.players) + 1)}
    stack: list[GameNode] = [game.root]
    while stack:
        node = stack.pop()
        if isinstance(node, PlayerNode):
            found[node.player].setdefault(node.infoset_id, node.actions)
            stack.extend(node.children)
        elif isinstance(node, ChanceNode):
            stack.extend(node.children)
    return {p: sorted(isets.items()) for p, isets in found.items()}


def _expected_payoffs(
    node: GameNode,
    profile: Mapping[tuple[int, int], int],
    n_players: int,
) -> tuple[Fraction, ...]:
    if isinstance(node, TerminalNode):
        return node.payoffs
    if isinstance(node, PlayerNode):
        choice = profile[(node.player, node.infoset_id)]
        return _expected_payoffs(node.children[choice], profile, n_players)
    totals = [Fraction(0)] * n_players
    for prob, child in zip(node.probabilities, node.children, strict=True):
        if prob == 0:
            continue
        sub = _expected_payoffs(child, profile, n_players)
        for i in range(n_players):
            totals[i] += prob * sub[i]
    return tuple(totals)


def solve_pure_nash(
    game: EFGGame, *, max_profiles: int = MAX_SOLVE_PROFILES
) -> tuple[list[dict[str, Any]], bool]:
    """Exact pure-strategy Nash equilibria via reduced strategy profile enumeration.

    Returns ``(equilibria, truncated)``. ``truncated`` is True when the profile
    product exceeds ``max_profiles`` and enumeration was skipped.
    """
    n_players = len(game.players)
    by_player = _collect_infosets(game)
    player_strategies: list[list[tuple[tuple[tuple[int, int], int], ...]]] = []
    total_profiles = 1
    for p in range(1, n_players + 1):
        isets = by_player[p]
        if not isets:
            player_strategies.append([()])
            continue
        choices_per_iset = [
            [((p, iset_id), idx) for idx in range(len(acts))] for iset_id, acts in isets
        ]
        strats = list(itertools.product(*choices_per_iset))
        total_profiles *= len(strats)
        if total_profiles > max_profiles:
            return [], True
        player_strategies.append(strats)

    # Evaluate every profile once.
    payoff_table: dict[tuple[int, ...], tuple[Fraction, ...]] = {}
    for indices in itertools.product(*(range(len(s)) for s in player_strategies)):
        profile: dict[tuple[int, int], int] = {}
        for p_idx, s_idx in enumerate(indices):
            for key, act_idx in player_strategies[p_idx][s_idx]:
                profile[key] = act_idx
        payoff_table[indices] = _expected_payoffs(game.root, profile, n_players)

    equilibria: list[dict[str, Any]] = []
    for indices, pays in payoff_table.items():
        is_nash = True
        for p_idx in range(n_players):
            my_pay = pays[p_idx]
            for alt_s in range(len(player_strategies[p_idx])):
                if alt_s == indices[p_idx]:
                    continue
                alt_indices = (*indices[:p_idx], alt_s, *indices[p_idx + 1 :])
                if payoff_table[alt_indices][p_idx] > my_pay:
                    is_nash = False
                    break
            if not is_nash:
                break
        if is_nash:
            strategy_map: dict[str, dict[str, str]] = {}
            action_indices: dict[str, list[int]] = {}
            for p_idx, s_idx in enumerate(indices):
                pname = game.players[p_idx]
                iset_map = dict(by_player[p_idx + 1])
                chosen = player_strategies[p_idx][s_idx]
                strategy_map[pname] = {
                    f"infoset:{iset_id}": iset_map[iset_id][act_idx]
                    for (_p, iset_id), act_idx in chosen
                }
                action_indices[pname] = [act_idx for _, act_idx in chosen]
            equilibria.append(
                {
                    "strategies": strategy_map,
                    "action_indices": action_indices,
                    "payoffs": {game.players[i]: _fmt_frac(pays[i]) for i in range(n_players)},
                }
            )
    return equilibria, False


# --------------------------------------------------------------- CIR -> EFG
@dataclass
class _PlayerBinding:
    name: str
    action_nodes: tuple[str, ...]
    action_labels: tuple[tuple[str, ...], ...]
    action_sizes: tuple[int, ...]
    observation_nodes: tuple[str, ...]
    preference_nodes: tuple[str, ...]

    @property
    def joint_actions(self) -> list[tuple[tuple[int, ...], str]]:
        combos = list(itertools.product(*(range(sz) for sz in self.action_sizes)))
        out: list[tuple[tuple[int, ...], str]] = []
        for combo in combos:
            label = "+".join(self.action_labels[i][idx] for i, idx in enumerate(combo))
            out.append((combo, label))
        return out


def _var_labels(node: Node) -> tuple[str, ...]:
    domain = node.get("domain") or {}
    size = int(domain.get("size") or 0)
    raw = domain.get("labels")
    if isinstance(raw, list) and len(raw) == size:
        return tuple(str(x) for x in raw)
    name = str(node.get("name") or node.id)
    return tuple(f"{name}_{i}" for i in range(size))


def _resolve_players(
    cir: CIRGraph, loss: LossReport
) -> tuple[list[_PlayerBinding], str, list[Diagnostic]]:
    """Extract ordered player bindings from ``cir.agents`` or fallback to control groups."""
    diags = validate_agents(cir)
    if diags:
        return [], "simultaneous", diags

    view = agents_of(cir)
    bindings: list[_PlayerBinding] = []
    if view.has_declared_agents:
        for spec in view.agents:
            if not spec.actions:
                continue
            bindings.append(_binding_from_spec(cir, spec))
        if view.unowned_preferences:
            loss.add(
                LossItem(
                    "LOSS-GAMBIT-UNOWNED-C",
                    LossSeverity.WARN,
                    f"{len(view.unowned_preferences)} C distribution(s) lack an agent prefers "
                    "edge and are dropped",
                )
            )
        return bindings, view.moves, []

    # Fallback: control groups / action variables as implicit players.
    action_vars = sorted(cir.variables(Role.ACTION), key=lambda n: (n.get("order", 0), n.id))
    obs_vars = [n.id for n in cir.variables(Role.OBSERVATION)]
    c_dists = [
        n.id
        for n in cir.distributions()
        if str(n.get("family") or n.get("name") or "").startswith("C")
    ]
    control_sizes: dict[str, tuple[str, ...]] = {}
    try:
        fm = factored_model(cir)
        for grp in fm.controls:
            lbls = (
                tuple(grp.labels)
                if grp.labels
                else tuple(f"{grp.name}_{i}" for i in range(grp.size))
            )
            control_sizes[grp.name] = lbls
    except FactorError:
        pass
    if action_vars:
        loss.add(
            LossItem(
                "LOSS-GAMBIT-IMPLICIT-PLAYERS",
                LossSeverity.INFO,
                f"no declared Agent ownership; {len(action_vars)} action variable(s) mapped as "
                "implicit players",
            )
        )
        for node in action_vars:
            vname = str(node.get("name") or node.id)
            labels = control_sizes.get(vname) or _var_labels(node)
            if not labels:
                continue
            bindings.append(
                _PlayerBinding(
                    name=vname,
                    action_nodes=(node.id,),
                    action_labels=(labels,),
                    action_sizes=(len(labels),),
                    observation_nodes=tuple(obs_vars),
                    preference_nodes=tuple(c_dists),
                )
            )
    return bindings, "simultaneous", []


def _binding_from_spec(cir: CIRGraph, spec: AgentSpec) -> _PlayerBinding:
    action_nodes = tuple(spec.actions)
    action_labels: list[tuple[str, ...]] = []
    action_sizes: list[int] = []
    for nid in action_nodes:
        node = cir.nodes[nid]
        labels = _var_labels(node)
        action_labels.append(labels)
        action_sizes.append(len(labels))
    return _PlayerBinding(
        name=spec.name,
        action_nodes=action_nodes,
        action_labels=tuple(action_labels),
        action_sizes=tuple(action_sizes),
        observation_nodes=tuple(spec.observations),
        preference_nodes=tuple(spec.preferences),
    )


def _pref_vector(cir: CIRGraph, dist_id: str) -> list[Fraction]:
    node = cir.nodes.get(dist_id)
    if node is None:
        return []
    vals = node.get("values")
    if not isinstance(vals, list):
        return []
    flat: list[Fraction] = []
    for item in vals:
        if isinstance(item, list):
            flat.extend(_to_frac(x) for x in item)
        elif isinstance(item, (int, float, str)):
            flat.append(_to_frac(item))
    return flat


class _TreeBuilder:
    def __init__(self, max_nodes: int) -> None:
        self.max_nodes = max_nodes
        self.count = 0
        self.chance_id = 0
        self.outcome_id = 0
        self.player_infosets: dict[tuple[int, Any], int] = {}
        self.next_iset: dict[int, int] = {}

    def bump(self) -> None:
        self.count += 1
        if self.count > self.max_nodes:
            raise _NodeCapError(f"unrolled game tree exceeds max_nodes={self.max_nodes}")

    def infoset(self, player: int, key: Any) -> int:
        full_key = (player, key)
        existing = self.player_infosets.get(full_key)
        if existing is not None:
            return existing
        nxt = self.next_iset.get(player, 0) + 1
        self.next_iset[player] = nxt
        self.player_infosets[full_key] = nxt
        return nxt

    def chance(
        self,
        label: str,
        infoset_label: str,
        branches: Sequence[tuple[str, Fraction, GameNode]],
    ) -> GameNode:
        nonzero = [(a, p, ch) for a, p, ch in branches if p > 0]
        if len(nonzero) == 1 and nonzero[0][1] == Fraction(1):
            return nonzero[0][2]
        self.bump()
        self.chance_id += 1
        total = sum((p for _, p, _ in nonzero), Fraction(0))
        probs = tuple(p / total for _, p, _ in nonzero)
        return ChanceNode(
            label=label,
            infoset_id=self.chance_id,
            infoset_label=infoset_label,
            actions=tuple(a for a, _, _ in nonzero),
            probabilities=probs,
            children=tuple(ch for _, _, ch in nonzero),
        )

    def terminal(self, label: str, payoffs: tuple[Fraction, ...]) -> TerminalNode:
        self.bump()
        self.outcome_id += 1
        return TerminalNode(
            label=label,
            outcome_id=self.outcome_id,
            outcome_label=label,
            payoffs=payoffs,
        )


def _unroll_coordination(
    cir: CIRGraph,
    players: list[_PlayerBinding],
    moves: str,
    horizon: int,
    max_nodes: int,
) -> EFGGame:
    """Unroll a multi-agent model without B/A tensors using action-coordination payoffs."""
    builder = _TreeBuilder(max_nodes)
    prefs = [[_pref_vector(cir, cid) for cid in p.preference_nodes] for p in players]

    def step_payoffs(chosen_labels: tuple[str, ...]) -> tuple[Fraction, ...]:
        matched = len(set(chosen_labels)) == 1
        out: list[Fraction] = []
        for p_idx in range(len(players)):
            total = Fraction(0)
            for vec in prefs[p_idx]:
                if len(vec) >= 2:
                    total += vec[0] if matched else vec[1]
                elif len(vec) == 1:
                    total += vec[0] if matched else Fraction(0)
            out.append(total)
        return tuple(out)

    def build_player(
        step: int,
        p_idx: int,
        step_actions: tuple[str, ...],
        own_hist: tuple[tuple[str, ...], ...],
        acc_payoffs: tuple[Fraction, ...],
        path_labels: tuple[str, ...],
    ) -> GameNode:
        if step >= horizon:
            return builder.terminal("_".join(path_labels) or "terminal", acc_payoffs)
        if p_idx >= len(players):
            sp = step_payoffs(step_actions)
            nxt_acc = tuple(a + b for a, b in zip(acc_payoffs, sp, strict=True))
            return build_player(step + 1, 0, (), own_hist, nxt_acc, path_labels)

        player = players[p_idx]
        player_num = p_idx + 1
        visible_step = step_actions if moves == "sequential" else ()
        iset_key = (step, own_hist[p_idx], visible_step)
        iset_id = builder.infoset(player_num, iset_key)
        builder.bump()
        joint = player.joint_actions
        children: list[GameNode] = []
        for _combo, alabel in joint:
            nxt_own = (
                *own_hist[:p_idx],
                (*own_hist[p_idx], alabel),
                *own_hist[p_idx + 1 :],
            )
            children.append(
                build_player(
                    step,
                    p_idx + 1,
                    (*step_actions, alabel),
                    nxt_own,
                    acc_payoffs,
                    (*path_labels, alabel),
                )
            )
        return PlayerNode(
            label="",
            player=player_num,
            infoset_id=iset_id,
            infoset_label=f"{player.name}:t{step}",
            actions=tuple(lbl for _, lbl in joint),
            children=tuple(children),
        )

    init_hist = tuple(() for _ in players)
    init_pay = tuple(Fraction(0) for _ in players)
    root = build_player(0, 0, (), init_hist, init_pay, ())
    title = str(cir.metadata.get("model_name") or "GNN multi-agent game")
    return EFGGame(title=title, players=tuple(p.name for p in players), root=root)


def _unroll_factored(
    cir: CIRGraph,
    model: FactoredModel,
    players: list[_PlayerBinding],
    moves: str,
    horizon: int,
    max_nodes: int,
) -> EFGGame:
    """Unroll a discrete factored model (D, A, B, C) for ``horizon`` steps."""
    builder = _TreeBuilder(max_nodes)
    # Map action node id -> control group index
    control_index: dict[str, int] = {}
    for g_idx, grp in enumerate(model.controls):
        for node in cir.variables(Role.ACTION):
            if str(node.get("name")) == grp.name:
                control_index[node.id] = g_idx
    # Map observation node id -> modality index
    mod_index: dict[str, int] = {}
    for m_idx, mod in enumerate(model.modalities):
        for node in cir.variables(Role.OBSERVATION):
            if str(node.get("name")) == mod.name:
                mod_index[node.id] = m_idx

    # Map C distribution id -> (modality index or None, Fraction vector)
    c_info: dict[str, tuple[int | None, list[Fraction]]] = {}
    for m_idx, mod in enumerate(model.modalities):
        if mod.c is not None:
            for dist in cir.distributions():
                if str(dist.get("family") or "").startswith("C"):
                    vec = _pref_vector(cir, dist.id)
                    if len(vec) == mod.size:
                        c_info.setdefault(dist.id, (m_idx, vec))
    for dist in cir.distributions():
        if str(dist.get("family") or "").startswith("C") and dist.id not in c_info:
            c_info[dist.id] = (None, _pref_vector(cir, dist.id))

    def initial_dist() -> list[tuple[tuple[int, ...], Fraction]]:
        per_factor: list[list[tuple[int, Fraction]]] = []
        for f in model.factors:
            if f.d is None:
                p = Fraction(1, f.size)
                per_factor.append([(i, p) for i in range(f.size)])
            else:
                entries = [(i, _to_frac(f.d[i])) for i in range(f.size) if float(f.d[i]) > 0.0]
                total = sum((pr for _, pr in entries), Fraction(0))
                per_factor.append([(i, pr / total) for i, pr in entries])
        out: list[tuple[tuple[int, ...], Fraction]] = []
        for combo in itertools.product(*per_factor):
            st = tuple(idx for idx, _ in combo)
            prob = Fraction(1)
            for _, pr in combo:
                prob *= pr
            if prob > 0:
                out.append((st, prob))
        return out

    def obs_dist(state: tuple[int, ...]) -> list[tuple[tuple[int, ...], Fraction]]:
        if not model.modalities:
            return [((), Fraction(1))]
        per_mod: list[list[tuple[int, Fraction]]] = []
        for mod in model.modalities:
            # Index A over parent factors
            factor_pos = {f.name: i for i, f in enumerate(model.factors)}
            parent_vals = [state[factor_pos[name]] for name in mod.depends_on]
            probs: list[tuple[int, Fraction]] = []
            for o_idx in range(mod.size):
                cell: Any = mod.a[o_idx]
                for pv in parent_vals:
                    cell = cell[pv]
                val = _to_frac(float(cell))
                if val > 0:
                    probs.append((o_idx, val))
            if not probs:
                probs = [(0, Fraction(1))]
            total = sum((pr for _, pr in probs), Fraction(0))
            per_mod.append([(o_idx, pr / total) for o_idx, pr in probs])
        out: list[tuple[tuple[int, ...], Fraction]] = []
        for combo in itertools.product(*per_mod):
            obs = tuple(idx for idx, _ in combo)
            prob = Fraction(1)
            for _, pr in combo:
                prob *= pr
            if prob > 0:
                out.append((obs, prob))
        return out

    def next_state_dist(
        state: tuple[int, ...], ctrl_actions: Mapping[int, int]
    ) -> list[tuple[tuple[int, ...], Fraction]]:
        ctrl_names = [g.name for g in model.controls]
        per_factor: list[list[tuple[int, Fraction]]] = []
        for f_idx, f in enumerate(model.factors):
            a_val = 0
            if f.control in ctrl_names:
                g_idx = ctrl_names.index(f.control)
                a_val = ctrl_actions.get(g_idx, 0)
            prev = state[f_idx]
            entries = [
                (nxt, _to_frac(float(f.b[nxt][prev][a_val])))
                for nxt in range(f.size)
                if float(f.b[nxt][prev][a_val]) > 0.0
            ]
            if not entries:
                entries = [(prev, Fraction(1))]
            total = sum((pr for _, pr in entries), Fraction(0))
            per_factor.append([(nxt, pr / total) for nxt, pr in entries])
        out: list[tuple[tuple[int, ...], Fraction]] = []
        for combo in itertools.product(*per_factor):
            nxt_st = tuple(idx for idx, _ in combo)
            prob = Fraction(1)
            for _, pr in combo:
                prob *= pr
            if prob > 0:
                out.append((nxt_st, prob))
        return out

    def obs_payoffs(obs: tuple[int, ...]) -> tuple[Fraction, ...]:
        out: list[Fraction] = []
        for p in players:
            total = Fraction(0)
            for cid in p.preference_nodes:
                m_idx, vec = c_info.get(cid, (None, []))
                if m_idx is not None and m_idx < len(obs) and obs[m_idx] < len(vec):
                    total += vec[obs[m_idx]]
            out.append(total)
        return tuple(out)

    def build_step(
        step: int,
        state: tuple[int, ...],
        obs_hist: tuple[tuple[tuple[int, ...], ...], ...],
        act_hist: tuple[tuple[str, ...], ...],
        acc_pay: tuple[Fraction, ...],
    ) -> GameNode:
        odist = obs_dist(state)
        branches: list[tuple[str, Fraction, GameNode]] = []
        for obs, prob in odist:
            sp = obs_payoffs(obs)
            nxt_pay = tuple(a + b for a, b in zip(acc_pay, sp, strict=True))
            nxt_obs_hist = tuple(
                (
                    *obs_hist[i],
                    tuple(
                        obs[mod_index[nid]]
                        for nid in players[i].observation_nodes
                        if nid in mod_index
                    ),
                )
                for i in range(len(players))
            )
            child = build_players(step, 0, state, obs, nxt_obs_hist, act_hist, {}, (), nxt_pay)
            obs_lbl = "o=" + ",".join(str(x) for x in obs) if obs else "o"
            branches.append((obs_lbl, prob, child))
        return builder.chance(f"obs:t{step}", f"obs:t{step}", branches)

    def build_players(
        step: int,
        p_idx: int,
        state: tuple[int, ...],
        obs: tuple[int, ...],
        obs_hist: tuple[tuple[tuple[int, ...], ...], ...],
        act_hist: tuple[tuple[str, ...], ...],
        ctrl_actions: Mapping[int, int],
        step_act_labels: tuple[str, ...],
        acc_pay: tuple[Fraction, ...],
    ) -> GameNode:
        if p_idx >= len(players):
            if step + 1 >= horizon:
                return builder.terminal(f"t{step}_" + "_".join(step_act_labels), acc_pay)
            sdist = next_state_dist(state, ctrl_actions)
            s_branches: list[tuple[str, Fraction, GameNode]] = []
            for nxt_st, prob in sdist:
                child = build_step(step + 1, nxt_st, obs_hist, act_hist, acc_pay)
                s_branches.append(("s=" + ",".join(str(x) for x in nxt_st), prob, child))
            return builder.chance(f"trans:t{step}", f"trans:t{step}", s_branches)

        player = players[p_idx]
        player_num = p_idx + 1
        visible_step = step_act_labels if moves == "sequential" else ()
        iset_key = (step, obs_hist[p_idx], act_hist[p_idx], visible_step)
        iset_id = builder.infoset(player_num, iset_key)
        builder.bump()
        joint = player.joint_actions
        children: list[GameNode] = []
        for combo, alabel in joint:
            nxt_ctrl = dict(ctrl_actions)
            for nid, a_val in zip(player.action_nodes, combo, strict=True):
                if nid in control_index:
                    nxt_ctrl[control_index[nid]] = a_val
            nxt_act_hist = (
                *act_hist[:p_idx],
                (*act_hist[p_idx], alabel),
                *act_hist[p_idx + 1 :],
            )
            children.append(
                build_players(
                    step,
                    p_idx + 1,
                    state,
                    obs,
                    obs_hist,
                    nxt_act_hist,
                    nxt_ctrl,
                    (*step_act_labels, alabel),
                    acc_pay,
                )
            )
        return PlayerNode(
            label="",
            player=player_num,
            infoset_id=iset_id,
            infoset_label=f"{player.name}:t{step}",
            actions=tuple(lbl for _, lbl in joint),
            children=tuple(children),
        )

    init_obs_hist = tuple(() for _ in players)
    init_act_hist = tuple(() for _ in players)
    init_pay = tuple(Fraction(0) for _ in players)
    init_branches = [
        (
            "s0=" + ",".join(str(x) for x in st),
            prob,
            build_step(0, st, init_obs_hist, init_act_hist, init_pay),
        )
        for st, prob in initial_dist()
    ]
    root = builder.chance("init", "D", init_branches)
    title = str(cir.metadata.get("model_name") or "GNN game")
    return EFGGame(title=title, players=tuple(p.name for p in players), root=root)


# --------------------------------------------------------------- EFG -> CIR
def _slug(text: str, index: int, used: set[str]) -> str:
    base = _SAFE_SLUG.sub("_", text).strip("_").lower() or f"p{index}"
    if not base[0].isalpha():
        base = f"p_{base}"
    cand = base
    n = 1
    while cand in used:
        n += 1
        cand = f"{base}_{n}"
    used.add(cand)
    return cand


def _game_summary(game: EFGGame) -> dict[str, Any]:
    by_player = _collect_infosets(game)
    outcomes: list[dict[str, Any]] = []
    stack: list[GameNode] = [game.root]
    while stack:
        node = stack.pop()
        if isinstance(node, TerminalNode):
            outcomes.append(
                {
                    "id": node.outcome_id,
                    "label": node.outcome_label,
                    "payoffs": [_fmt_frac(p) for p in node.payoffs],
                }
            )
        else:
            stack.extend(reversed(node.children))
    return {
        "players": list(game.players),
        "infosets": {
            game.players[p - 1]: [{"id": iset_id, "actions": list(acts)} for iset_id, acts in isets]
            for p, isets in by_player.items()
        },
        "outcomes": outcomes,
    }


def _efg_to_cir(game: EFGGame, origin: Origin) -> CIRGraph:
    graph = CIRGraph(metadata={"model_name": game.title or "Gambit EFG game"})
    by_player = _collect_infosets(game)
    used: set[str] = set()
    assignments: list[dict[str, Any]] = []
    order = 0

    if isinstance(game.root, ChanceNode):
        n_states = len(game.root.actions)
        graph.add_node(
            Node(
                "v:s",
                NodeKind.VARIABLE,
                origin,
                {
                    "name": "s",
                    "role": Role.HIDDEN_STATE.value,
                    "order": order,
                    "domain": {
                        "type": "categorical",
                        "size": n_states,
                        "labels": list(game.root.actions),
                    },
                },
            )
        )
        order += 1
        graph.add_node(
            Node(
                "d:D",
                NodeKind.DISTRIBUTION,
                origin,
                {
                    "name": "D",
                    "family": "D",
                    "shape": [n_states],
                    "values": [float(p) for p in game.root.probabilities],
                    "normalization": "sum",
                },
            )
        )
        graph.add_edge(Edge("d:D", "v:s", EdgeKind.DEPENDS_ON, origin))

    for p_idx, pname in enumerate(game.players, start=1):
        slug = _slug(pname, p_idx, used)
        all_actions: list[str] = []
        for _, acts in by_player[p_idx]:
            for act in acts:
                if act not in all_actions:
                    all_actions.append(act)
        if not all_actions:
            all_actions = ["noop"]
        act_id = f"v:u_{slug}"
        graph.add_node(
            Node(
                act_id,
                NodeKind.VARIABLE,
                origin,
                {
                    "name": f"u_{slug}",
                    "role": Role.ACTION.value,
                    "order": order,
                    "domain": {
                        "type": "categorical",
                        "size": len(all_actions),
                        "labels": all_actions,
                    },
                },
            )
        )
        order += 1
        assignments.append(
            {
                "name": pname,
                "node_id": f"agent:{slug}",
                "actions": [act_id],
            }
        )

    graph = assign_agents(
        graph,
        assignments,
        origin=origin,
        moves="simultaneous",
        order=list(game.players),
    )
    graph.metadata["gambit"] = _game_summary(game)
    return graph


def _strategy_annotations(
    cir: CIRGraph,
    players: list[_PlayerBinding],
    equilibria: list[dict[str, Any]],
    artifact: Artifact,
) -> tuple[AnnotationSet, list[Diagnostic]]:
    """Build validated ``strategy`` annotations for each computed pure Nash equilibrium."""
    annotations = AnnotationSet.for_graph(cir)
    for eq_idx, eq in enumerate(equilibria):
        action_refs: list[dict[str, Any]] = []
        for p in players:
            chosen_indices = eq["action_indices"].get(p.name) or []
            if not chosen_indices:
                continue
            first_joint_idx = chosen_indices[0]
            joint = p.joint_actions
            if 0 <= first_joint_idx < len(joint):
                combo, _ = joint[first_joint_idx]
                for nid, val in zip(p.action_nodes, combo, strict=True):
                    action_refs.append({"node": nid, "value": int(val)})
        if not action_refs:
            continue
        state_refs = [
            {"node": n.id, "value": 0}
            for n in cir.variables(Role.HIDDEN_STATE)
            if isinstance((n.get("domain") or {}).get("size"), int)
            and int((n.get("domain") or {})["size"]) > 0
        ]
        if not state_refs:
            state_refs = [action_refs[0]]
        annotations.add(
            {
                "id": f"gambit.nash.{eq_idx + 1}",
                "kind": "strategy",
                "source": {
                    "tool": "gambit.efg",
                    "version": "0.1.0",
                    "connector": "gambit.efg",
                    "artifact_hash": artifact.hash,
                },
                "entries": [
                    {
                        "state": state_refs,
                        "actions": [{"action": action_refs, "probability": 1.0}],
                    }
                ],
                "note": f"pure Nash equilibrium payoffs={eq['payoffs']}",
            }
        )
    problems = validate_annotations(cir, annotations)
    return annotations, problems


# --------------------------------------------------------------- connector
class GambitEfgConnector(Connector):
    """Extensive-form game export, import and structural validation (``gambit.efg``)."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        players, detected_moves, diags = _resolve_players(cir, loss)
        if diags:
            return OperationResult.failed("export", self.id, diags[0].message, diags)
        if not players:
            return OperationResult.unsupported(
                "export",
                self.id,
                "gambit.efg needs at least one agent or categorical action variable",
            )

        moves_opt = str(params.get("moves") or "auto")
        moves = detected_moves if moves_opt == "auto" else moves_opt
        max_nodes = int(params.get("max_nodes") or DEFAULT_MAX_NODES)
        raw_horizon = params.get("horizon")
        if raw_horizon is not None:
            horizon = int(raw_horizon)
        else:
            model_t = cir.metadata.get("num_timesteps")
            horizon = min(max(int(model_t), 1), 2) if isinstance(model_t, int) else 1

        try:
            model: FactoredModel | None = factored_model(cir)
        except FactorError:
            model = None

        loss.add(
            LossItem(
                "LOSS-GAMBIT-HORIZON",
                LossSeverity.WARN,
                f"unrolled to finite horizon={horizon}; longer or infinite horizons are truncated",
            )
        )
        loss.add(
            LossItem(
                "LOSS-GAMBIT-PAYOFF",
                LossSeverity.INFO,
                "terminal payoffs accumulate C preferences; epistemic EFE / information gain "
                "terms are dropped",
                recoverable_via="sidecar",
            )
        )

        try:
            if model is not None:
                game = _unroll_factored(cir, model, players, moves, horizon, max_nodes)
            else:
                loss.add(
                    LossItem(
                        "LOSS-GAMBIT-NO-DYNAMICS",
                        LossSeverity.WARN,
                        "model has no factored B/A dynamics; exported with action-coordination "
                        "payoffs from agent C preferences",
                    )
                )
                game = _unroll_coordination(cir, players, moves, horizon, max_nodes)
        except _NodeCapError as exc:
            return OperationResult.refused("export", self.id, [str(exc)])

        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        comment = sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash)
        stamped = EFGGame(
            title=game.title,
            players=game.players,
            root=game.root,
            comment=comment,
            number_format=game.number_format,
        )
        text = render_efg(stamped)
        artifact = Artifact("model.efg", MEDIA_TYPE, text)
        stats = stamped.stats()
        data: dict[str, Any] = {
            "players": list(stamped.players),
            "moves": moves,
            "horizon": horizon,
            "stats": stats,
        }
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[artifact, side],
            data=data,
        )

        if params.get("solve"):
            equilibria, truncated = solve_pure_nash(stamped)
            data["equilibria"] = equilibria
            data["solver_truncated"] = truncated
            if equilibria:
                ann_set, ann_diags = _strategy_annotations(cir, players, equilibria, artifact)
                result.diagnostics.extend(ann_diags)
                if ann_set.annotations and not ann_diags:
                    annotated = cir.copy()
                    attach(annotated, ann_set)
                    result.cir = annotated
                data["annotations"] = ann_set.to_dict()

        return result.settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        if len(src.data) > MAX_IMPORT_BYTES:
            return OperationResult.refused(
                "import",
                self.id,
                [f"input is {len(src.data)} bytes, above the {MAX_IMPORT_BYTES} cap"],
            )
        try:
            text = src.text()
        except InputError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        try:
            game = parse_efg(text)
        except _ParseError as exc:
            span = Span(src.name, exc.line) if exc.line is not None else Span(src.name)
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=span)]
            )

        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        loss.add(
            LossItem(
                "LOSS-GAMBIT-TREE-TO-CIR",
                LossSeverity.INFO,
                "extensive-form game tree summarized into agent action variables and "
                "metadata.gambit (attach sidecar to restore full CIR tensors)",
                recoverable_via="sidecar",
            )
        )
        origin = Origin(self.id, src.hash)
        graph = _efg_to_cir(game, origin)
        head = sidecar.decode_header(game.comment) if game.comment else {}
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir = graph
        result.loss = loss
        result.data.update(
            {
                "players": list(game.players),
                "stats": game.stats(),
            }
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        view = agents_of(graph)
        if view.has_declared_agents:
            players = [a.name for a in view.agents if a.actions]
            actions = {
                a.name: sorted(
                    lbl
                    for nid in a.actions
                    if nid in graph.nodes
                    for lbl in _var_labels(graph.nodes[nid])
                )
                for a in view.agents
                if a.actions
            }
        else:
            ctrl_labels: dict[str, tuple[str, ...]] = {}
            try:
                fm = factored_model(graph)
                for grp in fm.controls:
                    ctrl_labels[grp.name] = (
                        tuple(grp.labels)
                        if grp.labels
                        else tuple(f"{grp.name}_{i}" for i in range(grp.size))
                    )
            except FactorError:
                pass
            avars = sorted(graph.variables(Role.ACTION), key=lambda n: n.id)
            players = [str(n.get("name")) for n in avars]
            actions = {
                str(n.get("name")): sorted(ctrl_labels.get(str(n.get("name"))) or _var_labels(n))
                for n in avars
            }
        return {"players": players, "actions": actions}

    def validate_target(self, artifact: Artifact) -> OperationResult:
        if len(artifact.data) > MAX_IMPORT_BYTES:
            return OperationResult.refused(
                "validate_target",
                self.id,
                [f"artifact is {len(artifact.data)} bytes, above the {MAX_IMPORT_BYTES} cap"],
            )
        try:
            text = artifact.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return OperationResult.failed("validate_target", self.id, f"not UTF-8: {exc}")
        try:
            game = parse_efg(text)
        except _ParseError as exc:
            span = Span(artifact.name, exc.line) if exc.line is not None else Span(artifact.name)
            return OperationResult.failed(
                "validate_target", self.id, str(exc), [error(exc.code, str(exc), span=span)]
            )
        equilibria, truncated = solve_pure_nash(game)
        diagnostics: list[Diagnostic] = [
            info(
                "GC-GAMBIT-010",
                "gambit-enumpure external solver check is unavailable: no pinned Gambit binary",
            )
        ]
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[artifact.ref()],
            data={
                "structure": "ok",
                "players": list(game.players),
                "stats": game.stats(),
                "equilibria": equilibria,
                "solver_truncated": truncated,
                "gambit_cli": {
                    "outcome": "unavailable",
                    "reason": "no pinned gambit-enumpure tool",
                },
            },
        )
        return result.settle()
