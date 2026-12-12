"""``pylabrobot.sim``: PyLabRobot LiquidHandler in Chatterbox simulation only (W3, #85).

Audited against MIT-licensed PyLabRobot ``0.2.2`` (PyPI wheel, the latest
release; ``docs/audits/pylabrobot.sim.md``), whose ``LiquidHandler`` runs over
``LiquidHandlerChatterboxBackend``, a backend that prints each command instead
of driving a robot.

* **Intent algebra (SPEC 24.1):** :class:`PyLabRobotAdapter` lowers ``transfer``
  and ``wait`` (volumes in ``uL`` and durations in ``s`` through
  :mod:`gnn_connector.core.units`). A transfer takes a fresh tip for each
  destination, aspirates, dispenses and discards the tip; its volume must fit
  the tip. ``mix`` is declared unsupported: PyLabRobot's mixing needs the volume
  and repetitions (and a flow rate) the algebra's mix may omit, and it has no
  defaults. ``incubate``, ``measure``, ``branch``, ``loop`` and ``parallel`` are
  declared unsupported too; a wait without a duration fails.
* **Export & lower:** a deterministic async PyLabRobot script on a Hamilton
  STARLet deck definition (``STARLetDeck``): tip racks on a ``TIP_CAR_480_A00``
  carrier at rail 1, plates on ``PLT_CAR_L5AC_A00`` carriers at rails 7, 13 and
  19, all PyLabRobot resource definitions from an audited list. The text is the
  canonical form below, so it re-reads unchanged.
* **Validate target:** :func:`canonical_protocol` reads a protocol with
  :mod:`ast` (never ``exec`` or ``eval``) against the grammar the exporter
  writes and refuses anything else, hardware backends included; an accepted
  protocol is re-emitted from the parsed statements.
* **Dispatch (S2, simulation only):** hardware targets are refused in
  ``admit()`` and ``dispatch()``. The canonical text, never the artifact's own
  bytes, runs in the pinned PyLabRobot (``pylabrobot`` tool, in a lease without
  network) over the Chatterbox backend; the trace artifact is the Chatterbox
  run log, and a protocol PyLabRobot rejects fails with its error.
"""

from __future__ import annotations

import ast
import builtins
import json
import keyword
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.bpl.binding import SECTION
from gnn_connector.connectors.labplan import PlanError, plan_source, split_location
from gnn_connector.connectors.toolscript import run_script
from gnn_connector.core import units
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.hashing import pretty_json, sha256_bytes
from gnn_connector.core.intents import OPS, Adapter, Lowering, Step, check
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

CODE = "GC-PYLABROBOT"
MEDIA_TYPE = "text/x-python"
TRACE_MEDIA_TYPE = "application/json"
TOOL = "pylabrobot"
SCRIPT = "pylabrobot_simulate.py"
PROTOCOL_FILE = "protocol.py"
BACKEND = "LiquidHandlerChatterboxBackend"
HEADER = '"""PyLabRobot protocol written by GNN-Connector pylabrobot.sim (simulation only)."""'
# The deck and carriers (PyLabRobot 0.2.2 resource definitions): one tip carrier with five
# rack sites at rail 1, up to three plate carriers with five plate sites each.
DECK = "STARLetDeck"
TIP_CARRIER = "TIP_CAR_480_A00"
PLATE_CARRIER = "PLT_CAR_L5AC_A00"
CARRIER_SITES = 5
TIP_CARRIER_RAILS = 1
PLATE_CARRIER_RAILS = (7, 13, 19)
MAX_RAILS = 30  # a STARLet deck has rails 0 to 30
TIPS_PER_RACK = 96
# Hamilton 96-tip racks and each tip's maximal volume in uL (``Tip.maximal_volume``).
TIP_RACKS: Mapping[str, float] = {
    "hamilton_96_tiprack_10uL": 15.0,
    "hamilton_96_tiprack_10uL_filter": 10.0,
    "hamilton_96_tiprack_50uL": 65.0,
    "hamilton_96_tiprack_50uL_filter": 60.0,
    "hamilton_96_tiprack_300uL": 400.0,
    "hamilton_96_tiprack_300uL_filter": 360.0,
    "hamilton_96_tiprack_1000uL": 1250.0,
    "hamilton_96_tiprack_1000uL_filter": 1065.0,
}
# Skirted SBS plates that fit a PLT_CAR_L5AC_A00 site.
PLATES = frozenset(
    {
        "biorad_384_wellplate_50uL_Vb",
        "cor_96_wellplate_2mL_Vb",
        "cor_96_wellplate_360uL_Fb",
        "cor_axy_96_wellplate_500uL_Ub",
        "cor_falcon_96_wellplate_275uL_Fb",
        "eppendorf_96_wellplate_500ul_Vb",
    }
)
DEFAULT_TIP_RACK = "hamilton_96_tiprack_300uL"
DEFAULT_PLATE = "cor_96_wellplate_360uL_Fb"
KINDS: Mapping[str, str] = {
    TIP_CARRIER: "tip_carrier",
    PLATE_CARRIER: "plate_carrier",
    **dict.fromkeys(TIP_RACKS, "tip_rack"),
    **dict.fromkeys(PLATES, "plate"),
}
HOLDS = {"tip_carrier": "tip_rack", "plate_carrier": "plate"}
MAX_BYTES = 256 * 1024
MAX_STATEMENTS = 20_000
MAX_TEXT = 1_024
MAX_METADATA = 32
MAX_NUMBER = 1_000_000.0
MAX_CHANNELS = 96
NO_HARDWARE = (
    "pylabrobot.sim has no hardware backend: dispatch runs "
    "LiquidHandlerChatterboxBackend simulation only; physical robots are refused (SPEC 13.2)"
)
UNSUPPORTED: Mapping[str, str] = {
    "mix": (
        "PyLabRobot 0.2.2 mixes with aspirate/dispense cycles or Mix(volume, repetitions, "
        "flow_rate), which need the volume and repetitions the algebra's mix may omit; "
        "it has no defaults for them"
    ),
    "incubate": (
        "temperature/incubator modules require hardware-specific deck "
        "configuration not in the algebra"
    ),
    "measure": "LiquidHandler does not perform optical plate-reader or balance measurements",
    "branch": "PyLabRobot simulation export lowers straight-line protocols only",
    "loop": "PyLabRobot simulation export lowers straight-line protocols only",
    "parallel": "PyLabRobot LiquidHandler executes protocol steps sequentially",
}

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_WELL = re.compile(r"[A-P](?:[1-9]|1[0-9]|2[0-4])")
_METADATA_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_FIXED_RESOURCE = re.compile(r"tip_carrier|tiprack_[0-9]+|plate_carrier_[0-9]+")
IMPORTS = (
    ("pylabrobot.liquid_handling", ("LiquidHandler",)),
    ("pylabrobot.liquid_handling.backends.chatterbox", (BACKEND,)),
)
# Names a protocol may not bind: the protocol's own, the imports, and Python's builtins.
RESERVED = (
    frozenset({"asyncio", "deck", "lh", "metadata", "run", "LiquidHandler", BACKEND, DECK})
    | frozenset(KINDS)
    | frozenset(dir(builtins))
)


class _Fail(ValueError):
    pass


class ProtocolRejected(ValueError):
    """A protocol :func:`canonical_protocol` does not accept: ``failed`` when it is not
    a protocol (not Python, no ``run``, no metadata), ``refused`` when it steps outside
    the grammar."""

    def __init__(self, code: str, message: str, outcome: Outcome) -> None:
        super().__init__(message)
        self.code = code
        self.outcome = outcome


def _refuse(node: ast.AST | None, message: str) -> ProtocolRejected:
    line = getattr(node, "lineno", None)
    where = f"line {line}: " if line else ""
    return ProtocolRejected(f"{CODE}-003", f"{where}{message}", Outcome.REFUSED)


# --------------------------------------------------------------- protocol model
@dataclass(frozen=True)
class Spot:
    """``resource['A1']``: a well of a plate or a tip spot of a tip rack."""

    resource: str
    well: str

    @property
    def text(self) -> str:
        return f"{self.resource}[{self.well!r}]"


@dataclass(frozen=True)
class Load:
    """``target = factory(name='...')``: a PyLabRobot resource definition."""

    target: str
    factory: str
    name: str

    @property
    def text(self) -> str:
        return f"{self.target} = {self.factory}(name={self.name!r})"


@dataclass(frozen=True)
class Place:
    """``carrier[site] = resource``: a tip rack or plate on a carrier site."""

    carrier: str
    site: int
    resource: str

    @property
    def text(self) -> str:
        return f"{self.carrier}[{self.site}] = {self.resource}"


@dataclass(frozen=True)
class Mount:
    """``deck.assign_child_resource(carrier, rails=N)``."""

    carrier: str
    rails: int

    @property
    def text(self) -> str:
        return f"deck.assign_child_resource({self.carrier}, rails={self.rails})"


@dataclass(frozen=True)
class Command:
    """An awaited liquid-handler command, or ``asyncio.sleep``."""

    method: str  # pick_up_tips, aspirate, dispense, discard_tips, sleep
    spot: Spot | None = None
    volume: float | None = None

    @property
    def text(self) -> str:
        if self.method == "sleep":
            return f"await asyncio.sleep({self.volume!r})"
        if self.method in ("aspirate", "dispense") and self.spot is not None:
            return f"await lh.{self.method}({self.spot.text}, vols=[{self.volume!r}])"
        if self.method == "pick_up_tips" and self.spot is not None:
            return f"await lh.pick_up_tips({self.spot.text})"
        return f"await lh.{self.method}()"


Statement = Load | Place | Mount | Command


@dataclass
class Protocol:
    """A protocol in the grammar; :attr:`text` is its canonical form."""

    metadata: list[tuple[str, str]]
    num_channels: int | None = None
    statements: list[Statement] = field(default_factory=list)

    @property
    def factories(self) -> list[str]:
        used = {s.factory for s in self.statements if isinstance(s, Load)}
        return sorted(used | {DECK})

    @property
    def commands(self) -> int:
        return sum(isinstance(s, Command) for s in self.statements)

    @property
    def text(self) -> str:
        backend = f"{BACKEND}(num_channels={self.num_channels})" if self.num_channels else ""
        lines = [
            HEADER,
            "",
            "import asyncio",
            "",
            *(f"from {module} import {', '.join(names)}" for module, names in IMPORTS),
            f"from pylabrobot.resources import {', '.join(self.factories)}",
            "",
            f"metadata = {{{', '.join(f'{k!r}: {v!r}' for k, v in self.metadata)}}}",
            "",
            "",
            "async def run() -> None:",
            f"    deck = {DECK}()",
            f"    lh = LiquidHandler(backend={backend or f'{BACKEND}()'}, deck=deck)",
            "    await lh.setup()",
            *(f"    {s.text}" for s in self.statements),
            "    await lh.stop()",
            "",
            "",
            'if __name__ == "__main__":',
            "    asyncio.run(run())",
        ]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the grammar
def _string(node: ast.AST, what: str, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise _refuse(node, f"{what} must be a string literal")
    if len(node.value) > MAX_TEXT or (pattern is not None and not pattern.fullmatch(node.value)):
        raise _refuse(node, f"{what} {node.value[:64]!r} is not accepted")
    return node.value


def _number(node: ast.AST, what: str) -> float:
    value: Any = node.value if isinstance(node, ast.Constant) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _refuse(node, f"{what} must be a number literal")
    if not math.isfinite(value) or not 0 <= value <= MAX_NUMBER:
        raise _refuse(node, f"{what} {value!r} is out of range")
    return float(value)


def _integer(node: ast.AST, what: str, low: int, high: int) -> int:
    value: Any = node.value if isinstance(node, ast.Constant) else None
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _refuse(node, f"{what} must be a whole number from {low} to {high}")
    return value


def _call(node: ast.AST | None, receiver: str | None = None) -> tuple[str, ast.Call] | None:
    """``name(...)`` (``receiver`` None) or ``receiver.name(...)`` -> (name, call)."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if receiver is None and isinstance(func, ast.Name):
        return func.id, node
    if (
        receiver is not None
        and isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == receiver
    ):
        return func.attr, node
    return None


def _no_unpacking(call: ast.Call) -> bool:
    return not any(isinstance(a, ast.Starred) for a in call.args) and all(
        k.arg is not None for k in call.keywords
    )


class _Reader:
    """Reads ``run``'s statements, tracking what each bound name holds."""

    def __init__(self) -> None:
        self.kinds: dict[str, str] = {}
        self.carriers: dict[str, str] = {}  # resource -> the carrier it is placed on
        self.mounted: set[str] = set()  # carriers on the deck
        self.statements: list[Statement] = []

    def bind(self, node: ast.AST | None) -> str:
        if not isinstance(node, ast.Name):
            raise _refuse(node, "only a plain name can be assigned")
        name = node.id
        if (
            not _NAME.fullmatch(name)
            or name.startswith("__")
            or keyword.iskeyword(name)
            or keyword.issoftkeyword(name)
            or name in RESERVED
        ):
            raise _refuse(node, f"the name {name!r} cannot be bound")
        if name in self.kinds:
            raise _refuse(node, f"{name!r} is bound twice")
        return name

    def holding(self, node: ast.AST | None, kinds: set[str], what: str) -> str:
        if not isinstance(node, ast.Name) or self.kinds.get(node.id) not in kinds:
            raise _refuse(node, f"{what} must be a loaded {' or '.join(sorted(kinds))}")
        return node.id

    def spot(self, node: ast.AST, kind: str, what: str) -> Spot:
        if not isinstance(node, ast.Subscript):
            raise _refuse(node, f"{what} must be loaded_{kind}['A1']")
        resource = self.holding(node.value, {kind}, what)
        # the Chatterbox backend never asks where a resource is, so check it is on the deck
        if self.carriers.get(resource) not in self.mounted:
            raise _refuse(node, f"{resource} is not on a carrier on the deck")
        return Spot(resource, _string(node.slice, "well", _WELL))

    def statement(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Subscript):
                self.statements.append(self.place(stmt, target))
            else:
                self.statements.append(self.load(stmt, target))
            return
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Await):
            self.statements.append(self.command(stmt, stmt.value.value))
            return
        mount = _call(stmt.value if isinstance(stmt, ast.Expr) else None, "deck")
        if mount is not None and mount[0] == "assign_child_resource":
            call = mount[1]
            if len(call.args) != 1 or [k.arg for k in call.keywords] != ["rails"]:
                raise _refuse(stmt, "deck.assign_child_resource takes a carrier and rails=N")
            carrier = self.holding(call.args[0], set(HOLDS), "the mounted resource")
            rails = _integer(call.keywords[0].value, "rails", 0, MAX_RAILS)
            self.mounted.add(carrier)
            self.statements.append(Mount(carrier, rails))
            return
        raise _refuse(stmt, f"{type(stmt).__name__} statements are outside the grammar")

    def load(self, stmt: ast.Assign, target: ast.AST) -> Load:
        found = _call(stmt.value)
        if found is None or found[0] not in KINDS:
            raise _refuse(stmt, "a resource must come from an audited PyLabRobot definition")
        factory, call = found
        if call.args or [k.arg for k in call.keywords] != ["name"]:
            raise _refuse(stmt, f"{factory} takes only name='...'")
        name = self.bind(target)
        load = Load(name, factory, _string(call.keywords[0].value, "resource name"))
        self.kinds[name] = KINDS[factory]
        return load

    def place(self, stmt: ast.Assign, target: ast.Subscript) -> Place:
        carrier = self.holding(target.value, set(HOLDS), "a carrier")
        site = _integer(target.slice, "carrier site", 0, CARRIER_SITES - 1)
        resource = self.holding(stmt.value, {HOLDS[self.kinds[carrier]]}, "the placed resource")
        self.carriers[resource] = carrier
        return Place(carrier, site, resource)

    def command(self, stmt: ast.stmt, value: ast.AST) -> Command:
        sleep = _call(value, "asyncio")
        if sleep is not None and sleep[0] == "sleep":
            call = sleep[1]
            if len(call.args) != 1 or call.keywords:
                raise _refuse(stmt, "asyncio.sleep takes one duration in seconds")
            return Command("sleep", volume=_number(call.args[0], "sleep duration"))
        found = _call(value, "lh")
        if found is None or not _no_unpacking(found[1]):
            raise _refuse(stmt, "an awaited statement must call a method of lh or asyncio.sleep")
        method, call = found
        keywords = [k.arg for k in call.keywords]
        if method == "pick_up_tips" and len(call.args) == 1 and not keywords:
            return Command(method, self.spot(call.args[0], "tip_rack", "a tip spot"))
        if method in ("aspirate", "dispense") and len(call.args) == 1 and keywords == ["vols"]:
            spot = self.spot(call.args[0], "plate", "a well")
            vols = call.keywords[0].value
            if not isinstance(vols, ast.List) or len(vols.elts) != 1:
                raise _refuse(stmt, f"{method} takes vols=[one volume]")
            return Command(method, spot, _number(vols.elts[0], f"{method} volume"))
        if method == "discard_tips" and not call.args and not keywords:
            return Command(method)
        raise _refuse(stmt, f"lh.{method} with these arguments is outside the grammar")


def _assigned(stmt: ast.stmt, name: str) -> tuple[str, ast.Call] | None:
    """``name = callee(...)`` -> (callee, call)."""
    if not isinstance(stmt, ast.Assign) or [getattr(t, "id", None) for t in stmt.targets] != [name]:
        return None
    return _call(stmt.value)


def _preamble(body: list[ast.stmt], node: ast.AST) -> int | None:
    """Check ``deck = STARLetDeck()``, ``lh = LiquidHandler(...)``, ``await lh.setup()``;
    return the Chatterbox channel count, if one is given."""
    if len(body) < 4:
        raise _refuse(node, "run must set up the deck and the liquid handler, then stop it")
    deck, handler, setup = body[:3]
    deck_call = _assigned(deck, "deck")
    if deck_call is None or deck_call[0] != DECK or deck_call[1].args or deck_call[1].keywords:
        raise _refuse(deck, f"run must begin with deck = {DECK}()")
    made = _assigned(handler, "lh")
    if (
        made is None
        or made[0] != "LiquidHandler"
        or made[1].args
        or sorted(k.arg or "" for k in made[1].keywords) != ["backend", "deck"]
    ):
        raise _refuse(handler, f"lh = LiquidHandler(backend={BACKEND}(...), deck=deck) is next")
    kwargs = {k.arg: k.value for k in made[1].keywords}
    if not isinstance(kwargs["deck"], ast.Name) or kwargs["deck"].id != "deck":
        raise _refuse(handler, "the liquid handler's deck must be deck")
    backend = _call(kwargs["backend"])
    if backend is None or backend[0] != BACKEND:
        raise _refuse(handler, f"the only backend is {BACKEND}; hardware backends are refused")
    keywords = [k.arg for k in backend[1].keywords]
    if backend[1].args or keywords not in ([], ["num_channels"]):
        raise _refuse(handler, f"{BACKEND} takes only num_channels=N")
    channels = (
        _integer(backend[1].keywords[0].value, "num_channels", 1, MAX_CHANNELS)
        if keywords
        else None
    )
    started = (
        _call(setup.value.value, "lh")
        if isinstance(setup, ast.Expr) and isinstance(setup.value, ast.Await)
        else None
    )
    if started is None or started[0] != "setup" or started[1].args or started[1].keywords:
        raise _refuse(setup, "await lh.setup() follows the liquid handler")
    last = body[-1]
    stopped = (
        _call(last.value.value, "lh")
        if isinstance(last, ast.Expr) and isinstance(last.value, ast.Await)
        else None
    )
    if stopped is None or stopped[0] != "stop" or stopped[1].args or stopped[1].keywords:
        raise _refuse(last, "run must end with await lh.stop()")
    return channels


def _literal_dict(node: ast.Assign) -> list[tuple[str, str]]:
    value = node.value
    if not isinstance(value, ast.Dict) or len(value.keys) > MAX_METADATA:
        raise _refuse(node, "metadata must be a dictionary literal")
    items: list[tuple[str, str]] = []
    for key, val in zip(value.keys, value.values, strict=True):
        if key is None:
            raise _refuse(node, "dictionary unpacking is outside the grammar")
        name = _string(key, "key", _METADATA_KEY)
        if name in dict(items):
            raise _refuse(key, f"key {name!r} is not accepted twice")
        items.append((name, _string(val, name)))
    return items


def _is_main_guard(node: ast.stmt) -> bool:
    """``if __name__ == "__main__": asyncio.run(run())``."""
    if not isinstance(node, ast.If) or node.orelse or len(node.body) != 1:
        return False
    test = node.test
    guard = (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )
    body = node.body[0]
    started = _call(body.value, "asyncio") if isinstance(body, ast.Expr) else None
    inner = _call(started[1].args[0]) if started and len(started[1].args) == 1 else None
    return bool(
        guard
        and started
        and started[0] == "run"
        and not started[1].keywords
        and inner
        and inner[0] == "run"
        and not inner[1].args
        and not inner[1].keywords
    )


def _check_import(node: ast.stmt, seen: set[str]) -> bool:
    """Accept the protocol's imports, each once; False when ``node`` is not an import."""
    if isinstance(node, ast.Import):
        if [(a.name, a.asname) for a in node.names] != [("asyncio", None)] or "asyncio" in seen:
            raise _refuse(node, "the only plain import is import asyncio")
        seen.add("asyncio")
        return True
    if not isinstance(node, ast.ImportFrom):
        return False
    names = [(a.name, a.asname) for a in node.names]
    module = node.module or ""
    expected = dict(IMPORTS)
    if node.level or module in seen:
        raise _refuse(node, f"from {module} is imported twice or relatively")
    if module in expected and names == [(n, None) for n in expected[module]]:
        seen.add(module)
        return True
    if module == "pylabrobot.resources" and all(
        alias is None and (name in KINDS or name == DECK) for name, alias in names
    ):
        seen.add(module)
        return True
    raise _refuse(
        node, f"from {module} import {', '.join(n for n, _ in names)} is outside the grammar"
    )


def canonical_protocol(data: str | bytes) -> Protocol:
    """Read a protocol in the grammar the exporter writes, or raise :class:`ProtocolRejected`."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if len(raw) > MAX_BYTES:
        raise ProtocolRejected(f"{CODE}-003", f"protocol over {MAX_BYTES} bytes", Outcome.REFUSED)
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        message = f"not a Python protocol: {type(exc).__name__}: {exc}"
        raise ProtocolRejected(f"{CODE}-001", message, Outcome.FAILED) from exc
    body = list(tree.body)
    runs = [n for n in body if isinstance(n, ast.AsyncFunctionDef) and n.name == "run"]
    named = {
        t.id
        for n in body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    if not runs or "metadata" not in named:
        raise ProtocolRejected(
            f"{CODE}-002",
            "a PyLabRobot protocol here needs metadata = {...} and async def run()",
            Outcome.FAILED,
        )
    first = body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        body = body[1:]  # the module docstring
    metadata: list[tuple[str, str]] | None = None
    run: ast.AsyncFunctionDef | None = None
    seen: set[str] = set()
    for node in body:
        if _check_import(node, seen):
            continue
        if (
            isinstance(node, ast.Assign)
            and [getattr(t, "id", None) for t in node.targets] == ["metadata"]
            and metadata is None
        ):
            metadata = _literal_dict(node)
            continue
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "run" and run is None:
            run = node
            continue
        if _is_main_guard(node) and "main" not in seen:
            seen.add("main")
            continue
        raise _refuse(node, f"{type(node).__name__} statements are outside the grammar")
    if metadata is None or run is None:
        raise _refuse(None, "metadata and run are each defined once")
    args = run.args
    if (
        run.decorator_list
        or args.posonlyargs
        or args.args
        or args.vararg
        or args.kwonlyargs
        or args.kwarg
        or not (
            run.returns is None
            or (isinstance(run.returns, ast.Constant) and run.returns.value is None)
        )
    ):
        raise _refuse(run, "run must be async def run() -> None")
    if len(run.body) > MAX_STATEMENTS:
        raise _refuse(run, f"run has more than {MAX_STATEMENTS} statements")
    channels = _preamble(list(run.body), run)
    reader = _Reader()
    for stmt in run.body[3:-1]:
        reader.statement(stmt)
    return Protocol(metadata, channels, reader.statements)


# ------------------------------------------------------------------- lowering
def _py_ident(name: str) -> str:
    cleaned = re.sub(r"\W+", "_", name).strip("_") or "container"
    if cleaned[0].isdigit():
        cleaned = f"c_{cleaned}"
    return cleaned[:56]


def _convert_qty(value: Any, dimension: str, target_unit: str, where: str) -> float:
    if not isinstance(value, Mapping) or "value" not in value or "unit" not in value:
        raise _Fail(f"{where}: expected a quantity {{value, unit}}")
    raw_num = value["value"]
    if isinstance(raw_num, bool) or not isinstance(raw_num, (int, float)):
        raise _Fail(f"{where}: {raw_num!r} is not numeric")
    unit = str(value["unit"])
    try:
        if units.REGISTRY.dimension(unit).name != dimension:
            raise _Fail(f"{where}: {unit!r} is not a {dimension}")
        converted = (
            float(raw_num)
            if unit == target_unit
            else units.REGISTRY.convert(float(raw_num), unit, target_unit).value_out
        )
    except units.UnitError as exc:
        raise _Fail(f"{where}: {exc}") from exc
    converted = round(float(converted), 6)
    if not math.isfinite(converted) or not 0 <= converted <= MAX_NUMBER:
        raise _Fail(f"{where}: {converted} {target_unit} is out of range")
    return converted


def _tip_spot(index: int) -> Spot:
    """Tip ``index`` (0-based), racks filled column by column: A1, B1, ..., H1, A2, ..."""
    rack, position = divmod(index, TIPS_PER_RACK)
    column, row = divmod(position, 8)
    return Spot(f"tiprack_{rack + 1}", f"{'ABCDEFGH'[row]}{column + 1}")


class PyLabRobotAdapter(Adapter):
    """Lowers intent-algebra steps to PyLabRobot ``LiquidHandler`` commands on ``lh``."""

    target = "pylabrobot"
    unsupported: Mapping[str, str] = UNSUPPORTED
    supported = frozenset(op for op in OPS if op not in UNSUPPORTED)

    def __init__(self, tip_rack: str = DEFAULT_TIP_RACK) -> None:
        self.tip_rack = tip_rack
        self.containers: list[str] = []
        self.idents: dict[str, str] = {}
        self.commands: list[Command] = []
        self.tips = 0

    def ident(self, container: str) -> str:
        if container not in self.idents:
            if _FIXED_RESOURCE.fullmatch(container):
                raise _Fail(f"the container name {container!r} is a resource name of the deck")
            base = _py_ident(container)
            candidate, n = base, 1
            while (
                candidate in RESERVED
                or _FIXED_RESOURCE.fullmatch(candidate)
                or keyword.iskeyword(candidate)
                or keyword.issoftkeyword(candidate)
                or candidate.startswith("__")
                or candidate in self.idents.values()
            ):
                n += 1
                candidate = f"{base}_{n}"
            self.idents[container] = candidate
            self.containers.append(container)
        return self.idents[container]

    def well(self, location: Any, where: str) -> Spot:
        container, well = split_location(location)
        if well is None:
            raise _Fail(f"{where}: {location!r} must specify container:well")
        if not _WELL.fullmatch(well):
            raise _Fail(f"{where}: {well!r} is not a well name (A1 to P24)")
        return Spot(self.ident(container), well)

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        try:
            commands = self._commands(step, where)
        except _Fail as exc:
            lowering.diagnostics.append(error("GC-INTENT-003", f"{where}: {exc}"))
            return
        self.commands.extend(commands)
        lowering.statements.extend(c.text for c in commands)

    def _commands(self, step: Step, where: str) -> list[Command]:
        if step.native:
            target, intent = step.origin or ("unknown", "?")
            raise _Fail(f"a {target} native step ({intent}) has no PyLabRobot equivalent")
        get = step.get
        if step.op == "transfer":
            if step.variant is not None:
                raise _Fail(f"transfer variant {step.variant!r} is not lowered to PyLabRobot")
            vol = _convert_qty(get("volume"), "volume", "uL", f"{where}.volume")
            capacity = TIP_RACKS.get(self.tip_rack)
            if capacity is not None and vol > capacity:
                raise _Fail(
                    f"{vol} uL is more than a {self.tip_rack} tip holds ({capacity} uL "
                    "in PyLabRobot 0.2.2); choose a larger tip_rack"
                )
            source = self.well(get("source"), f"{where}.source")
            dests = get("destination")
            commands: list[Command] = []
            for dst in dests if isinstance(dests, list) else [dests]:
                commands += [
                    Command("pick_up_tips", _tip_spot(self.tips)),
                    Command("aspirate", source, vol),
                    Command("dispense", self.well(dst, f"{where}.destination"), vol),
                    Command("discard_tips"),
                ]
                self.tips += 1
            return commands
        if step.op == "wait":
            if get("duration") is None:
                raise _Fail("a wait needs a duration; the plan states none")
            secs = _convert_qty(get("duration"), "time", "s", f"{where}.duration")
            return [Command("sleep", volume=secs)]
        raise _Fail(f"{step.op} is not lowered to PyLabRobot")  # pragma: no cover


def pylabrobot_adapter() -> PyLabRobotAdapter:
    return PyLabRobotAdapter()


def _build_protocol(
    adapter: PyLabRobotAdapter,
    *,
    model_name: str,
    num_channels: int | None,
    labware_map: Mapping[str, Any],
) -> Protocol:
    racks = math.ceil(adapter.tips / TIPS_PER_RACK)
    if racks > CARRIER_SITES:
        raise _Fail(
            f"the plan needs {adapter.tips} tips, more than the {CARRIER_SITES * TIPS_PER_RACK} "
            f"of {CARRIER_SITES} racks on one {TIP_CARRIER}"
        )
    capacity = CARRIER_SITES * len(PLATE_CARRIER_RAILS)
    if len(adapter.containers) > capacity:
        raise _Fail(
            f"{len(adapter.containers)} containers need more than the {capacity} plate sites "
            f"of {len(PLATE_CARRIER_RAILS)} {PLATE_CARRIER} carriers"
        )
    if not isinstance(labware_map, Mapping):
        raise _Fail("labware must map container names to PyLabRobot plate definitions")
    statements: list[Statement] = [Load("tip_carrier", TIP_CARRIER, "tip_carrier")]
    for rack in range(racks):
        name = f"tiprack_{rack + 1}"
        statements += [Load(name, adapter.tip_rack, name), Place("tip_carrier", rack, name)]
    statements.append(Mount("tip_carrier", TIP_CARRIER_RAILS))
    for index, rails in enumerate(PLATE_CARRIER_RAILS):
        chunk = adapter.containers[index * CARRIER_SITES : (index + 1) * CARRIER_SITES]
        if not chunk:
            break
        carrier = f"plate_carrier_{index + 1}"
        statements.append(Load(carrier, PLATE_CARRIER, carrier))
        for site, container in enumerate(chunk):
            plate = labware_map.get(container, DEFAULT_PLATE)
            if plate not in PLATES:
                raise _Fail(f"labware for {container!r} must be one of {', '.join(sorted(PLATES))}")
            ident = adapter.idents[container]
            statements += [Load(ident, plate, container), Place(carrier, site, ident)]
        statements.append(Mount(carrier, rails))
    statements.extend(adapter.commands)
    return Protocol([("protocolName", model_name)], num_channels, statements)


class PyLabRobotSimConnector(Connector):
    """Implements ``export``, ``lower``, ``validate_target``, and S2 simulation ``dispatch``."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing and reading protocols is pure text (S0); only dispatch runs PyLabRobot.
        missing = self.missing_tools() if request.direction == "dispatch" else []
        result = evaluate(self.manifest, request, missing_tools=missing)
        if result.outcome is not Outcome.OK:
            return result
        if request.direction == "dispatch" and not request.target_is_simulation:
            result.outcome = Outcome.REFUSED
            result.reasons.append(NO_HARDWARE)
        result.checks.append(
            {
                "check": "pylabrobot_chatterbox_only",
                "passed": result.outcome is Outcome.OK,
                "detail": "Chatterbox simulation-only liquid-handler guardrail (SPEC 13.2)",
            }
        )
        return result

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            source = plan_source(cir, params)
        except PlanError as exc:
            if exc.diagnostic.code == "GC-INTENT-004":
                return OperationResult.unsupported("export", self.id, exc.diagnostic.message)
            return self._failed([exc.diagnostic])
        problems = [d for d in check(source.plan) if d.severity.value == "error"]
        if problems:
            return self._failed(problems)
        tip_rack = str(params.get("tip_rack") or DEFAULT_TIP_RACK)
        if tip_rack not in TIP_RACKS:
            message = f"tip_rack must be one of {', '.join(sorted(TIP_RACKS))}"
            return self._failed([error(f"{CODE}-004", message)])
        channels = params.get("num_channels")
        if channels is not None and (
            isinstance(channels, bool)
            or not isinstance(channels, int)
            or not 1 <= channels <= MAX_CHANNELS
        ):
            message = f"num_channels must be a whole number from 1 to {MAX_CHANNELS}"
            return self._failed([error(f"{CODE}-004", message)])
        adapter = PyLabRobotAdapter(tip_rack)
        lowering = adapter.lower(source.plan)
        loss = LossReport(self.id, "export", self.claimed_level("export"), list(lowering.loss))
        if not lowering.ok:
            res = self._failed(lowering.diagnostics)
            res.loss = loss
            if not res.reasons:
                res.reasons.append("the plan contains steps PyLabRobot cannot express")
            return res.settle()
        try:
            protocol = _build_protocol(
                adapter,
                model_name=str(cir.metadata.get("model_name") or "GNN policy"),
                num_channels=channels,
                labware_map=params.get("labware") or {},
            )
            script = protocol.text
            canonical_protocol(script)  # the export is in the grammar dispatch accepts
        except _Fail as exc:
            return self._failed([error(f"{CODE}-004", str(exc))])
        except ProtocolRejected as exc:
            return self._failed([error(exc.code, f"export options: {exc}")])
        model_nodes = sorted(
            n.id for n in cir.nodes.values() if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION)
        )
        if model_nodes:
            loss.add(
                LossItem(
                    "LOSS-PYLABROBOT-GENERATIVE-MODEL",
                    LossSeverity.INFO,
                    f"{len(model_nodes)} variable/distribution node(s) stay GNN-side; "
                    "PyLabRobot carries only the lowered liquid-handling protocol",
                    recoverable_via="GNN source",
                )
            )
        name = str(params.get("name") or "protocol")
        artifact = Artifact(f"{name}.pylabrobot.py", MEDIA_TYPE, script)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            diagnostics=list(lowering.diagnostics),
            data={
                "backend": BACKEND,
                "deck": DECK,
                "tip_rack": tip_rack,
                "tips": adapter.tips,
                "statements": len(protocol.statements),
                "containers": list(adapter.containers),
                "adapter": adapter.declared(),
                "steps": source.plan.to_list(),
                **({"num_channels": channels} if channels is not None else {}),
                **({"plan": source.actions} if source.actions is not None else {}),
            },
        ).settle()

    def lower(self, plan: dict[str, Any], opts: Options | None = None) -> OperationResult:
        document: object = plan
        if not isinstance(document, dict):
            return OperationResult.failed("lower", self.id, "plan document must be a JSON object")
        params = dict(opts.params) if opts else {}
        if "steps" in plan:
            params["steps"] = plan["steps"]
            cir = CIRGraph(metadata={"model_name": str(plan.get("model_name") or "GNN plan")})
        elif "plan" in plan or "actions" in plan:
            params["plan"] = plan.get("plan", plan.get("actions"))
            if "cir" in plan:
                cir = CIRGraph.from_dict(plan["cir"])
            elif "binding" in plan:
                b = plan["binding"]
                text = (
                    b
                    if isinstance(b, str)
                    else "\n".join(f"- {k}: {json.dumps(v)}" for k, v in b.items())
                )
                cir = CIRGraph(
                    metadata={
                        "model_name": str(plan.get("model_name") or "GNN plan"),
                        "sections": {SECTION: text},
                    }
                )
            else:
                return OperationResult.failed(
                    "lower", self.id, 'lower needs "steps" or {"plan", "cir"|"binding"}'
                )
        else:
            return OperationResult.failed(
                "lower", self.id, 'lower needs "steps" or {"plan", "cir"|"binding"}'
            )
        result = self.export(cir, Options(opts.profile if opts else None, params))
        result.operation = "lower"
        if not result.outcome.succeeded or not result.artifacts:
            return result
        checked = self.validate_target(result.artifacts[0])
        result.diagnostics.extend(checked.diagnostics)
        result.data["validation"] = {"outcome": checked.outcome.value, **checked.data}
        if not checked.outcome.succeeded:
            result.outcome = checked.outcome
            result.reasons.extend(checked.reasons)
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            protocol = canonical_protocol(artifact.data)
        except ProtocolRejected as exc:
            return OperationResult(
                "validate_target",
                self.id,
                exc.outcome,
                inputs=[artifact.ref()],
                diagnostics=[error(exc.code, str(exc))],
                reasons=[str(exc)],
                data={"valid": False},
            )
        text = protocol.text
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            data={
                "valid": True,
                "backend": BACKEND,
                "deck": DECK,
                "step_count": protocol.commands,
                "canonical": text.encode("utf-8") == artifact.data,
                "canonical_hash": sha256_bytes(text.encode("utf-8")),
            },
        ).settle()

    def dispatch(self, artifact: Artifact, target: str) -> OperationResult:
        if target.split(":", 1)[0] != "simulation":
            return OperationResult.refused("dispatch", self.id, [f"{NO_HARDWARE}; got {target!r}"])
        try:
            protocol = canonical_protocol(artifact.data)
        except ProtocolRejected as exc:
            return OperationResult(
                "dispatch",
                self.id,
                exc.outcome,
                inputs=[artifact.ref()],
                diagnostics=[error(exc.code, str(exc))],
                reasons=[str(exc)],
            )
        text = protocol.text.encode("utf-8")
        run = run_script(TOOL, SCRIPT, [PROTOCOL_FILE], {PROTOCOL_FILE: text})
        if run.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("dispatch", self.id, run.reason or f"{TOOL} missing")
        result = OperationResult("dispatch", self.id, Outcome.OK, inputs=[artifact.ref()])
        result.tools = run.tool
        result.data["target"] = target
        if run.lease is not None:
            result.data["lease"] = run.lease
        if not run.ok or run.payload is None:
            result.outcome = Outcome.REFUSED if run.outcome is Outcome.REFUSED else Outcome.FAILED
            result.reasons.append(
                f"PyLabRobot rejected the protocol: {run.reason}"
                if run.outcome is Outcome.FAILED
                else str(run.reason)
            )
            return result
        runlog = run.payload.get("runlog")
        if not isinstance(runlog, list) or run.payload.get("truncated"):
            result.outcome = Outcome.FAILED
            result.reasons.append("the Chatterbox run log is missing or truncated")
            return result
        simulation = {
            "status": "completed",
            "backend": BACKEND,
            "deck": DECK,
            "commands": protocol.commands,
            "simulated_seconds": run.payload.get("simulated_seconds"),
            "pylabrobot": run.payload.get("pylabrobot"),
        }
        trace_doc = {
            "simulator": f"pylabrobot.{BACKEND}",
            **simulation,
            "target": target,
            "artifact_hash": artifact.hash,
            "protocol_hash": sha256_bytes(text),
            "runlog": runlog,
        }
        stem = Path(artifact.name).stem
        trace = Artifact(f"{stem}.trace.json", TRACE_MEDIA_TYPE, pretty_json(trace_doc))
        result.artifacts.append(trace)
        result.data["simulation"] = simulation
        result.data["receipt"] = {
            "kind": "simulation",
            "backend": BACKEND,
            "artifact_hash": artifact.hash,
            "protocol_hash": trace_doc["protocol_hash"],
            "trace_hash": trace.hash,
            "target": target,
        }
        return result.settle()

    def _failed(self, diagnostics: list[Diagnostic]) -> OperationResult:
        return OperationResult(
            "export",
            self.id,
            Outcome.FAILED,
            diagnostics=list(diagnostics),
            reasons=[d.message for d in diagnostics[:1]],
        )
