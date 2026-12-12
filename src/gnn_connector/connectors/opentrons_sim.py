"""``opentrons.sim``: Opentrons Python Protocol API v2 in simulation only (W3, #84).

Audited against Apache-2.0 ``Opentrons/opentrons`` ``v8.8.2`` (``b909a1b0``),
the latest release whose simulator runs both OT-2 and Flex protocols
(``docs/audits/opentrons.sim.md``).

* **Intent algebra (SPEC 24.1):** :class:`OpentronsAdapter` lowers ``transfer``,
  ``mix`` and ``wait`` (volumes in ``uL`` and durations in ``s`` through
  :mod:`gnn_connector.core.units`); ``incubate``, ``measure``, ``branch``,
  ``loop`` and ``parallel`` are declared unsupported. A mix picks up a tip,
  mixes and drops it; a mix without a volume is left to Opentrons and flagged
  (``LOSS-OPENTRONS-MIX-VOLUME``), and a wait without a duration fails.
* **Export & lower:** a deterministic Protocol API v2 file for an OT-2 or a
  Flex deck from a model's ``BPLBinding`` ``plan`` or direct algebra
  ``steps``; the text is the canonical form below, so it re-reads unchanged.
* **Validate target:** :func:`canonical_protocol` reads a protocol with
  :mod:`ast` (never ``exec`` or ``eval``) against the grammar the exporter
  writes: ``metadata``/``requirements`` literals and a ``run(protocol)`` of
  labware, trash-bin and instrument loads, ``transfer``, ``mix``,
  ``pick_up_tip``, ``drop_tip`` and ``delay`` calls with literal arguments.
  Anything else is refused, and an accepted protocol is re-emitted from the
  parsed statements.
* **Dispatch (S2, simulation only):** hardware targets are refused in
  ``admit()`` and ``dispatch()``. The canonical text, never the artifact's
  own bytes, runs in the pinned Opentrons simulator (``opentrons`` tool, in a
  lease without network); the trace artifact is the simulator's run log, and
  a protocol the simulator rejects fails with its error.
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

CODE = "GC-OPENTRONS"
MEDIA_TYPE = "text/x-python"
TRACE_MEDIA_TYPE = "application/json"
TOOL = "opentrons"
SCRIPT = "opentrons_simulate.py"
PROTOCOL_FILE = "protocol.py"
DEFAULT_API_LEVEL = "2.19"
DEFAULT_ROBOT_TYPE = "OT-2"
DEFAULT_MOUNT = "left"
DEFAULT_LABWARE = "corning_96_wellplate_360ul_flat"
# Per robot: default pipette and tip rack, deck slots in fill order (the OT-2's slot 12 is
# its fixed trash; on a Flex the protocol loads a trash bin, in A3).
ROBOTS: Mapping[str, Mapping[str, Any]] = {
    "OT-2": {
        "pipette": "p300_single_gen2",
        "tip_rack": "opentrons_96_tiprack_300ul",
        "slots": tuple(str(i) for i in range(1, 12)),
        "trash": None,
    },
    "Flex": {
        "pipette": "flex_1channel_1000",
        "tip_rack": "opentrons_flex_96_tiprack_1000ul",
        "slots": ("D1", "D2", "D3", "C1", "C2", "C3", "B1", "B2", "B3", "A1", "A2"),
        "trash": "A3",
    },
}
HEADER = '"""Opentrons protocol written by GNN-Connector opentrons.sim (simulation only)."""'
MAX_BYTES = 256 * 1024
MAX_STATEMENTS = 10_000
MAX_TEXT = 1_024
MAX_METADATA = 32
MAX_NUMBER = 1_000_000.0
NO_HARDWARE = (
    "opentrons.sim has no hardware target: dispatch runs simulation only; "
    "physical Opentrons robots are refused (SPEC 13.2)"
)
UNSUPPORTED: Mapping[str, str] = {
    "incubate": (
        "temperature/incubator modules require hardware-specific "
        "deck configuration not in the algebra"
    ),
    "measure": "Opentrons pipettes do not perform optical absorbance/fluorescence/mass plate reads",
    "branch": "Opentrons simulation export lowers straight-line protocols only",
    "loop": "Opentrons simulation export lowers straight-line protocols only",
    "parallel": "Opentrons ProtocolContext executes steps sequentially",
}

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_LOAD_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,128}")
_WELL = re.compile(r"[A-P](?:[1-9]|1[0-9]|2[0-4])")
_API_LEVEL = re.compile(r"2\.(?:0|[1-9][0-9]?)")
_SLOT = re.compile(r"(?:[1-9]|1[0-2]|[A-D][1-4])")
_METADATA_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
# Names a protocol may not bind: the protocol's own, and Python's builtins.
RESERVED = frozenset({"protocol", "protocol_api", "metadata", "requirements", "run"}) | frozenset(
    dir(builtins)
)
LABWARE_LOADS = frozenset({"load_labware", "load_trash_bin"})


class _Fail(ValueError):
    pass


class ProtocolRejected(ValueError):
    """A protocol :func:`canonical_protocol` does not accept: ``failed`` when it is not
    a protocol (not Python, no ``run``, no API level), ``refused`` when it steps outside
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
class Well:
    labware: str
    well: str


@dataclass(frozen=True)
class Names:
    """A list of bound labware names (``tip_racks=[...]``)."""

    names: tuple[str, ...]


Value = str | int | float | Well | Names


@dataclass(frozen=True)
class Call:
    """One statement of ``run``: ``[target = ]receiver.method(args, kw=value)``."""

    receiver: str
    method: str
    args: tuple[Value, ...] = ()
    kwargs: tuple[tuple[str, Value], ...] = ()
    target: str | None = None


@dataclass
class Protocol:
    """A protocol in the grammar; :attr:`text` is its canonical form."""

    metadata: list[tuple[str, str]]
    requirements: list[tuple[str, str]]
    calls: list[Call] = field(default_factory=list)

    @property
    def api_level(self) -> str:
        return dict(self.metadata).get("apiLevel") or dict(self.requirements)["apiLevel"]

    @property
    def robot_type(self) -> str:
        return dict(self.requirements).get("robotType", DEFAULT_ROBOT_TYPE)

    @property
    def text(self) -> str:
        lines = [
            HEADER,
            "",
            "from opentrons import protocol_api",
            "",
            _dict("metadata", self.metadata),
        ]
        if self.requirements:
            lines.append(_dict("requirements", self.requirements))
        lines += ["", "", "def run(protocol: protocol_api.ProtocolContext) -> None:"]
        lines += [f"    {_statement(call)}" for call in self.calls] or ["    pass"]
        return "\n".join(lines) + "\n"


def _dict(name: str, items: list[tuple[str, str]]) -> str:
    return f"{name} = {{{', '.join(f'{k!r}: {v!r}' for k, v in items)}}}"


def _value(value: Value) -> str:
    if isinstance(value, Well):
        return f"{value.labware}[{value.well!r}]"
    if isinstance(value, Names):
        return f"[{', '.join(value.names)}]"
    return repr(value)


def _statement(call: Call) -> str:
    parts = [_value(v) for v in call.args] + [f"{k}={_value(v)}" for k, v in call.kwargs]
    text = f"{call.receiver}.{call.method}({', '.join(parts)})"
    return f"{call.target} = {text}" if call.target else text


# ---------------------------------------------------------------- the grammar
def _string(node: ast.AST, what: str, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise _refuse(node, f"{what} must be a string literal")
    if len(node.value) > MAX_TEXT or (pattern is not None and not pattern.fullmatch(node.value)):
        raise _refuse(node, f"{what} {node.value[:64]!r} is not accepted")
    return node.value


def _number(node: ast.AST, what: str, *, integer: bool = False) -> int | float:
    value: Any = node.value if isinstance(node, ast.Constant) else None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (integer and not isinstance(value, int))
    ):
        raise _refuse(node, f"{what} must be a {'whole ' if integer else ''}number literal")
    if not math.isfinite(value) or not 0 <= value <= MAX_NUMBER:
        raise _refuse(node, f"{what} {value!r} is out of range")
    return value


def _slot(node: ast.AST) -> str | int:
    value: Any = node.value if isinstance(node, ast.Constant) else None
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 12:
        return value
    return _string(node, "deck slot", _SLOT)


class _Reader:
    """Reads ``run``'s statements, tracking which names are labware and instruments."""

    def __init__(self) -> None:
        self.bound: set[str] = set()
        self.labware: set[str] = set()
        self.instruments: set[str] = set()
        self.calls: list[Call] = []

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
        if name in self.bound:
            raise _refuse(node, f"{name!r} is bound twice")
        self.bound.add(name)
        return name

    def well(self, node: ast.AST) -> Well:
        if (
            not isinstance(node, ast.Subscript)
            or not isinstance(node.value, ast.Name)
            or node.value.id not in self.labware
        ):
            raise _refuse(node, "a location must be loaded_labware['A1']")
        return Well(node.value.id, _string(node.slice, "well", _WELL))

    def statement(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Pass):
            return
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            return  # a docstring
        target: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.Expr):
            value = stmt.value
        else:
            raise _refuse(stmt, f"{type(stmt).__name__} statements are outside the grammar")
        if (
            not isinstance(value, ast.Call)
            or not isinstance(value.func, ast.Attribute)
            or not isinstance(value.func.value, ast.Name)
        ):
            raise _refuse(stmt, "a statement must call a method of protocol or of a pipette")
        receiver, method = value.func.value.id, value.func.attr
        if any(isinstance(a, ast.Starred) for a in value.args) or any(
            k.arg is None for k in value.keywords
        ):
            raise _refuse(stmt, "argument unpacking is outside the grammar")
        kwargs = {k.arg: k.value for k in value.keywords if k.arg is not None}
        if receiver == "protocol":
            call = self.protocol_call(stmt, method, value.args, kwargs, target)
        elif receiver in self.instruments and target is None:
            call = self.pipette_call(stmt, receiver, method, value.args, kwargs)
        else:
            raise _refuse(stmt, f"{receiver}.{method} is outside the grammar")
        self.calls.append(call)

    def protocol_call(
        self,
        stmt: ast.stmt,
        method: str,
        args: list[ast.expr],
        kwargs: dict[str, ast.expr],
        target: ast.AST | None,
    ) -> Call:
        loads = LABWARE_LOADS | {"load_instrument"}
        if (method in loads) != (target is not None):
            raise _refuse(
                stmt, f"protocol.{method} must {'' if method in loads else 'not '}be assigned"
            )
        if method == "load_labware" and len(args) == 2 and set(kwargs) <= {"label"}:
            label = (("label", _string(kwargs["label"], "label")),) if "label" in kwargs else ()
            name = self.bind(target)
            call = Call(
                "protocol",
                method,
                (_string(args[0], "labware load name", _LOAD_NAME), _slot(args[1])),
                label,
                name,
            )
            self.labware.add(name)
            return call
        if method == "load_trash_bin" and len(args) == 1 and not kwargs:
            name = self.bind(target)
            return Call("protocol", method, (_string(args[0], "trash bin slot", _SLOT),), (), name)
        if method == "load_instrument" and len(args) == 2 and set(kwargs) <= {"tip_racks"}:
            racks: tuple[tuple[str, Value], ...] = ()
            if "tip_racks" in kwargs:
                node = kwargs["tip_racks"]
                elements = node.elts if isinstance(node, ast.List) else [node]
                names = [e.id for e in elements if isinstance(e, ast.Name) and e.id in self.labware]
                if not isinstance(node, ast.List) or len(names) != len(elements):
                    raise _refuse(node, "tip_racks must be a list of loaded labware")
                racks = (("tip_racks", Names(tuple(names))),)
            mount = _string(args[1], "mount")
            if mount not in ("left", "right"):
                raise _refuse(args[1], f"mount {mount!r} is not left or right")
            name = self.bind(target)
            call = Call(
                "protocol",
                method,
                (_string(args[0], "instrument load name", _LOAD_NAME), mount),
                racks,
                name,
            )
            self.instruments.add(name)
            return call
        if method == "delay" and not args and kwargs and set(kwargs) <= {"seconds", "minutes"}:
            ordered = tuple(
                (k, _number(kwargs[k], f"delay {k}")) for k in ("seconds", "minutes") if k in kwargs
            )
            return Call("protocol", method, (), ordered)
        raise _refuse(stmt, f"protocol.{method} with these arguments is outside the grammar")

    def pipette_call(
        self,
        stmt: ast.stmt,
        receiver: str,
        method: str,
        args: list[ast.expr],
        kwargs: dict[str, ast.expr],
    ) -> Call:
        if method == "transfer" and len(args) == 3 and not kwargs:
            volume = _number(args[0], "transfer volume")
            return Call(receiver, method, (volume, self.well(args[1]), self.well(args[2])))
        if method in ("pick_up_tip", "drop_tip") and not args and not kwargs:
            return Call(receiver, method)
        if method == "mix" and len(args) <= 3:
            names = ("repetitions", "volume", "location")
            given = dict(zip(names, args, strict=False))
            if set(given) & set(kwargs) or not set(kwargs) <= set(names):
                raise _refuse(stmt, "mix takes repetitions, volume and location once each")
            given.update(kwargs)
            readers = {
                "repetitions": lambda n: _number(n, "mix repetitions", integer=True),
                "volume": lambda n: _number(n, "mix volume"),
                "location": self.well,
            }
            ordered = tuple((k, readers[k](given[k])) for k in names if k in given)
            return Call(receiver, method, (), ordered)
        raise _refuse(stmt, f"{receiver}.{method} with these arguments is outside the grammar")


def _literal_dict(node: ast.Assign, allowed: frozenset[str] | None) -> list[tuple[str, str]]:
    value = node.value
    if not isinstance(value, ast.Dict) or len(value.keys) > MAX_METADATA:
        raise _refuse(node, "metadata and requirements must be dictionary literals")
    items: list[tuple[str, str]] = []
    for key, val in zip(value.keys, value.values, strict=True):
        if key is None:
            raise _refuse(node, "dictionary unpacking is outside the grammar")
        name = _string(key, "key", _METADATA_KEY)
        if (allowed is not None and name not in allowed) or name in dict(items):
            raise _refuse(key, f"key {name!r} is not accepted here")
        items.append((name, _string(val, name)))
    return items


def _is_run(node: ast.stmt) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run"


def _check_run(node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
    args = node.args
    plain = (
        isinstance(node, ast.FunctionDef)
        and not node.decorator_list
        and not args.posonlyargs
        and not args.vararg
        and not args.kwonlyargs
        and not args.kwarg
        and not args.defaults
        and len(args.args) == 1
        and args.args[0].arg == "protocol"
    )
    annotation = args.args[0].annotation if args.args else None
    typed = annotation is None or (
        isinstance(annotation, ast.Attribute)
        and isinstance(annotation.value, ast.Name)
        and annotation.value.id == "protocol_api"
        and annotation.attr == "ProtocolContext"
    )
    returns = node.returns is None or (
        isinstance(node.returns, ast.Constant) and node.returns.value is None
    )
    if not (plain and typed and returns):
        raise _refuse(node, "run must be def run(protocol: protocol_api.ProtocolContext) -> None")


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
    named = {
        t.id
        for n in body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    if not any(_is_run(n) for n in body) or "metadata" not in named:
        raise ProtocolRejected(
            f"{CODE}-002",
            "an Opentrons protocol needs metadata = {...} and def run(protocol)",
            Outcome.FAILED,
        )
    first = body[0] if body else None
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        body = body[1:]  # the module docstring
    metadata: list[tuple[str, str]] | None = None
    requirements: list[tuple[str, str]] = []
    seen: set[str] = set()
    run: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in body:
        if isinstance(node, ast.ImportFrom) and "import" not in seen:
            if (
                node.module != "opentrons"
                or node.level
                or [(a.name, a.asname) for a in node.names] != [("protocol_api", None)]
            ):
                raise _refuse(node, "the only import is from opentrons import protocol_api")
            seen.add("import")
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            name = target.id if isinstance(target, ast.Name) else None
            if name == "metadata" and name not in seen:
                metadata = _literal_dict(node, None)
            elif name == "requirements" and name not in seen:
                requirements = _literal_dict(node, frozenset({"robotType", "apiLevel"}))
            else:
                raise _refuse(
                    node, "only metadata and requirements are assigned at module level, once each"
                )
            seen.add(name)
            continue
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "run"
            and run is None
        ):
            run = node
            continue
        raise _refuse(node, f"{type(node).__name__} statements are outside the grammar")
    if metadata is None or run is None:  # pragma: no cover - both checked before the loop
        raise ProtocolRejected(f"{CODE}-002", "no metadata or run", Outcome.FAILED)
    _check_run(run)
    levels = [v for k, v in [*metadata, *requirements] if k == "apiLevel"]
    if not levels:
        raise ProtocolRejected(f"{CODE}-002", "the protocol declares no apiLevel", Outcome.FAILED)
    if len(levels) > 1 or not _API_LEVEL.fullmatch(levels[0]):
        raise _refuse(run, "apiLevel must be declared once, as 2.N")
    robot = dict(requirements).get("robotType", DEFAULT_ROBOT_TYPE)
    if robot not in ROBOTS:
        raise _refuse(run, f"robotType {robot!r} is not OT-2 or Flex")
    if len(run.body) > MAX_STATEMENTS:
        raise _refuse(run, f"run has more than {MAX_STATEMENTS} statements")
    reader = _Reader()
    for stmt in run.body:
        reader.statement(stmt)
    return Protocol(metadata, requirements, reader.calls)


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


class OpentronsAdapter(Adapter):
    """Lowers intent-algebra steps to Opentrons Protocol API v2 calls on ``pipette``."""

    target = "opentrons"
    unsupported: Mapping[str, str] = UNSUPPORTED
    supported = frozenset(op for op in OPS if op not in UNSUPPORTED)
    taken = frozenset({"pipette", "tiprack_1", "trash"})

    def __init__(self) -> None:
        self.containers: list[str] = []
        self.idents: dict[str, str] = {}
        self.calls: list[Call] = []

    def ident(self, container: str) -> str:
        if container not in self.idents:
            base = _py_ident(container)
            candidate, n = base, 1
            while (
                candidate in RESERVED
                or candidate in self.taken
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

    def well(self, location: Any, where: str) -> Well:
        container, well = split_location(location)
        if well is None:
            raise _Fail(f"{where}: {location!r} must specify container:well")
        if not _WELL.fullmatch(well):
            raise _Fail(f"{where}: {well!r} is not a well name (A1 to P24)")
        return Well(self.ident(container), well)

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        try:
            calls = self._calls(step, where, lowering)
        except _Fail as exc:
            lowering.diagnostics.append(error("GC-INTENT-003", f"{where}: {exc}"))
            return
        self.calls.extend(calls)
        lowering.statements.extend(_statement(c) for c in calls)

    def _calls(self, step: Step, where: str, lowering: Lowering) -> list[Call]:
        if step.native:
            target, intent = step.origin or ("unknown", "?")
            raise _Fail(f"a {target} native step ({intent}) has no Opentrons API v2 equivalent")
        get = step.get
        if step.op == "transfer":
            if step.variant is not None:
                raise _Fail(f"transfer variant {step.variant!r} is not lowered to Opentrons")
            vol = _convert_qty(get("volume"), "volume", "uL", f"{where}.volume")
            source = self.well(get("source"), f"{where}.source")
            dests = get("destination")
            return [
                Call("pipette", "transfer", (vol, source, self.well(dst, f"{where}.destination")))
                for dst in (dests if isinstance(dests, list) else [dests])
            ]
        if step.op == "mix":
            location = self.well(get("target"), f"{where}.target")
            kwargs: list[tuple[str, Value]] = []
            if get("cycles") is not None:  # else Opentrons' default, one repetition
                cycles = get("cycles")
                if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
                    raise _Fail(f"{where}.cycles: {cycles!r} is not a positive whole number")
                kwargs.append(("repetitions", cycles))
            if get("volume") is not None:
                volume = _convert_qty(get("volume"), "volume", "uL", f"{where}.volume")
                kwargs.append(("volume", volume))
            else:
                lowering.loss.append(
                    LossItem(
                        "LOSS-OPENTRONS-MIX-VOLUME",
                        LossSeverity.WARN,
                        f"{where}: the plan states no mix volume, so Opentrons chooses it: "
                        "the tip's available volume, which the 8.8.2 engine takes to be "
                        "0 uL for an empty tip",
                        scope=where,
                    )
                )
            kwargs.append(("location", location))
            return [
                Call("pipette", "pick_up_tip"),
                Call("pipette", "mix", (), tuple(kwargs)),
                Call("pipette", "drop_tip"),
            ]
        if step.op == "wait":
            if get("duration") is None:
                raise _Fail("an Opentrons delay needs a duration; the plan states none")
            secs = _convert_qty(get("duration"), "time", "s", f"{where}.duration")
            return [Call("protocol", "delay", (), (("seconds", secs),))]
        raise _Fail(f"{step.op} is not lowered to Opentrons")  # pragma: no cover


def opentrons_adapter() -> OpentronsAdapter:
    return OpentronsAdapter()


def _build_protocol(
    adapter: OpentronsAdapter,
    *,
    model_name: str,
    api_level: str,
    robot_type: str,
    pipette: str | None,
    mount: str,
    tip_rack: str | None,
    labware_map: Mapping[str, Any],
) -> Protocol:
    robot = ROBOTS[robot_type]
    slots: tuple[str, ...] = robot["slots"]
    if len(adapter.containers) + 1 > len(slots):
        raise _Fail(
            f"{len(adapter.containers)} containers and the tip rack need more than the "
            f"{len(slots)} free slots of the {robot_type} deck"
        )
    calls = [
        Call(
            "protocol",
            "load_labware",
            (tip_rack or robot["tip_rack"], slots[0]),
            target="tiprack_1",
        )
    ]
    if not isinstance(labware_map, Mapping):
        raise _Fail("labware must map container names to labware load names")
    for slot, container in zip(slots[1:], adapter.containers, strict=False):
        load_name = labware_map.get(container, DEFAULT_LABWARE)
        if not isinstance(load_name, str):
            raise _Fail(f"labware for {container!r} must be a load name")
        calls.append(
            Call(
                "protocol",
                "load_labware",
                (load_name, slot),
                (("label", container),),
                adapter.idents[container],
            )
        )
    if robot["trash"] is not None:
        calls.append(Call("protocol", "load_trash_bin", (robot["trash"],), target="trash"))
    calls.append(
        Call(
            "protocol",
            "load_instrument",
            (pipette or robot["pipette"], mount),
            (("tip_racks", Names(("tiprack_1",))),),
            "pipette",
        )
    )
    return Protocol(
        [("protocolName", model_name), ("apiLevel", api_level)],
        [("robotType", robot_type)],
        calls + adapter.calls,
    )


class OpentronsSimConnector(Connector):
    """Implements ``export``, ``lower``, ``validate_target``, and S2 simulation ``dispatch``."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing and reading protocols is pure text (S0); only dispatch runs the simulator.
        missing = self.missing_tools() if request.direction == "dispatch" else []
        result = evaluate(self.manifest, request, missing_tools=missing)
        if result.outcome is not Outcome.OK:
            return result
        if request.direction == "dispatch" and not request.target_is_simulation:
            result.outcome = Outcome.REFUSED
            result.reasons.append(NO_HARDWARE)
        result.checks.append(
            {
                "check": "opentrons_simulation_only",
                "passed": result.outcome is Outcome.OK,
                "detail": "simulation-only liquid-handler guardrail (SPEC 13.2)",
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
        adapter = OpentronsAdapter()
        lowering = adapter.lower(source.plan)
        loss = LossReport(self.id, "export", self.claimed_level("export"), list(lowering.loss))
        if not lowering.ok:
            res = self._failed(lowering.diagnostics)
            res.loss = loss
            if not res.reasons:
                res.reasons.append("the plan contains steps Opentrons API v2 cannot express")
            return res.settle()

        api_level = str(params.get("api_level") or DEFAULT_API_LEVEL)
        robot_type = str(params.get("robot_type") or DEFAULT_ROBOT_TYPE)
        try:
            if robot_type not in ROBOTS:
                raise _Fail(f"robot_type {robot_type!r} is not OT-2 or Flex")
            protocol = _build_protocol(
                adapter,
                model_name=str(cir.metadata.get("model_name") or "GNN policy"),
                api_level=api_level,
                robot_type=robot_type,
                pipette=params.get("pipette"),
                mount=str(params.get("mount") or DEFAULT_MOUNT),
                tip_rack=params.get("tip_rack"),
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
                    "LOSS-OPENTRONS-GENERATIVE-MODEL",
                    LossSeverity.INFO,
                    f"{len(model_nodes)} variable/distribution node(s) stay GNN-side; "
                    "Opentrons carries only the lowered liquid-handling protocol",
                    recoverable_via="GNN source",
                )
            )
        name = str(params.get("name") or "protocol")
        artifact = Artifact(f"{name}.opentrons.py", MEDIA_TYPE, script)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            diagnostics=list(lowering.diagnostics),
            data={
                "api_level": api_level,
                "robot_type": robot_type,
                "statements": len(protocol.calls),
                "containers": list(adapter.containers),
                "adapter": adapter.declared(),
                "steps": source.plan.to_list(),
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
                "api_level": protocol.api_level,
                "robot_type": protocol.robot_type,
                "step_count": len(protocol.calls),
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
                f"the Opentrons simulator rejected the protocol: {run.reason}"
                if run.outcome is Outcome.FAILED
                else str(run.reason)
            )
            return result
        runlog = run.payload.get("runlog")
        if not isinstance(runlog, list) or run.payload.get("truncated"):
            result.outcome = Outcome.FAILED
            result.reasons.append("the Opentrons simulator's run log is missing or truncated")
            return result
        trace_doc = {
            "simulator": "opentrons.simulate",
            "opentrons": run.payload.get("opentrons"),
            "api_level": protocol.api_level,
            "robot_type": protocol.robot_type,
            "target": target,
            "artifact_hash": artifact.hash,
            "protocol_hash": sha256_bytes(text),
            "status": "completed",
            "commands": len(runlog),
            "runlog": runlog,
        }
        stem = Path(artifact.name).stem
        trace = Artifact(f"{stem}.trace.json", TRACE_MEDIA_TYPE, pretty_json(trace_doc))
        result.artifacts.append(trace)
        result.data["simulation"] = {
            "status": "completed",
            "commands": len(runlog),
            "api_level": protocol.api_level,
            "robot_type": protocol.robot_type,
            "opentrons": run.payload.get("opentrons"),
        }
        result.data["receipt"] = {
            "kind": "simulation",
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
