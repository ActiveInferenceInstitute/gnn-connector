"""The intent algebra's BPL adapter, derived from the audited catalog (SPEC 24.1, issue #24).

:data:`DERIVATION` is how :mod:`gnn_connector.core.intents` was derived from
BPL 2.4.0's catalog: each BPL intent that is one algebra operation, with the
parameter names the catalog checks (``transfer``, ``stamp``, ``cherrypick``,
``serial_dilute``, ``wait``) or, for intents ``bplc`` does not check, the names
the GNN-Connector binding convention uses (``container``, ``temperature``,
``duration``). Every other catalog intent (``centrifuge``, ``seal_plate``, ...)
reads as a ``native`` step that only BPL can lower.

A step read from BPL keeps its intent and its arguments in order, so lowering
it back writes exactly the call it came from: ``bpl.protocol`` export goes
through this adapter with byte-identical output.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from gnn_connector.connectors.bpl.catalog import BplCatalog, load_catalog
from gnn_connector.core.diagnostics import error
from gnn_connector.core.intents import (
    NATIVE,
    OPS,
    Adapter,
    Arg,
    IntentError,
    Lowering,
    Plan,
    Step,
)

if TYPE_CHECKING:
    from gnn_connector.connectors.bpl.emit import Emitter

# BPL intent -> (op, variant, {BPL parameter: algebra parameter}, implied {parameter: value})
DERIVATION: dict[str, tuple[str, str | None, dict[str, str], dict[str, str]]] = {
    "transfer": ("transfer", None, {"from": "source", "to": "destination", "volume": "volume"}, {}),
    "stamp": ("transfer", "plate", {"from": "source", "to": "destination", "volume": "volume"}, {}),
    "cherrypick": (
        "transfer",
        "wells",
        {
            "from": "source",
            "to": "destination",
            "from_wells": "source_wells",
            "to_wells": "destination_wells",
            "volume": "volume",
        },
        {},
    ),
    "serial_dilute": (
        "transfer",
        "serial_dilution",
        {"source": "source", "destinations": "destination", "volume": "volume", "steps": "steps"},
        {},
    ),
    "mix": ("mix", None, {"container": "target", "volume": "volume", "cycles": "cycles"}, {}),
    "incubate": (
        "incubate",
        None,
        {"container": "target", "temperature": "temperature", "duration": "duration"},
        {},
    ),
    "read_absorbance": ("measure", None, {"container": "target"}, {"modality": "absorbance"}),
    "read_fluorescence": ("measure", None, {"container": "target"}, {"modality": "fluorescence"}),
    "weigh": ("measure", None, {"container": "target"}, {"modality": "mass"}),
    "wait": ("wait", None, {"duration": "duration"}, {}),
}
CONTROL_GAP = (
    "the audited lowering drops if/for/while and bpl.protocol writes straight-line "
    "protocols (docs/bpl_audit.md)"
)
PARALLEL_GAP = "bpl.protocol writes straight-line protocols; parallel blocks are not audited"
TRANSFER_VARIANTS = {"plate": "stamp", "wells": "cherrypick", "serial_dilution": "serial_dilute"}
MEASURE_MODALITIES = {"absorbance": "read_absorbance", "fluorescence": "read_fluorescence"}
MEASURE_MODALITIES["mass"] = "weigh"


def from_bpl(call: Mapping[str, Any]) -> Step:
    """One BPL call (``{intent, params}``) as an algebra step, arguments in order."""
    intent = str(call.get("intent"))
    params = dict(call.get("params") or {})
    row = DERIVATION.get(intent)
    if row is None:
        args = [Arg(str(k), v, typed=False, native_name=k) for k, v in params.items()]
        return Step(NATIVE, args, origin=("bpl", intent))
    op, variant, names, implied = row
    args = [
        Arg(names[k], v, typed=True, native_name=k)
        if k in names
        else Arg(str(k), v, typed=False, native_name=k)
        for k, v in params.items()
    ]
    args += [Arg(k, v, typed=True, implied=True) for k, v in implied.items()]
    return Step(op, args, variant, origin=("bpl", intent))


def from_bpl_calls(calls: list[Mapping[str, Any]]) -> Plan:
    return Plan([from_bpl(call) for call in calls])


class BplAdapter(Adapter):
    """Algebra steps to BPL calls; text and checks come from :class:`.emit.Emitter`."""

    target = "bpl"

    def __init__(self, catalog: BplCatalog, emitter: Emitter | None = None) -> None:
        self.catalog = catalog
        self._emitter = emitter
        self.intents = {i: row for i, row in DERIVATION.items() if catalog.intent(i) is not None}
        covered = {row[0] for row in self.intents.values()}
        self.supported = frozenset(covered)
        reasons = {"branch": CONTROL_GAP, "loop": CONTROL_GAP, "parallel": PARALLEL_GAP}
        self.unsupported = {
            op: reasons.get(op, f"no intent of catalog {catalog.version} is {op}")
            for op in OPS
            if op not in covered
        }

    @property
    def emitter(self) -> Emitter:
        if self._emitter is None:
            from gnn_connector.connectors.bpl.binding import BPLBinding
            from gnn_connector.connectors.bpl.emit import Emitter

            self._emitter = Emitter(BPLBinding({}), self.catalog, model_name="plan", header=[])
        return self._emitter

    def intent_for(self, step: Step) -> str:
        if step.origin is not None and step.origin[0] == "bpl":
            return step.origin[1]
        if step.native:
            target = step.origin[0] if step.origin else "unknown"
            raise IntentError(
                error("GC-INTENT-004", f"a {target} native step cannot be lowered to BPL")
            )
        if step.op == "transfer":
            return TRANSFER_VARIANTS.get(step.variant or "", "transfer")
        if step.op == "measure":
            modality = str(step.get("modality"))
            if modality not in MEASURE_MODALITIES:
                raise IntentError(
                    error("GC-INTENT-003", f"measure: no BPL intent reads {modality}")
                )
            return MEASURE_MODALITIES[modality]
        return step.op

    def call_for(self, step: Step, where: str) -> tuple[str, dict[Any, Any]]:
        """The BPL intent and keyword arguments, in the step's argument order."""
        intent = self.intent_for(step)
        row = self.intents.get(intent)
        names = {algebra: bpl for bpl, algebra in (row[2] if row else {}).items()}
        implied = row[3] if row else {}  # e.g. measure.modality: the intent says it
        native = step.origin is not None and step.origin[0] == "bpl"
        params: dict[Any, Any] = {}
        for arg in step.args:
            if arg.implied or (arg.typed and arg.name in implied):
                continue
            if native:
                params[arg.native_name] = arg.value
            elif arg.typed and arg.name in names:
                params[names[arg.name]] = arg.value
            else:
                raise IntentError(
                    error(
                        "GC-INTENT-003",
                        f"{where}: BPL {intent} has no argument for {step.op}.{arg.name}",
                    )
                )
        return intent, params

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        from gnn_connector.connectors.bpl.emit import EmitError

        try:
            intent, params = self.call_for(step, where)
            lowering.statements.append(self.emitter.call(intent, params, where))
        except IntentError as exc:
            lowering.diagnostics.append(exc.diagnostic)
        except EmitError as exc:
            lowering.diagnostics.append(exc.diagnostic)


def bpl_adapter() -> BplAdapter:
    return BplAdapter(load_catalog())
