"""``autoprotocol.json``: policy plans as Autoprotocol JSON through the intent algebra (#83).

Audited against the Autoprotocol Standard Changes specification
(``github.com/autoprotocol/ASCs``, ``Specification/``) and autoprotocol-python
10.3.0 (``docs/audits/autoprotocol.json.md``). The plan comes from the model's
``BPLBinding`` (``plan``: action indices, as for ``bpl.protocol``) or from
algebra steps (``steps``); :class:`AutoprotocolAdapter` lowers it:

* ``transfer`` -> ``liquid_handle`` (aspirate ``-V`` at the source aliquot,
  dispense ``V`` at each destination, as autoprotocol-python signs volumes);
* ``incubate`` -> ``incubate`` (``where`` from the temperature: 37 Cel
  ``warm_37``, 4 Cel ``cold_4``, -20 Cel ``cold_20``; no shaking);
* ``measure`` -> ``spectrophotometry`` (absorbance, fluorescence; wavelengths
  from ``read_settings``) or ``measure_mass``;
* ``mix``, ``wait``, ``branch``, ``loop``, ``parallel`` and native steps are
  declared unsupported.

Containers become ``refs`` from the ``refs`` param (Autoprotocol container
types and destinies are the lab's, not the model's). The document is checked
against ``spec/autoprotocol.schema.json`` (the specification's fields for the
instructions written). Nothing is submitted anywhere (S0).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.labplan import PlanError, plan_source, split_location
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.hashing import canonical_json, pretty_json
from gnn_connector.core.intents import OPS, Adapter, Lowering, Step, check
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors

MEDIA_TYPE = "application/json"
# UCUM code -> Autoprotocol unit name (Definitions/units.md)
UNIT_NAMES = {
    "L": "liter",
    "mL": "milliliter",
    "uL": "microliter",
    "nL": "nanoliter",
    "d": "day",
    "h": "hour",
    "min": "minute",
    "s": "second",
    "ms": "millisecond",
    "Cel": "celsius",
    "K": "kelvin",
    "m": "meter",
    "mm": "millimeter",
    "um": "micrometer",
    "nm": "nanometer",
}
FALLBACK = {"volume": "uL", "time": "s", "temperature": "Cel", "length": "nm"}
WHERE = {37.0: "warm_37", 4.0: "cold_4", -20.0: "cold_20"}  # incubate.md
UNSUPPORTED = {
    "mix": (
        "the current specification has no mix instruction (pipette is withdrawn); "
        "liquid_handle mixing needs transport volumes the algebra's mix may omit"
    ),
    "wait": "Autoprotocol has no idle instruction; time constraints relate instructions",
    "branch": "Autoprotocol instructions are a straight-line list",
    "loop": "Autoprotocol instructions are a straight-line list",
    "parallel": "Autoprotocol instructions are a straight-line list",
}
NO_SETTINGS = "plate reads need wavelengths the algebra does not carry (export param read_settings)"


class _Fail(ValueError):
    pass


def quantity(value: Any, dimension: str, where: str) -> str:
    """``{value, unit}`` -> Autoprotocol ``"value:unit"`` (registry conversion if needed)."""
    if not isinstance(value, Mapping) or "value" not in value or "unit" not in value:
        raise _Fail(f"{where}: a quantity {{value, unit}}")
    unit = str(value["unit"])
    number = value["value"]
    if isinstance(number, bool) or not isinstance(number, (int, float)):
        raise _Fail(f"{where}: {number!r} is not a number")
    if unit not in UNIT_NAMES:
        target = FALLBACK[dimension]
        try:
            number = units.REGISTRY.convert(float(number), unit, target).value_out
        except units.UnitError as exc:
            raise _Fail(f"{where}: {exc}") from exc
        unit = target
    if units.REGISTRY.dimension(unit).name != dimension:
        raise _Fail(f"{where}: {value['unit']} is not a {dimension}")
    text = f"{round(float(number), 9):f}".rstrip("0").rstrip(".")
    return f"{text}:{UNIT_NAMES[unit]}"


def _aliquot(location: Any, where: str) -> tuple[str, str]:
    container, well = split_location(location)
    if well is None:
        raise _Fail(f"{where}: {location!r} names no well (container:well)")
    return container, f"{container}/{well}"


class AutoprotocolAdapter(Adapter):
    """Algebra steps to Autoprotocol instructions (each statement is one instruction's JSON)."""

    target = "autoprotocol"

    def __init__(
        self, read_settings: Mapping[str, Any] | None = None, *, measure: bool = False
    ) -> None:
        """``measure``: lower measure steps even without settings (mass needs none; plate
        reads without settings are then refused step by step)."""
        self.read_settings = dict(read_settings or {})
        unsupported = dict(UNSUPPORTED)
        if not (self.read_settings or measure):
            unsupported["measure"] = NO_SETTINGS
        self.unsupported = unsupported
        self.supported = frozenset(op for op in OPS if op not in unsupported)
        self.containers: dict[str, set[str]] = {}  # container -> steps using it
        self.whole: list[str] = []  # steps acting on a whole container

    def _use(self, container: str, where: str) -> None:
        self.containers.setdefault(container, set()).add(where)

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        try:
            for instruction in self._instructions(step, where):
                lowering.statements.append(canonical_json(instruction).decode("utf-8"))
        except _Fail as exc:
            lowering.diagnostics.append(error("GC-INTENT-003", f"{where}: {exc}"))

    def _instructions(self, step: Step, where: str) -> list[dict[str, Any]]:
        if step.native:
            target, intent = step.origin or ("unknown", "?")
            raise _Fail(f"a {target} native step ({intent}) has no Autoprotocol instruction")
        get = step.get
        if step.op == "transfer":
            if step.variant is not None:
                raise _Fail(f"transfer variant {step.variant!r} is not lowered to Autoprotocol")
            volume = quantity(get("volume"), "volume", f"{where}.volume")
            source, origin = _aliquot(get("source"), f"{where}.source")
            self._use(source, where)
            destinations = get("destination")
            out = []
            for target in destinations if isinstance(destinations, list) else [destinations]:
                container, aliquot = _aliquot(target, f"{where}.destination")
                self._use(container, where)
                out.append(
                    {
                        "op": "liquid_handle",
                        "locations": [
                            {"location": origin, "transports": [{"volume": f"-{volume}"}]},
                            {"location": aliquot, "transports": [{"volume": volume}]},
                        ],
                    }
                )
            return out
        if step.op == "incubate":
            container, well = split_location(get("target"))
            self._use(container, where)
            if well is not None:
                self.whole.append(f"{where}:{container}")
            if get("temperature") is None or get("duration") is None:
                raise _Fail("incubate needs a temperature and a duration in Autoprotocol")
            text = quantity(get("temperature"), "temperature", f"{where}.temperature")
            celsius = units.REGISTRY.convert(
                float(get("temperature")["value"]), str(get("temperature")["unit"]), "Cel"
            ).value_out
            place = WHERE.get(round(celsius, 6))
            if place is None:
                raise _Fail(f"no incubate location holds {text} (warm_37, cold_4, cold_20)")
            return [
                {
                    "op": "incubate",
                    "object": container,
                    "where": place,
                    "duration": quantity(get("duration"), "time", f"{where}.duration"),
                    "shaking": False,
                }
            ]
        if step.op == "measure":
            modality = str(get("modality"))
            container, well = split_location(get("target"))
            self._use(container, where)
            dataref = f"{modality}_{where.replace('.', '_')}"
            if modality == "mass":
                if well is not None:
                    self.whole.append(f"{where}:{container}")
                return [{"op": "measure_mass", "object": container, "dataref": dataref}]
            settings = self.read_settings.get(modality)
            if not isinstance(settings, Mapping):
                raise _Fail(f"no read_settings for {modality}")
            if well is None:
                raise _Fail(f"{get('target')!r} names no well to read")
            wells = [f"{container}/{well}"]
            if modality == "absorbance":
                params: dict[str, Any] = {
                    "wells": wells,
                    "wavelength": [
                        quantity(settings.get("wavelength"), "length", f"{where}.wavelength")
                    ],
                }
            else:
                params = {
                    "wells": wells,
                    "excitation": [
                        {"ideal": quantity(settings.get("excitation"), "length", f"{where}.ex")}
                    ],
                    "emission": [
                        {"ideal": quantity(settings.get("emission"), "length", f"{where}.em")}
                    ],
                }
            return [
                {
                    "op": "spectrophotometry",
                    "dataref": dataref,
                    "object": container,
                    "groups": [{"mode": modality, "mode_params": params}],
                }
            ]
        raise _Fail(f"{step.op} is not lowered to Autoprotocol")  # pragma: no cover


def autoprotocol_adapter() -> AutoprotocolAdapter:
    return AutoprotocolAdapter()


def _refs(params: Mapping[str, Any], used: set[str]) -> tuple[dict[str, Any], list[str]]:
    declared = params.get("refs") or {}
    missing = sorted(c for c in used if c not in declared)
    refs = {name: declared[name] for name in sorted(used) if name in declared}
    return refs, missing


class AutoprotocolJsonConnector(Connector):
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
        adapter = AutoprotocolAdapter(params.get("read_settings"), measure=True)
        lowering = adapter.lower(source.plan)
        loss = LossReport(self.id, "export", self.claimed_level("export"), list(lowering.loss))
        if not lowering.ok:
            result = self._failed(lowering.diagnostics)
            result.loss = loss
            if not result.reasons:
                result.reasons.append("the plan has steps Autoprotocol cannot express")
            return result.settle()
        refs, missing = _refs(params, set(adapter.containers))
        if missing:
            return self._failed(
                [
                    error(
                        "GC-AUTOPROTOCOL-002",
                        f"no Autoprotocol ref for container(s) {missing} (param refs: "
                        "{name: {new: <container type> | id: <id>, store | discard}})",
                    )
                ]
            )
        document = {
            "refs": refs,
            "instructions": [json.loads(s) for s in lowering.statements],
        }
        schema = schema_errors("autoprotocol", document)
        if schema:
            return self._failed(
                [
                    error("GC-AUTOPROTOCOL-001", f"not schema-valid Autoprotocol: {p}")
                    for p in schema
                ]
            )
        self._loss(loss, cir, source, adapter)
        name = str(params.get("name") or "protocol")
        artifact = Artifact(f"{name}.autoprotocol.json", MEDIA_TYPE, pretty_json(document) + "\n")
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            diagnostics=list(lowering.diagnostics),
            data={
                "instructions": len(document["instructions"]),
                "refs": sorted(refs),
                "adapter": adapter.declared(),
                "steps": source.plan.to_list(),
                **({"plan": source.actions} if source.actions is not None else {}),
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Schema check of an Autoprotocol document (``spec/autoprotocol.schema.json``)."""
        try:
            document = json.loads(artifact.data)
        except ValueError as exc:
            return OperationResult.failed("validate_target", self.id, f"not JSON: {exc}")
        problems = schema_errors("autoprotocol", document)
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            diagnostics=[error("GC-AUTOPROTOCOL-001", p) for p in problems],
            data={"schema": "spec/autoprotocol.schema.json", "valid": not problems},
        )
        return result.settle()

    def _failed(self, diagnostics: list[Diagnostic]) -> OperationResult:
        return OperationResult(
            "export",
            self.id,
            Outcome.FAILED,
            diagnostics=list(diagnostics),
            reasons=[d.message for d in diagnostics[:1]],
        )

    def _loss(
        self, loss: LossReport, cir: CIRGraph, source: Any, adapter: AutoprotocolAdapter
    ) -> None:
        if adapter.whole:
            loss.add(
                LossItem(
                    "LOSS-AUTOPROTOCOL-WHOLE-CONTAINER",
                    LossSeverity.INFO,
                    "incubate and measure_mass act on whole containers; the well is dropped",
                    scope=",".join(adapter.whole),
                )
            )
        model = sorted(
            n.id for n in cir.nodes.values() if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION)
        )
        if model:
            loss.add(
                LossItem(
                    "LOSS-AUTOPROTOCOL-GENERATIVE-MODEL",
                    LossSeverity.INFO,
                    f"{len(model)} variable and distribution node(s) stay GNN-side; Autoprotocol "
                    "carries only the planned instructions",
                    recoverable_via="GNN source",
                )
            )
        if source.binding is not None:
            unwritten = sorted(
                k
                for k in (
                    "observation_trace_map",
                    "trust_policy",
                    "declarations",
                    "compliance_context",
                )
                if k in source.binding.data
            )
            if unwritten:
                loss.add(
                    LossItem(
                        "LOSS-AUTOPROTOCOL-BINDING-METADATA",
                        LossSeverity.INFO,
                        "binding keys Autoprotocol has no place for: " + ", ".join(unwritten),
                        recoverable_via="GNN source",
                    )
                )
