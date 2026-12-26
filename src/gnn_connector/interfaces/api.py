"""Python API (SPEC 14.2). The CLI and MCP tools call these functions, so all three
surfaces share one options contract (GC-IFC-001).

Every operation that reaches a connector (``import_``, ``export``, ``roundtrip``,
``ingest``, ``lower``, ``validate_target``, ``dispatch``, ``step``) is admitted
first, on the path :func:`admit` uses (``_admission``, SPEC 5.3): the safety class
for that direction against the run policy, the tools, the hosts the request would
contact and the model. Checks the request alone decides run before any input is
read; the model's checks run once it is loaded and before the connector runs. A
preflight refusal is a structured result (``data["admission"]``) that touched no input file,
tool or host. An admitted operation that contacts hosts is then leased from the
connector's rate-limit budgets (``runtime.lease.lease_network``, SPEC 13.1); an
exhausted budget refuses it. A paged ingest renews the lease before each further request.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.ops import diff as cir_diff
from gnn_connector.cir.tensorstore import TensorStoreError, load_document
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.core.admission import (
    AdmissionRequest,
    AdmissionResult,
    ResourceEstimate,
    network_budgets,
)
from gnn_connector.core.config import DEFAULTS, load_config, resource_bounds, safety_policy
from gnn_connector.core.hashing import content_hash
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.sources import max_bytes_from_config, read_bounded_bytes
from gnn_connector.core.units import UnitRequirement
from gnn_connector.prov.attestation import build_attestation
from gnn_connector.prov.evidence import Evidence
from gnn_connector.registry.catalog import capability_catalog as capability_catalog
from gnn_connector.registry.loader import Registry, load_registry
from gnn_connector.runtime import lease
from gnn_connector.safety.approvals import approval_digest, verify_approval
from gnn_connector.safety.classes import SafetyClass

GNN_SUFFIXES = (".md",)
CIR_JSON = "cir.json"  # the loader name for a CIR JSON file (no connector involved)
IN_HAND = "cir"  # the loader name for a CIRGraph passed directly


@cache
def registry() -> Registry:
    """Return the cached connector registry, including installed connector entry points."""
    return load_registry()


def get(connector_id: str) -> Connector:
    return registry().get(connector_id)


def load_cir(path: Path, document: Mapping[str, Any]) -> CIRGraph:
    """Build the graph from a CIR document read from ``path``, restoring any
    out-of-line tensors from its store first (``cir/tensorstore.py``)."""
    if not isinstance(document, Mapping):
        raise ValueError("CIR document must be a JSON object")
    try:
        inline = load_document(path, document)
    except TensorStoreError as exc:
        raise ValueError(f"tensor store: {exc}") from exc
    return CIRGraph.from_dict(inline)


def _source(path: str | Path, config: Mapping[str, Any]) -> Source:
    return Source.from_path(path, max_bytes=int(config["limits"]["max_bytes"]))


def check_options(
    connector: Connector,
    operation: str,
    params: Mapping[str, Any] | None,
    profile: str | None = None,
) -> OperationResult | None:
    """``failed`` with ``GC-API-02x`` diagnostics when params or profile break the
    connector's declared options (unknown key, wrong type, unknown profile)."""
    diagnostics = connector.manifest.options.check(dict(params or {}), profile)
    if not diagnostics:
        return None
    return OperationResult(
        operation,
        connector.id,
        Outcome.FAILED,
        diagnostics=diagnostics,
        reasons=[d.message for d in diagnostics],
    )


def is_gnn_model(path: str | Path) -> bool:
    return str(path).endswith(GNN_SUFFIXES)


@dataclass(frozen=True)
class ModelSource:
    """Where a model comes from; :meth:`resolve` is the one way every surface loads it.

    ``path`` is a file or a :class:`CIRGraph` already in hand. ``connector_id``
    names the importing connector (``gnn.model`` for GNN Markdown, ``bpmn.process``,
    ``pnml.petri``, ...) and ``profile`` its mapping profile. Without a
    connector, ``.json`` is CIR JSON, ``.md`` a GNN model and anything else
    JSON-LD CIR (``--model``, ``--model-from``, ``--model-profile`` on the CLI).
    """

    path: str | Path | CIRGraph
    connector_id: str | None = None
    profile: str | None = None

    @classmethod
    def gnn(cls, path: str | Path | CIRGraph) -> ModelSource:
        """A GNN model read through the pinned GNN parser (export, roundtrip, admit)."""
        return cls(path, None if isinstance(path, CIRGraph) else "gnn.model")

    @property
    def loader(self) -> str:
        """Identify the selected connector, CIR JSON loader or in-memory graph."""
        if isinstance(self.path, CIRGraph):
            return IN_HAND
        if self.connector_id:
            return self.connector_id
        if str(self.path).endswith(".json"):
            return CIR_JSON
        return "gnn.model" if is_gnn_model(self.path) else "jsonld.cir"

    def resolve(self, config: Mapping[str, Any] | None = None) -> OperationResult:
        """Load the model; ``result.cir`` holds it (``None`` when loading failed)."""
        config = config or load_config()
        if isinstance(self.path, CIRGraph):
            return OperationResult("import", IN_HAND, Outcome.OK, cir=self.path)
        if self.loader == CIR_JSON:
            try:
                source = _source(self.path, config)
                cir = load_cir(Path(self.path), json.loads(source.text()))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return OperationResult.failed("import", CIR_JSON, f"{type(exc).__name__}: {exc}")
            return OperationResult("import", CIR_JSON, Outcome.OK, cir=cir, inputs=[source.ref()])
        return import_(self.loader, self.path, profile=self.profile, config=config)

    def refusal(
        self, loaded: OperationResult, operation: str, connector_id: str
    ) -> OperationResult | None:
        """``None`` when ``loaded`` holds a valid model; otherwise the result to return:
        the loader's outcome when nothing loaded, ``refused`` when the model did not
        validate (GC-CIR-002)."""
        if loaded.cir is None:
            return OperationResult(
                operation,
                connector_id,
                loaded.outcome,
                reasons=[f"model: {r}" for r in loaded.reasons],
                diagnostics=loaded.diagnostics,
            )
        if not loaded.outcome.succeeded:
            return OperationResult(
                operation,
                connector_id,
                Outcome.REFUSED,
                reasons=[
                    "the GNN model did not validate (GC-CIR-002)",
                    *(f"model: {r}" for r in loaded.reasons),
                ],
                diagnostics=loaded.diagnostics,
            )
        return None


def _model_source(model: str | Path | CIRGraph | ModelSource) -> ModelSource:
    return model if isinstance(model, ModelSource) else ModelSource.gnn(model)


def load_model(path: str | Path, config: Mapping[str, Any] | None = None) -> OperationResult:
    """Read a GNN model through the pinned GNN parser; ``result.cir`` holds the CIR."""
    return ModelSource.gnn(path).resolve(config)


def describe(connector_id: str) -> OperationResult:
    """Report a connector’s manifest, fidelity claims, runtime and tool status.

    An unknown identifier raises ``RegistryError``.
    """
    return get(connector_id).describe()


def _admission(
    connector: Connector,
    direction: str,
    config: Mapping[str, Any],
    *,
    model: OperationResult | None = None,
    opts: Options | None = None,
    backend: str | None = None,
    backend_supports_continuous: bool | None = None,
    target_compliance: str | None = None,
    artifact_compliance: str | None = None,
    target_is_simulation: bool = True,
) -> AdmissionResult:
    """The one admission path, shared by ``admit`` and every operation (SPEC 5.3): the
    run's safety policy and bounds, the loaded ``model``'s kinds, size, GNN version and
    units, and the hosts the request would contact (``Connector.network_hosts``)."""
    kinds: tuple[str, ...] = ()
    nodes = 0
    gnn_tool: Mapping[str, Any] = {}
    unit_requirements: tuple[UnitRequirement, ...] = ()
    if model is not None and model.cir is not None:
        kinds = tuple(model.cir.metadata.get("model_kinds") or ())
        nodes = len(model.cir.nodes)
        gnn_tool = next((t for t in model.tools if t.get("name") == "gnn"), {})
        unit_requirements = connector.unit_requirements(model.cir)
    request = AdmissionRequest(
        connector_id=connector.id,
        direction=direction,
        model_kinds=kinds,
        backend=backend,
        backend_supports_continuous=backend_supports_continuous,
        target_is_simulation=target_is_simulation,
        policy=safety_policy(config),
        bounds=resource_bounds(config),
        estimate=ResourceEstimate(nodes=nodes),
        artifact_compliance=artifact_compliance,
        target_compliance=target_compliance,
        gnn_version=gnn_tool.get("version"),
        gnn_commit=gnn_tool.get("commit"),
        units=unit_requirements,
        network_hosts=connector.network_hosts(direction, opts),
        params=dict(opts.params) if opts is not None else {},
    )
    return connector.admit(request)


def _merged(by_direction: list[tuple[str, AdmissionResult]]) -> AdmissionResult:
    """One admission for an operation that runs several directions (``roundtrip``):
    each direction in the order the operation runs it, stopping at the first that
    does not admit; checks, reasons and approvals name their direction."""
    if len(by_direction) == 1:
        return by_direction[0][1]
    merged = AdmissionResult(Outcome.OK, resource_estimate=by_direction[0][1].resource_estimate)
    for direction, admission in by_direction:
        merged.checks.extend({**check, "direction": direction} for check in admission.checks)
        merged.required_approvals.extend(f"{direction}: {a}" for a in admission.required_approvals)
        if admission.outcome is not Outcome.OK:
            merged.outcome = admission.outcome
            merged.reasons.extend(f"{direction}: {r}" for r in admission.reasons)
            break
    return merged


def _refusal(
    operation: str, connector_id: str, admission: AdmissionResult, *, approvals_bound: bool
) -> OperationResult | None:
    """``None`` when ``admission`` lets ``operation`` run; otherwise the structured
    refusal to return, carrying the admission in ``data["admission"]``.

    An admission that requires approvals fails closed unless the operation verifies
    them itself (``approvals_bound``: dispatch, SPEC 11.5, and step, #147)."""
    if admission.outcome is not Outcome.OK:
        result = OperationResult(
            operation, connector_id, admission.outcome, reasons=list(admission.reasons)
        )
    elif admission.required_approvals and not approvals_bound:
        result = OperationResult.refused(
            operation,
            connector_id,
            [
                *(f"{operation} requires: {a}" for a in admission.required_approvals),
                f"no approval binding is defined for {operation} (approvals bind to dispatch, "
                "SPEC 11.5, and step, #147), so it fails closed",
            ],
        )
    else:
        return None
    result.data["admission"] = admission.to_dict()
    return result


@dataclass(frozen=True)
class _LeasedIngestOptions(Options):
    """The hosts drawn by this gate, separate from caller-supplied parameters."""

    leased_hosts: tuple[str, ...] = ()
    lease_next: Callable[[], OperationResult | None] | None = field(
        default=None, repr=False, compare=False
    )


@dataclass
class _Gate:
    """Admission of one operation on the shared path (:func:`_admission`).

    :meth:`precheck` runs before any input is read: everything the request alone
    decides (direction, status, tools, safety class, hosts, compliance). :meth:`check`
    runs the full admission, with the loaded model when there is one, before the
    connector runs, and leases an admitted operation's hosts from its rate-limit
    budgets (``consume``; ``admit`` only predicts, so it draws nothing). An operation
    that verifies its own approval (``approvals_bound``: dispatch, step) draws with
    :meth:`draw` only once that approval passes, so a refused approval spends no
    request. :meth:`stamp` records the admission on the operation's result.
    """

    connector: Connector
    operation: str
    config: Mapping[str, Any]
    directions: tuple[str, ...] = ()
    opts: Options | None = None
    request: dict[str, Any] = field(default_factory=dict)
    approvals_bound: bool = False
    consume: bool = True
    admission: AdmissionResult | None = None

    def _admit(self, model: OperationResult | None) -> AdmissionResult:
        self.admission = _merged(
            [
                (
                    direction,
                    _admission(
                        self.connector,
                        direction,
                        self.config,
                        model=model,
                        opts=self.opts,
                        **self.request,
                    ),
                )
                for direction in self.directions or (self.operation,)
            ]
        )
        return self.admission

    def precheck(self) -> OperationResult | None:
        """The request's own checks, before a model or any input is read."""
        admission = self._admit(None)
        if admission.outcome is Outcome.OK:
            return None
        return _refusal(self.operation, self.connector.id, admission, approvals_bound=True)

    def check(
        self, model: OperationResult | None = None, *, opts: Options | None = None
    ) -> OperationResult | None:
        """The full admission; ``None`` lets the operation run."""
        if opts is not None:
            self.opts = opts
        admission = self._admit(model)
        refusal = _refusal(
            self.operation, self.connector.id, admission, approvals_bound=self.approvals_bound
        )
        if refusal is not None or not self.consume or self.approvals_bound:
            return refusal  # approval-bound operations draw after their approval passes
        return self._lease_network(admission)

    def draw(self) -> OperationResult | None:
        """Draw after a verified approval or before the next admitted page request."""
        return self._lease_network(self.admission_or_raise())

    def _lease_network(self, admission: AdmissionResult) -> OperationResult | None:
        """Draw the admitted operation from its rate-limit budgets (SPEC 13.1): one
        request per host it would contact. An exhausted budget refuses it, with the
        time until a request frees; nothing waits."""
        hosts = sorted(
            {
                host
                for direction in self.directions or (self.operation,)
                for host in self.connector.network_hosts(direction, self.opts)
            }
        )
        if not hosts:
            return None
        budgets = network_budgets(self.connector.manifest, safety_policy(self.config))
        reasons = lease.lease_network(self.connector.id, hosts, budgets)
        if not reasons:
            if self.operation == "ingest" and self.opts is not None:
                self.opts = _LeasedIngestOptions(
                    self.opts.profile, self.opts.params, tuple(hosts), lease_next=self.draw
                )
            return None
        admission.outcome = Outcome.REFUSED
        admission.reasons.extend(reasons)
        admission.checks.append(
            {"check": "rate_limit", "passed": False, "detail": "; ".join(reasons)}
        )
        return _refusal(self.operation, self.connector.id, admission, approvals_bound=True)

    def admission_or_raise(self) -> AdmissionResult:
        if self.admission is None:  # pragma: no cover - callers admit first
            raise RuntimeError(f"{self.operation} was not admitted")
        return self.admission

    def stamp(self, result: OperationResult) -> OperationResult:
        result.data["admission"] = self.admission_or_raise().to_dict()
        return result


def _validation_direction(connector: Connector) -> str:
    """The direction ``validate_target`` is admitted as: the one whose artifacts it
    checks (``lower`` when the connector lowers, else ``export``, else ``import``)."""
    directions = connector.manifest.directions
    return next((d for d in ("lower", "export", "import") if d in directions), directions[0])


def admit(
    connector_id: str,
    direction: str,
    *,
    model: str | Path | ModelSource | None = None,
    params: Mapping[str, Any] | None = None,
    backend: str | None = None,
    backend_supports_continuous: bool | None = None,
    target_compliance: str | None = None,
    artifact_compliance: str | None = None,
    target_is_simulation: bool = True,
    config: Mapping[str, Any] | None = None,
) -> AdmissionResult:
    """Admission without executing the connector (GC-API-010). ``params`` are the
    request's options, from which the connector names the hosts it would contact.

    It predicts the operation exactly: the request's own checks first (a refusal
    there loads no model), then the model's."""
    config = config or load_config()
    connector = get(connector_id)
    invalid = check_options(connector, "admit", params)
    if invalid is not None:
        return AdmissionResult(invalid.outcome, reasons=invalid.reasons)
    gate = _Gate(
        connector,
        direction,
        config,
        opts=Options(params=dict(params or {})),
        request={
            "backend": backend,
            "backend_supports_continuous": backend_supports_continuous,
            "target_compliance": target_compliance,
            "artifact_compliance": artifact_compliance,
            "target_is_simulation": target_is_simulation,
        },
        consume=False,  # a prediction draws no rate-limit budget
    )
    if model is None:
        gate.check()
        return gate.admission_or_raise()
    if gate.precheck() is not None:
        return gate.admission_or_raise()
    loaded = _model_source(model).resolve(config)
    if loaded.cir is None:
        return AdmissionResult(loaded.outcome, reasons=[f"model: {r}" for r in loaded.reasons])
    gate.check(loaded)
    return gate.admission_or_raise()


def import_(
    connector_id: str,
    path: str | Path,
    *,
    emit_gnn: bool = False,
    profile: str | None = None,
    params: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """Import a native file to CIR (``emit_gnn``: and on to GNN Markdown through the
    admitted ``gnn.model`` export). Admitted before the file is read."""
    config = config or load_config()
    connector = get(connector_id)
    invalid = check_options(connector, "import", params, profile)
    if invalid is not None:
        return invalid
    opts = Options(profile, dict(params or {}))
    gate = _Gate(connector, "import", config, opts=opts)
    refused = gate.check()
    if refused is not None:
        return refused
    try:
        source = _source(path, config)
    except InputError as exc:
        return gate.stamp(OperationResult.failed("import", connector_id, str(exc)))
    result = connector.import_(source, opts)
    if emit_gnn and result.cir is not None and result.outcome.succeeded:
        emitted = _emit_gnn(result.cir, config)
        result.artifacts.extend(emitted.artifacts)
        result.diagnostics.extend(emitted.diagnostics)
        result.tools.extend(emitted.tools)
        if emitted.loss is not None:
            if result.loss is None:
                result.loss = LossReport(
                    connector.id,
                    "import",
                    connector.claimed_level("import"),
                    list(emitted.loss.items),
                    list(emitted.loss.sidecars),
                )
            else:
                result.loss.extend(emitted.loss.items)
        result.data["emit_gnn"] = {"outcome": emitted.outcome.value, "reasons": emitted.reasons}
        if not emitted.outcome.succeeded:
            result.outcome = emitted.outcome
            result.reasons.extend(emitted.reasons)
        result.settle()
    return gate.stamp(result)


def _emit_gnn(cir: CIRGraph, config: Mapping[str, Any]) -> OperationResult:
    """GNN Markdown for an imported CIR: an admitted ``gnn.model`` export."""
    connector = get("gnn.model")
    opts = Options(params={"name": "model.gnn.md"})
    gate = _Gate(connector, "export", config, opts=opts)
    refused = gate.check(OperationResult("import", IN_HAND, Outcome.OK, cir=cir))
    return refused if refused is not None else connector.export(cir, opts)


def export(
    connector_id: str,
    model: str | Path | CIRGraph | ModelSource,
    *,
    profile: str | None = None,
    params: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """Export from a validated GNN model (GC-CIR-002), a CIR graph already in hand,
    or any :class:`ModelSource`. Admitted before the model is read, and again with
    the loaded model before the connector runs."""
    config = config or load_config()
    connector = get(connector_id)
    invalid = check_options(connector, "export", params, profile)
    if invalid is not None:
        return invalid
    opts = Options(profile, dict(params or {}))
    gate = _Gate(connector, "export", config, opts=opts)
    refused = gate.precheck()
    if refused is not None:
        return refused
    source = _model_source(model)
    loaded = source.resolve(config)
    refused = source.refusal(loaded, "export", connector_id)
    if refused is not None or loaded.cir is None:
        return refused or loaded
    refused = gate.check(loaded)
    if refused is not None:
        return refused
    cir, inputs, tools = loaded.cir, loaded.inputs, loaded.tools
    result = connector.export(cir, opts)
    result.inputs = inputs or result.inputs
    result.tools = tools + result.tools
    result.cir = result.cir or cir
    return gate.stamp(result)


def roundtrip(
    connector_id: str,
    path: str | Path | CIRGraph,
    *,
    profile: str | None = None,
    params: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """GNN model (or a CIR graph in hand) in: export then import. Native file in:
    import, export, import. Both directions are admitted, in the order they run."""
    config = config or load_config()
    connector = get(connector_id)
    invalid = check_options(connector, "roundtrip", params, profile)
    if invalid is not None:
        return invalid
    opts = Options(profile, dict(params or {}))
    if isinstance(path, CIRGraph) or (is_gnn_model(path) and connector_id != "gnn.model"):
        gate = _Gate(connector, "roundtrip", config, ("export", "import"), opts)
        refused = gate.precheck()
        if refused is not None:
            return refused
        source = ModelSource.gnn(path)
        loaded = source.resolve(config)
        refused = source.refusal(loaded, "roundtrip", connector_id)
        if refused is not None or loaded.cir is None:
            return refused or loaded
        refused = gate.check(loaded)
        if refused is not None:
            return refused
        result = connector.roundtrip_model(loaded.cir, opts)
        result.inputs = loaded.inputs or result.inputs
        return gate.stamp(result)
    gate = _Gate(connector, "roundtrip", config, ("import", "export"), opts)
    refused = gate.check()
    if refused is not None:
        return refused
    try:
        return gate.stamp(connector.roundtrip(_source(path, config), opts))
    except InputError as exc:
        return gate.stamp(OperationResult.failed("roundtrip", connector_id, str(exc)))


def load_any(
    path: str | Path,
    *,
    connector_id: str | None = None,
    profile: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> CIRGraph:
    """A CIR from a CIR JSON file, a GNN model, or any importable file (``connector_id``);
    raises ``ValueError`` when it cannot be loaded. See :class:`ModelSource`."""
    loaded = ModelSource(path, connector_id, profile).resolve(config)
    if loaded.cir is None or not loaded.outcome.succeeded:
        raise ValueError(f"cannot load a model from {path}: {loaded.reasons}")
    return loaded.cir


def ingest(
    connector_id: str,
    path: str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    model: str | Path | CIRGraph | ModelSource | None = None,
    model_from: str | None = None,
    model_profile: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """Ingest observations; with ``model`` the trust engine filters them exactly.

    Every ingest is admitted first, on the path :func:`admit` uses (SPEC 5.3, 5.6):
    the connector's safety class for ``ingest`` against the run policy (an S2 ingest
    is never admitted: SPEC 13.1 defines ingest as read-only, S1 at most), its tools,
    the model's kinds and size, and the hosts the request would contact against the
    manifest's declared network access and the run allowlist (SPEC 3.4, 13.1).
    Nothing is read from ``path``, and no model is loaded, unless the request's own
    checks pass. ``result.data["admission"]`` records the admission.
    """
    config = config or load_config()
    merged = dict(params or {})
    configured = config["trust"]["profile"]
    if "trust_profile" not in merged and configured != DEFAULTS["trust"]["profile"]:
        merged["trust_profile"] = configured  # an explicit project setting wins
    connector = get(connector_id)
    invalid = check_options(connector, "ingest", merged)
    if invalid is not None:
        return invalid
    gate = _Gate(connector, "ingest", config, opts=Options(params=dict(merged)))
    loaded = None
    if model is not None:
        refused = gate.precheck()
        if refused is not None:
            return refused
        source = (
            model
            if isinstance(model, ModelSource)
            else ModelSource(model, model_from, model_profile)
        )
        loaded = source.resolve(config)
        if loaded.cir is None or not loaded.outcome.succeeded:
            return OperationResult.failed(
                "ingest", connector_id, f"cannot load a model from {source.path}: {loaded.reasons}"
            )
        merged["model_cir"] = loaded.cir
    opts = Options(params=merged)
    refused = gate.check(loaded, opts=opts)
    if refused is not None:
        return refused
    try:
        result = connector.ingest(_source(path, config), gate.opts)
    except InputError as exc:
        result = OperationResult.failed("ingest", connector_id, str(exc))
    return gate.stamp(result)


def lower(
    connector_id: str,
    plan: Mapping[str, Any] | str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """Lower a policy plan (a mapping, or a JSON file read once admitted) to a target
    artifact (SPEC 5.7). Never dispatches; dispatch is a separate, approval-gated
    operation."""
    config = config or load_config()
    connector = get(connector_id)
    invalid = check_options(connector, "lower", params)
    if invalid is not None:
        return invalid
    opts = Options(params=dict(params or {}))
    gate = _Gate(connector, "lower", config, opts=opts)
    refused = gate.check()
    if refused is not None:
        return refused
    if not isinstance(plan, Mapping):
        try:
            text = read_bounded_bytes(plan, max_bytes=max_bytes_from_config(config)).decode("utf-8")
            plan = json.loads(text)
        except (OSError, ValueError) as exc:
            return gate.stamp(OperationResult.failed("lower", connector_id, f"plan: {exc}"))
        if not isinstance(plan, Mapping):
            return gate.stamp(
                OperationResult.failed("lower", connector_id, "plan: not a JSON object")
            )
    return gate.stamp(connector.lower(dict(plan), opts))


def validate_target(
    connector_id: str,
    artifact: str | Path | Artifact,
    *,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """Run the target's own validators on an artifact (SPEC 5.7), admitted as the
    direction whose artifacts they check (lower, else export, else import); a path is
    read once admitted."""
    config = config or load_config()
    connector = get(connector_id)
    gate = _Gate(connector, "validate_target", config, (_validation_direction(connector),))
    refused = gate.check()
    if refused is not None:
        return refused
    if not isinstance(artifact, Artifact):
        target = Path(artifact)
        try:
            data = read_bounded_bytes(target, max_bytes=max_bytes_from_config(config))
        except (OSError, ValueError) as exc:
            return gate.stamp(
                OperationResult.failed("validate_target", connector_id, f"artifact: {exc}")
            )
        artifact = Artifact(target.name, "application/octet-stream", data)
    return gate.stamp(connector.validate_target(artifact))


def diff(
    a: str | Path, b: str | Path, *, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    config = config or load_config()
    max_bytes = max_bytes_from_config(config)

    def load(path: str | Path) -> CIRGraph:
        text = read_bounded_bytes(path, max_bytes=max_bytes).decode("utf-8")
        return load_cir(Path(path), json.loads(text))

    try:
        return cir_diff(load(a), load(b)).to_dict()
    except (OSError, ValueError) as exc:
        return {
            "operation": "diff",
            "outcome": "failed",
            "equal": False,
            "reasons": [f"{type(exc).__name__}: {exc}"],
        }


def attest(
    result: OperationResult,
    *,
    config: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    previous: str | None = None,
) -> dict[str, Any]:
    """Build a provenance record for an operation using its evidence and manifest.

    Supply the configuration used by the operation to record its settings and seed.
    """
    config = config or load_config()
    manifest = registry().resolve(result.connector)
    leases = [result.data["lease"]] if isinstance(result.data.get("lease"), dict) else []
    evidence = Evidence.from_result(result)
    trust = evidence.trust_profile.constants() if evidence.trust_profile else None
    return build_attestation(
        result,
        connector_version=manifest.version,
        manifest_hash=manifest.hash,
        config=config,
        seed=int(config.get("seed", 0)),
        run_id=run_id,
        previous=previous,
        leases=leases,
        trust_constants=trust,
        evidence=evidence,
    )


def dispatch(
    connector_id: str,
    artifact_path: str | Path,
    approval: Mapping[str, Any],
    *,
    keys: Mapping[str, bytes],
    target: str,
    session_id: str | None = None,
    used_approvals: set[str] | None = None,
    now: datetime | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """S2-gated dispatch: admitted first (the artifact is read only then), and fails
    closed unless the approval verifies for this exact artifact. ``used_approvals``
    is the caller's replay ledger: a consumed approval is refused on reuse."""
    config = config or load_config()
    connector = get(connector_id)
    gate = _Gate(
        connector,
        "dispatch",
        config,
        request={"target_is_simulation": target.startswith("simulation")},
        approvals_bound=True,
    )
    refused = gate.check()
    if refused is not None:
        return refused
    try:
        data = read_bounded_bytes(artifact_path, max_bytes=max_bytes_from_config(config))
    except (OSError, ValueError) as exc:
        return gate.stamp(OperationResult.failed("dispatch", connector_id, f"artifact: {exc}"))
    artifact = Artifact(Path(artifact_path).name, "application/octet-stream", data)
    decision = verify_approval(
        approval,
        artifact_hash=artifact.hash,
        connector=connector_id,
        target=target,
        keys=keys,
        now=now or datetime.now(UTC),
        session_id=session_id,
        used_approvals=used_approvals,
        require_dry_run=not target.startswith("simulation"),
    )
    if not decision.allowed:
        return gate.stamp(OperationResult.refused("dispatch", connector_id, decision.reasons))
    rate_limited = gate.draw()  # only now: a refused approval spends no request
    if rate_limited is not None:
        return rate_limited
    result = connector.dispatch(artifact, target)
    result.inputs = [artifact.ref()]
    result.data["approval"] = {
        "approver": approval.get("approver"),
        "artifact_hash": artifact.hash,
        "approval_hash": approval_digest(approval),
    }  # GC-SAF-012
    return gate.stamp(result)


def step(
    connector_id: str,
    session: Mapping[str, Any],
    inp: Mapping[str, Any],
    *,
    approval: Mapping[str, Any] | None = None,
    keys: Mapping[str, bytes] | None = None,
    target: str = "simulation",
    step_session_id: str | None = None,
    session_id: str | None = None,
    used_approvals: set[str] | None = None,
    now: datetime | None = None,
    config: Mapping[str, Any] | None = None,
) -> OperationResult:
    """Co-simulation step, admitted first, with S2 signed-approval gating (#147).

    S0 and S1 step connectors run unchanged without an approval. S2 step connectors
    fail closed unless ``approval`` verifies for ``(connector_id, target, step_session_id)``,
    binds the session scope hash, has not expired, and has not been replayed.
    """
    config = config or load_config()
    connector = get(connector_id)
    effective_target = str(inp.get("target", target))
    gate = _Gate(
        connector,
        "step",
        config,
        request={"target_is_simulation": effective_target.startswith("simulation")},
        approvals_bound=True,
    )
    refused = gate.check()
    if refused is not None:
        return refused
    policy = safety_policy(config)
    s_class = connector.manifest.safety_class_for("step")
    scope_hash = content_hash({"session": dict(session), "target": effective_target})
    if s_class is SafetyClass.S2 and policy.s2_requires_approval:
        if approval is None:
            return gate.stamp(
                OperationResult.refused(
                    "step", connector_id, ["S2 step requires a signed approval artifact (#147)"]
                )
            )
        effective_step_session = step_session_id or str(session.get("session_id") or "")
        if not effective_step_session:
            return gate.stamp(
                OperationResult.refused(
                    "step", connector_id, ["S2 step requires an explicit step_session_id (#147)"]
                )
            )
        decision = verify_approval(
            approval,
            artifact_hash=scope_hash,
            connector=connector_id,
            target=effective_target,
            keys=keys or {},
            now=now or datetime.now(UTC),
            session_id=session_id,
            step_session_id=effective_step_session,
            used_approvals=used_approvals,
            require_dry_run=not effective_target.startswith("simulation"),
        )
        if not decision.allowed:
            return gate.stamp(OperationResult.refused("step", connector_id, decision.reasons))
        rate_limited = gate.draw()  # only now: a refused approval spends no request
        if rate_limited is not None:
            return rate_limited
        result = connector.step(dict(session), {**dict(inp), "target": effective_target})
        result.data["approval"] = {
            "approver": approval.get("approver"),
            "artifact_hash": scope_hash,
            "step_session_id": effective_step_session,
            "approval_hash": approval_digest(approval),
        }
        return gate.stamp(result)
    rate_limited = gate.draw()  # no approval to check
    if rate_limited is not None:
        return rate_limited
    return gate.stamp(connector.step(dict(session), {**dict(inp), "target": effective_target}))
