"""``uai.pgm``: the UAI inference-competition format (export; BAYES and MARKOV import).

The format, as documented with the merlin solver (``radum2275/merlin``,
"identical to the one used during the UAI Inference competitions")::

    BAYES                   or MARKOV
    3                       number of variables
    2 2 3                   cardinalities (variable i is index i)
    3                       number of functions
    1 0                     each scope: its size, then variable indices; in a
    1 1                     BAYES network the child is the last variable
    3 0 1 2
    2                       each table: its size, then its entries in the
     0.3 0.7                scope's order, the last variable least significant
    ...

Evidence files hold one line: the number of observed variables, then pairs of
variable index and value index.

Export writes the Bayesian network ``bif.bayesnet`` derives from the model (a
two-slice network for models with ``B``), so a CPT's table is the scope's
parents row-major with the child fastest; with an observation stream (option
``evidence``) every time point becomes one evidence file. A BAYES file imports
through the same mapping as BIF (variables ``x0``... unless ``variable_names``
are given); a MARKOV file imports as undirected potentials
(``LOSS-UAI-UNNORMALIZED``). pgmpy, in the pinned ``pgmpy`` tool environment,
is the reference reader for :meth:`validate_target`.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import toolscript
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.bif import mapping
from gnn_connector.connectors.bif.network import Cpt, Network, NetworkError, Variable
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/x-uai"
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
MAX_VARIABLES = 100_000
MAX_TABLE = 1_000_000
MAX_SCOPE = 32


class UaiError(ValueError):
    """Not a UAI file this module reads."""


class UaiModel:
    """A parsed UAI file: kind, cardinalities, scopes and tables (in file order)."""

    def __init__(
        self, kind: str, cards: list[int], scopes: list[list[int]], tables: list[list[float]]
    ) -> None:
        self.kind, self.cards, self.scopes, self.tables = kind, cards, scopes, tables

    def comparable(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "cards": list(self.cards),
            "scopes": [list(s) for s in self.scopes],
            "distributions": {
                f"f{k}": {"shape": [self.cards[v] for v in scope], "values": list(table)}
                for k, (scope, table) in enumerate(zip(self.scopes, self.tables, strict=True))
            },
        }


def parse_uai(text: str) -> UaiModel:
    tokens = text.split()
    pos = 0

    def take() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise UaiError("unexpected end of file")
        pos += 1
        return tokens[pos - 1]

    def integer(what: str) -> int:
        token = take()
        if not token.isdigit():
            raise UaiError(f"{what}: {token!r} is not a non-negative integer")
        return int(token)

    kind = take().upper()
    if kind not in ("BAYES", "MARKOV"):
        raise UaiError(f"network type {kind!r}: expected BAYES or MARKOV")
    n = integer("number of variables")
    if n > MAX_VARIABLES:
        raise UaiError(f"{n} variables; the cap is {MAX_VARIABLES}")
    cards = [integer("cardinality") for _ in range(n)]
    if any(c < 1 for c in cards):
        raise UaiError("a variable has no values")
    count = integer("number of functions")
    if count > MAX_VARIABLES * 4:
        raise UaiError(f"{count} functions")
    scopes = []
    for k in range(count):
        size = integer(f"scope {k}")
        if size > MAX_SCOPE:
            raise UaiError(f"scope {k} has {size} variables; the cap is {MAX_SCOPE}")
        scope = [integer(f"scope {k}") for _ in range(size)]
        if any(v >= n for v in scope) or len(set(scope)) != len(scope):
            raise UaiError(f"scope {k} names a variable twice or outside 0..{n - 1}")
        scopes.append(scope)
    tables = []
    for k, scope in enumerate(scopes):
        expected = math.prod(cards[v] for v in scope)
        if expected > MAX_TABLE:
            raise UaiError(f"function {k} has {expected} entries; the cap is {MAX_TABLE}")
        size = integer(f"table {k}")
        if size != expected:
            raise UaiError(f"table {k} has {size} entries; its scope needs {expected}")
        values = []
        for _ in range(size):
            token = take()
            try:
                value = float(token)
            except ValueError:
                raise UaiError(f"table {k}: {token!r} is not a number") from None
            if not math.isfinite(value) or value < 0:
                raise UaiError(f"table {k}: {token!r} is not a finite non-negative number")
            values.append(value)
        tables.append(values)
    if pos != len(tokens):
        raise UaiError(f"{len(tokens) - pos} tokens after the last table")
    return UaiModel(kind, cards, scopes, tables)


def _number(value: float) -> str:
    return repr(float(value))


def write_uai(model: UaiModel) -> str:
    lines = [model.kind, str(len(model.cards)), " ".join(str(c) for c in model.cards)]
    lines.append(str(len(model.scopes)))
    lines += [" ".join(str(x) for x in [len(s), *s]) for s in model.scopes]
    for table in model.tables:
        lines += ["", str(len(table)), " " + " ".join(_number(x) for x in table)]
    return "\n".join(lines) + "\n"


def from_network(network: Network) -> UaiModel:
    """BAYES: one function per CPT, scope = parents then child, in variable order."""
    index = {v.name: i for i, v in enumerate(network.variables)}
    scopes, tables = [], []
    for v in network.variables:
        cpt = network.cpts[v.name]
        scopes.append([index[p] for p in cpt.parents] + [index[v.name]])
        tables.append(list(cpt.table))
    return UaiModel("BAYES", [len(v.states) for v in network.variables], scopes, tables)


def to_network(model: UaiModel, names: Sequence[str] | None = None) -> Network:
    """A BAYES file as a Bayesian network (``x0``..., states ``0``...)."""
    labels = list(names) if names else [f"x{i}" for i in range(len(model.cards))]
    if len(labels) != len(model.cards) or len(set(labels)) != len(labels):
        raise UaiError(f"variable_names must name all {len(model.cards)} variables once")
    variables = [Variable(labels[i], [str(s) for s in range(c)]) for i, c in enumerate(model.cards)]
    cpts: dict[str, Cpt] = {}
    for k, (scope, table) in enumerate(zip(model.scopes, model.tables, strict=True)):
        if not scope:
            raise UaiError(f"function {k} has an empty scope")
        child = labels[scope[-1]]
        if child in cpts:
            raise UaiError(f"two functions have {child} as their child (last) variable")
        cpts[child] = Cpt(child, [labels[v] for v in scope[:-1]], list(table))
    network = Network("uai", variables, cpts)
    try:
        network.check()
    except NetworkError as exc:
        raise UaiError(str(exc)) from None
    return network


# ------------------------------------------------------------- evidence
def _records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, (str, Path)):
        value = Path(value).read_bytes()
    out = []
    for number, line in enumerate(bytes(value).decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise UaiError(f"evidence stream line {number}: {exc}") from None
        if not isinstance(record, dict):
            raise UaiError(f"evidence stream line {number}: not an object")
        out.append(record)
    return out


def evidence_files(
    records: list[dict[str, Any]], index_of: dict[str, int], cards: list[int]
) -> tuple[list[str], list[LossItem]]:
    """One evidence line per time point of an observation stream (``observation.jsonl`` records)."""
    by_time: dict[str, dict[int, int]] = {}
    skipped: dict[str, int] = {}
    soft = 0
    for record in records:
        value = record.get("value") or {}
        factor = str(record.get("factor"))
        if factor not in index_of or value.get("type") != "categorical":
            skipped[factor] = skipped.get(factor, 0) + 1
            continue
        var, state = index_of[factor], value.get("index")
        if not isinstance(state, int) or not 0 <= state < cards[var]:
            skipped[factor] = skipped.get(factor, 0) + 1
            continue
        soft += "probabilities" in value
        by_time.setdefault(str(record.get("time")), {})[var] = state
    lines = []
    for stamp in sorted(by_time):
        pairs = sorted(by_time[stamp].items())
        lines.append(" ".join(str(x) for x in [len(pairs), *(y for p in pairs for y in p)]) + "\n")
    loss = []
    if skipped:
        loss.append(
            LossItem(
                "LOSS-UAI-EVIDENCE",
                LossSeverity.WARN,
                "records with no categorical observation variable in the network: "
                + ", ".join(f"{k} ({v})" for k, v in sorted(skipped.items())),
            )
        )
    if soft:
        loss.append(
            LossItem(
                "LOSS-UAI-EVIDENCE",
                LossSeverity.INFO,
                f"{soft} soft readings written as their index (the probabilities are not kept)",
            )
        )
    return lines, loss


# ------------------------------------------------------------ connector
def _params(opts: Options | None) -> dict[str, Any]:
    return dict(opts.params) if opts else {}


def _markov_of(graph: CIRGraph) -> UaiModel | None:
    """A MARKOV model kept from a UAI import (factors with a ``uai_scope``)."""
    if graph.metadata.get("uai_network") != "MARKOV":
        return None
    variables = graph.variables()
    index = {str(v.get("name")): i for i, v in enumerate(variables)}
    cards = [int((v.get("domain") or {}).get("size") or 0) for v in variables]
    scopes, tables = [], []
    for node in graph.distributions():
        scope = node.get("uai_scope")
        if not isinstance(scope, list) or any(s not in index for s in scope):
            continue
        scopes.append([index[s] for s in scope])
        tables.append(mapping._flat(node.get("values")) if scope else [])
    return UaiModel("MARKOV", cards, scopes, tables)


def uai_view(graph: CIRGraph) -> UaiModel:
    markov = _markov_of(graph)
    if markov is not None:
        return markov
    return from_network(mapping.network_of(graph).network)


class UaiPgmConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        return evaluate(self.manifest, request, missing_tools=[])  # pgmpy only validates

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = _params(opts)
        try:
            markov = _markov_of(cir)
            written = None if markov is not None else mapping.network_of(cir)
        except mapping.MappingError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        model = from_network(written.network) if written is not None else markov
        if model is None:  # pragma: no cover - one of the two is set
            return OperationResult.unsupported("export", self.id, "nothing to write")
        loss = LossReport(
            self.id,
            "export",
            self.claimed_level("export"),
            [_recode(i) for i in (written.loss if written else [])],
        )
        loss.add(
            LossItem(
                "LOSS-UAI-NAMES",
                LossSeverity.INFO,
                "UAI variables and values are numbered: names, state labels and the network "
                "name are not kept",
            )
        )
        names = (
            [v.name for v in written.network.variables]
            if written
            else [str(v.get("name")) for v in cir.variables()]
        )
        name = str(params.get("name") or "model.uai")
        artifacts = [Artifact(name, MEDIA_TYPE, write_uai(model))]
        stream = params.get("evidence")
        evidence_count = 0
        if stream is not None:
            try:
                records = _records(stream)
            except (UaiError, OSError) as exc:
                return OperationResult.failed("export", self.id, f"evidence: {exc}")
            index_of: dict[str, int] = {}
            for i, var in enumerate(names):
                base = var[: -len(mapping.SLICES[0])] if var.endswith(mapping.SLICES[0]) else var
                index_of.setdefault(base, i)  # slice 0 for a two-slice network
            lines, evidence_loss = evidence_files(records, index_of, model.cards)
            loss.extend(evidence_loss)
            stem = name.rsplit(".", 1)[0]
            artifacts += [
                Artifact(f"{stem}.{k}.evid", MEDIA_TYPE, line) for k, line in enumerate(lines)
            ]
            evidence_count = len(lines)
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=artifacts,
            loss=loss,
            data={
                "kind": model.kind,
                "variables": names,
                "functions": len(model.scopes),
                "evidence_files": evidence_count,
            },
        )
        return result.settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = _params(opts)
        limit = int(params.get("max_bytes") or DEFAULT_MAX_BYTES)
        if len(src.data) > limit:
            return OperationResult.refused(
                "import", self.id, [f"{src.name} is {len(src.data)} bytes; the cap is {limit}"]
            )
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        try:
            model = parse_uai(src.text())
            origin = Origin(self.id, src.hash)
            if model.kind == "MARKOV":
                graph, items = _markov_cir(model, origin, params.get("variable_names"))
            else:
                network = to_network(model, params.get("variable_names"))
                network.name = Path(src.name).stem or "uai"
                graph, items = mapping.to_cir(
                    network,
                    origin,
                    observations=params.get("observations"),
                    model_name=params.get("model_name"),
                )
                items = [_recode(i) for i in items]
        except (UaiError, ValueError) as exc:
            if isinstance(exc, mapping.MappingError):
                return OperationResult.unsupported("import", self.id, str(exc))
            result.outcome = Outcome.FAILED
            result.reasons.append(f"{src.name}: {exc}")
            result.diagnostics.append(error("GC-UAI-001", str(exc)))
            return result
        graph.metadata["uai_network"] = model.kind
        result.cir = graph
        result.loss = LossReport(self.id, "import", self.claimed_level("import"), items)
        result.diagnostics.extend(validate(graph))
        result.data = {"kind": model.kind, "variables": len(model.cards)}
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """pgmpy (pinned, leased) parses the file to the same cardinalities and tables."""
        try:
            ours = parse_uai(artifact.data.decode("utf-8"))
        except (UaiError, UnicodeDecodeError) as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        run = toolscript.run_script(
            "pgmpy", "pgmpy_check.py", ["uai", "model.uai"], {"model.uai": artifact.data}
        )
        result = OperationResult("validate_target", self.id, run.outcome)
        result.tools = run.tool
        if not run.ok or run.payload is None:
            result.reasons.append(run.reason or "pgmpy produced nothing")
            return result
        problems = compare_with_pgmpy(ours, run.payload)
        result.data = {"reader": run.payload.get("reader"), "differences": problems}
        if problems:
            result.outcome = Outcome.FAILED
            result.reasons.extend(problems)
        return result

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            view = uai_view(graph).comparable()
        except (mapping.MappingError, NetworkError) as exc:
            return {"error": str(exc)}
        if level < Level.L2:
            view.pop("distributions")
        return view


def _recode(item: LossItem) -> LossItem:
    """The shared network mapping reports ``LOSS-BIF-*``; here they are ``LOSS-UAI-*``."""
    code = item.code.replace("LOSS-BIF-", "LOSS-UAI-", 1)
    return LossItem(code, item.severity, item.detail, item.scope, item.recoverable_via)


def compare_with_pgmpy(ours: UaiModel, theirs: dict[str, Any]) -> list[str]:
    """pgmpy 1.1.2 names variables ``var_<i>``; for BAYES it reads tables child-major with
    parents in graph order (not the competition order), so BAYES tables are compared as
    multisets with the parent sets; MARKOV factors are compared exactly."""
    problems = []
    names = [f"var_{i}" for i in range(len(ours.cards))]
    if sorted(names) != theirs.get("variables"):
        problems.append(f"pgmpy reads {len(theirs.get('variables') or [])} variables")
        return problems
    if ours.kind == "BAYES":
        cpds = theirs.get("cpds") or {}
        for scope, table in zip(ours.scopes, ours.tables, strict=True):
            child = names[scope[-1]]
            other = cpds.get(child)
            if other is None:
                problems.append(f"{child}: pgmpy has no CPD")
                continue
            if sorted(other["parents"]) != sorted(names[v] for v in scope[:-1]):
                problems.append(f"{child}: parents {other['parents']} differ")
            if len(other["states"]) != ours.cards[scope[-1]]:
                problems.append(f"{child}: cardinality differs")
            if not _same(sorted(other["table"]), sorted(table)):
                problems.append(f"{child}: pgmpy read other numbers")
        return problems
    factors = theirs.get("factors") or []
    mine = sorted(
        ([names[v] for v in scope], table)
        for scope, table in zip(ours.scopes, ours.tables, strict=True)
    )
    found = sorted((f["scope"], f["values"]) for f in factors)
    if len(found) != len(mine) or any(
        a[0] != b[0] or not _same(a[1], b[1]) for a, b in zip(mine, found, strict=True)
    ):
        problems.append("pgmpy reads other factors")
    return problems


def _same(a: Sequence[float], b: Sequence[float]) -> bool:
    return len(a) == len(b) and all(
        math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(a, b, strict=True)
    )


def _markov_cir(
    model: UaiModel, origin: Origin, names: Sequence[str] | None
) -> tuple[CIRGraph, list[LossItem]]:
    labels = list(names) if names else [f"x{i}" for i in range(len(model.cards))]
    if len(labels) != len(model.cards) or len(set(labels)) != len(labels):
        raise UaiError(f"variable_names must name all {len(model.cards)} variables once")
    graph = CIRGraph()
    order = 0
    for k, (scope, table) in enumerate(zip(model.scopes, model.tables, strict=True)):
        shape = [model.cards[v] for v in scope]
        values: Any = list(table)
        for size in reversed(shape[1:]):
            values = [values[i : i + size] for i in range(0, len(values), size)]
        graph.add_node(
            Node(
                f"d:F_{k}",
                NodeKind.DISTRIBUTION,
                origin,
                {
                    "name": f"F_{k}",
                    "family": "other",
                    "normalization": "none",
                    "dtype": "float",
                    "dimensions": shape or [1],
                    "shape": shape,
                    "values": values if scope else table,
                    "uai_scope": [labels[v] for v in scope],
                    "order": order,
                },
            )
        )
        order += 1
    for i, card in enumerate(model.cards):
        graph.add_node(
            Node(
                f"v:{labels[i]}",
                NodeKind.VARIABLE,
                origin,
                {
                    "name": labels[i],
                    "role": Role.HIDDEN_STATE.value,
                    "dtype": "float",
                    "dimensions": [card, 1],
                    "domain": {"type": "categorical", "size": card},
                    "order": order,
                },
            )
        )
        order += 1
    connection = 0
    for k, scope in enumerate(model.scopes):
        for v in scope:
            graph.add_edge(
                Edge(
                    f"v:{labels[v]}",
                    f"d:F_{k}",
                    EdgeKind.DEPENDS_ON,
                    origin,
                    {
                        "gnn_op": "-",
                        "directed": False,
                        "connection": connection,
                        "group_sources": [labels[v]],
                        "group_targets": [f"F_{k}"],
                        "position": 0,
                    },
                )
            )
            connection += 1
    graph.metadata = {
        "model_name": "Markov network",
        "model_kind": "discrete",
        "model_kinds": ["structural"],
        "gnn_section": "ActInfPOMDP",
        "sections": {"Time": "Static"},
    }
    loss = [
        LossItem(
            "LOSS-UAI-UNNORMALIZED",
            LossSeverity.WARN,
            f"{len(model.scopes)} undirected potentials: unnormalized, with no conditional "
            "(A/B/D) role in GNN",
        )
    ]
    return graph, loss
