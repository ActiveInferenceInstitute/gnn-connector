"""``dmn.decision``: DMN decision tables over discrete inputs <-> deterministic CPTs (W2).

Import reads DMN 1.1-1.5 (:mod:`.parse`). Every decision whose logic is a
decision table with hit policy ``UNIQUE``, ``FIRST`` or ``PRIORITY`` and one
output clause becomes a deterministic CPT (:mod:`.tables`): its inputs are
observation variables (input data, or the outputs of required decisions), its
output an action variable, its values one-hot columns. Input entries are read
in the audited FEEL subset (:mod:`.feel`); a rule with an entry outside it is
dropped and reported (``LOSS-DMN-FEEL``), never evaluated. Other hit policies
and compound outputs are ``unsupported``; overlapping rules under ``UNIQUE``
fail the import with ``GC-DMN-003``.

Export writes DMN 1.3 for every CPT whose axes are labeled categorical
variables and whose columns are one-hot: the imported rules when they still
give the CPT, else one ``UNIQUE`` rule per input combination. The round-trip
view (L1) is the decision function of every table over its variables' labels.
"""

from __future__ import annotations

import re
from typing import Any
from xml.etree.ElementTree import Element, SubElement, indent, tostring

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.dmn import feel
from gnn_connector.connectors.dmn.feel import NULL, Literal
from gnn_connector.connectors.dmn.parse import (
    DMN13,
    GC_NS,
    Decision,
    Definitions,
    DmnError,
    Table,
    parse_dmn,
)
from gnn_connector.connectors.dmn.tables import (
    MAX_COMBINATIONS,
    SUPPORTED_HIT_POLICIES,
    CptView,
    MappedRule,
    combinations,
    cpt_views,
    evaluate,
    one_hot,
)
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/xml"
TYPE_REFS = {"string": "string", "number": "number", "boolean": "boolean"}


def safe_name(text: str, used: set[str]) -> str:
    """A GNN-style identifier for a DMN name (spaces and punctuation -> ``_``)."""
    base = re.sub(r"\W+", "_", text).strip("_") or "x"
    if base[0].isdigit():
        base = "x_" + base
    candidate, k = base, 1
    while candidate in used:
        k += 1
        candidate = f"{base}_{k}"
    used.add(candidate)
    return candidate


class _Importer:
    def __init__(self, defs: Definitions, origin: Origin, max_combinations: int) -> None:
        self.defs = defs
        self.origin = origin
        self.max_combinations = max_combinations
        self.graph = CIRGraph()
        self.loss: list[LossItem] = []
        self.diagnostics: list[Diagnostic] = []
        self.names: set[str] = set()
        self.var_of: dict[str, str] = {}  # DMN name -> CIR node id
        self.domain: dict[str, list[Literal]] = {}  # DMN name -> labels
        self.order = 0
        self.connection = 0

    # -- helpers -----------------------------------------------------------
    def lose(
        self, code: str, severity: LossSeverity, detail: str, scope: str | None = None
    ) -> None:
        self.loss.append(LossItem(code, severity, detail, scope=scope))

    def add(self, node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> Node:
        node = self.graph.add_node(Node(node_id, kind, self.origin, {**attrs, "order": self.order}))
        self.order += 1
        return node

    def connect(self, source: str, target: str) -> None:
        self.graph.add_edge(
            Edge(
                source,
                target,
                EdgeKind.DEPENDS_ON,
                self.origin,
                {
                    "gnn_op": ">",
                    "directed": True,
                    "connection": self.connection,
                    "group_sources": [self.graph.nodes[source].get("name")],
                    "group_targets": [self.graph.nodes[target].get("name")],
                    "position": 0,
                },
            )
        )
        self.connection += 1

    def variable(self, dmn_name: str, role: Role, labels: list[Literal], **extra: Any) -> str:
        name = safe_name(dmn_name, self.names)
        kinds = {x.kind for x in labels if x.kind != "null"}
        self.add(
            f"v:{name}",
            NodeKind.VARIABLE,
            {
                "name": name,
                "dmn_name": dmn_name,
                "role": role.value,
                "dimensions": [len(labels), 1],
                "dtype": "integer",
                "domain": {
                    "type": "categorical",
                    "size": len(labels),
                    "labels": [x.value for x in labels],
                },
                "dmn_type": next(iter(kinds)) if len(kinds) == 1 else "string",
                **extra,
            },
        )
        self.var_of[dmn_name] = f"v:{name}"
        self.domain[dmn_name] = labels
        return f"v:{name}"

    # -- decisions -----------------------------------------------------------
    def ordered(self) -> list[Decision] | None:
        by_id = {d.id: d for d in self.defs.decisions}
        done: list[Decision] = []
        state: dict[str, int] = {}

        def visit(decision: Decision) -> bool:
            if state.get(decision.id) == 2:
                return True
            if state.get(decision.id) == 1:
                return False
            state[decision.id] = 1
            for required in decision.required_decisions:
                if required in by_id and not visit(by_id[required]):
                    return False
            state[decision.id] = 2
            done.append(decision)
            return True

        for decision in self.defs.decisions:
            if not visit(decision):
                self.diagnostics.append(
                    error("GC-DMN-006", f"decision requirements form a cycle at {decision.id!r}")
                )
                return None
        return done

    def unsupported(self) -> str | None:
        for decision in self.defs.decisions:
            table = decision.table
            if table is None:
                continue
            if table.hit_policy not in SUPPORTED_HIT_POLICIES:
                return (
                    f"decision {decision.id}: hit policy {table.hit_policy} is not supported "
                    f"(v1 maps {', '.join(SUPPORTED_HIT_POLICIES)})"
                )
            if len(table.outputs) != 1:
                return f"decision {decision.id}: {len(table.outputs)} output clauses (v1 maps one)"
        return None

    def input_domains(self, decisions: list[Decision]) -> None:
        """Domains of inputs that no mapped decision produces: declared, boolean or used."""
        produced = {self.output_name(d) for d in decisions if d.table is not None}
        declared: dict[str, list[Literal]] = {}
        used: dict[str, list[Literal]] = {}
        booleans: set[str] = set()
        types = {i.name: i.type_ref for i in self.defs.input_data}
        for decision in decisions:
            if decision.table is None:
                continue
            for k, clause in enumerate(decision.table.inputs):
                name = clause.expression.strip()
                if name in produced or not feel.is_name(name):
                    continue
                if clause.values is not None:
                    values = feel.literal_list(clause.values)
                    if values is None:
                        self.lose(
                            "LOSS-DMN-FEEL",
                            LossSeverity.WARN,
                            f"inputValues {clause.values!r} outside the FEEL subset; "
                            "domain read from the rules",
                            decision.id,
                        )
                    elif name in declared and declared[name] != values:
                        self.diagnostics.append(
                            error("GC-DMN-005", f"input {name!r} declared with different values")
                        )
                    else:
                        declared[name] = values
                if (clause.type_ref or types.get(name)) == "boolean":
                    booleans.add(name)
                bucket = used.setdefault(name, [])
                for rule in decision.table.rules:
                    test = feel.parse_unary_tests(rule.inputs[k] if k < len(rule.inputs) else "")
                    for value in test.literals() if test else ():
                        if value not in bucket:
                            bucket.append(value)
        for data in self.defs.input_data:
            if data.name not in used:
                self.lose(
                    "LOSS-DMN-UNUSED-INPUT",
                    LossSeverity.INFO,
                    f"input data {data.name!r} is tested by no mapped table",
                    data.id,
                )
        for name, values in used.items():
            if name in declared:
                domain = declared[name]
            elif name in booleans:
                domain = [Literal("boolean", "true"), Literal("boolean", "false")]
            else:
                domain = values
                if values:
                    self.lose(
                        "LOSS-DMN-OPEN-DOMAIN",
                        LossSeverity.INFO,
                        f"input {name!r} declares no inputValues; its domain is the "
                        f"{len(values)} value(s) the rules test",
                        name,
                    )
            if not domain:
                continue  # input data no table tests: nothing to build
            if len({x.kind for x in domain}) > 1:
                self.diagnostics.append(
                    error("GC-DMN-007", f"input {name!r} mixes {sorted({x.kind for x in domain})}")
                )
                continue
            self.variable(name, Role.OBSERVATION, domain)

    def output_name(self, decision: Decision) -> str:
        table = decision.table
        clause = table.outputs[0] if table and table.outputs else None
        return (clause.name if clause else None) or decision.variable or decision.name

    def map_table(self, decision: Decision, table: Table) -> None:
        clause = table.outputs[0]
        inputs = [c.expression.strip() for c in table.inputs]
        bad = [x for x in inputs if not feel.is_name(x) or x not in self.var_of]
        if bad:
            self.lose(
                "LOSS-DMN-FEEL",
                LossSeverity.WARN,
                f"input expression(s) {bad} are not names of discrete inputs; table not mapped",
                decision.id,
            )
            return
        domains = [self.domain[x] for x in inputs]
        count = 1
        for domain in domains:
            count *= len(domain)
        if count > self.max_combinations:
            self.diagnostics.append(
                error(
                    "GC-DMN-008",
                    f"decision {decision.id}: {count} input combinations exceed "
                    f"max_combinations={self.max_combinations}",
                )
            )
            return
        rules: list[MappedRule] = []
        stored: list[dict[str, Any]] = []
        for k, rule in enumerate(table.rules):
            rule_id = rule.id or f"rule_{k + 1}"
            tests = [feel.parse_unary_tests(t) for t in rule.inputs]
            output = feel.parse_literal(rule.outputs[0], allow_null=True) if rule.outputs else None
            mapped = (
                len(rule.inputs) == len(inputs)
                and all(t is not None for t in tests)
                and output is not None
            )
            stored.append(
                {
                    "id": rule_id,
                    "inputs": list(rule.inputs),
                    "outputs": list(rule.outputs),
                    **({"annotations": rule.annotations} if rule.annotations else {}),
                    **({"description": rule.description} if rule.description else {}),
                    "mapped": mapped,
                }
            )
            if not mapped:
                self.lose(
                    "LOSS-DMN-FEEL",
                    LossSeverity.WARN,
                    "an entry is outside the audited FEEL subset; rule dropped from the CPT",
                    f"{decision.id}/{rule_id}",
                )
                continue
            rules.append(
                MappedRule(rule_id, tuple(t for t in tests if t is not None), output or NULL)
            )
        declared_out = feel.literal_list(clause.values) if clause.values else None
        if clause.values and declared_out is None:
            self.lose(
                "LOSS-DMN-FEEL",
                LossSeverity.WARN,
                f"outputValues {clause.values!r} outside the FEEL subset",
                decision.id,
            )
        if table.hit_policy == "PRIORITY" and not declared_out:
            self.diagnostics.append(
                error("GC-DMN-004", f"decision {decision.id}: PRIORITY needs outputValues")
            )
            return
        default = feel.parse_literal(clause.default, allow_null=True) if clause.default else None
        outputs, overlaps = evaluate(
            table.hit_policy, domains, rules, priority=declared_out or (), default=default
        )
        for overlap in overlaps[:5]:
            at = ", ".join(
                f"{n}={v.feel()}" for n, v in zip(inputs, overlap.combination, strict=True)
            )
            self.diagnostics.append(
                error(
                    "GC-DMN-003",
                    f"decision {decision.id}: rules {list(overlap.rules)} overlap at "
                    f"({at}) under hit policy UNIQUE",
                    span=Span(path=decision.id),
                    repair_hint="make the rules disjoint or declare hit policy FIRST or PRIORITY",
                )
            )
        if overlaps:
            return
        labels: list[Literal] = list(declared_out or [])
        for value in [r.output for r in rules] + ([default] if default else []) + outputs:
            if value not in labels:
                labels.append(value)
        null_label = NULL in labels
        name = self.output_name(decision)
        out_id = self.variable(
            name,
            Role.ACTION,
            [x for x in labels if x != NULL] + ([NULL] if null_label else []),
            dmn_null=null_label,
            description=decision.question or decision.name,
        )
        out_labels = self.domain[name]
        sizes = [len(d) for d in domains]
        values = one_hot(len(out_labels), sizes, [out_labels.index(o) for o in outputs])
        cpt_name = safe_name(f"CPT_{self.graph.nodes[out_id].get('name')}", self.names)
        cpt_id = f"d:{cpt_name}"
        self.add(
            cpt_id,
            NodeKind.DISTRIBUTION,
            {
                "name": cpt_name,
                "family": "other",
                "normalization": "column",
                "shape": [len(out_labels), *sizes],
                "values": values,
                "cpt_axes": [out_id, *(self.var_of[x] for x in inputs)],
                "description": f"decision table of {decision.name}",
                "dmn": {
                    "decision_id": decision.id,
                    "decision_name": decision.name,
                    **({"question": decision.question} if decision.question else {}),
                    "table_id": table.id,
                    "hit_policy": table.hit_policy,
                    "input_clauses": [
                        {"id": c.id, "label": c.label, "type_ref": c.type_ref} for c in table.inputs
                    ],
                    "output_clause": {
                        "id": clause.id,
                        "name": clause.name,
                        "label": clause.label,
                        "type_ref": clause.type_ref,
                        "default": clause.default,
                    },
                    "rules": stored,
                },
            },
        )
        for x in inputs:
            self.connect(self.var_of[x], cpt_id)
        self.connect(cpt_id, out_id)

    def run(self) -> CIRGraph | None:
        decisions = self.ordered()
        if decisions is None:
            return None
        self.input_domains(decisions)
        for decision in decisions:
            if decision.table is None:
                self.lose(
                    "LOSS-DMN-NON-TABLE",
                    LossSeverity.WARN,
                    f"decision logic {decision.logic} is not a decision table; not mapped",
                    decision.id,
                )
                continue
            self.map_table(decision, decision.table)
        defs = self.defs
        if defs.layout:
            self.lose("LOSS-LAYOUT", LossSeverity.INFO, "DMNDI diagram interchange discarded")
        for tag, count in sorted(defs.unmapped.items()):
            self.lose("LOSS-DMN-UNMAPPED-ELEMENT", LossSeverity.INFO, f"{count} {tag} not mapped")
        self.graph.metadata = {
            "model_name": defs.name or defs.id or "DMN decisions",
            "model_kind": "discrete",
            "dmn": {
                "definitions_id": defs.id,
                "namespace": defs.namespace,
                "version": defs.version,
            },
        }
        return self.graph


# ---------------------------------------------------------------------- export
def _text(parent: Element, tag: str, text: str) -> Element:
    element = SubElement(parent, tag)
    SubElement(element, "text").text = text
    return element


def _literal(label: str, kind: str, is_null: bool) -> str:
    if is_null:
        return "null"
    return Literal(kind if kind in feel.KINDS else "string", label).feel()


def _labels(node: Node) -> list[str]:
    return CptView.labels(node)


def _feel_labels(node: Node) -> list[str]:
    labels = _labels(node)
    kind = str(node.get("dmn_type") or "string")
    nulls = bool(node.get("dmn_null"))
    return [_literal(x, kind, nulls and i == len(labels) - 1) for i, x in enumerate(labels)]


def _stored_rules(view: CptView, dmn: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The imported rules when they still give exactly this CPT, else None."""
    rules = [r for r in dmn.get("rules") or [] if r.get("mapped")]
    hit_policy = str(dmn.get("hit_policy") or "UNIQUE")
    if hit_policy not in SUPPORTED_HIT_POLICIES or view.function is None:
        return None
    domains = [_domain(n) for n in view.inputs]
    out_domain = _domain(view.output)
    mapped = []
    for rule in rules:
        tests = [feel.parse_unary_tests(t) for t in rule["inputs"]]
        output = feel.parse_literal(rule["outputs"][0], allow_null=True)
        if len(tests) != len(domains) or output is None or any(t is None for t in tests):
            return None
        mapped.append(MappedRule(rule["id"], tuple(t for t in tests if t is not None), output))
    clause = dmn.get("output_clause") or {}
    priority = feel.literal_list(_output_values(view.output)) or []
    default = (
        feel.parse_literal(clause["default"], allow_null=True) if clause.get("default") else None
    )
    outputs, overlaps = evaluate(hit_policy, domains, mapped, priority=priority, default=default)
    if overlaps or any(o not in out_domain for o in outputs):
        return None
    if [out_domain.index(o) for o in outputs] != list(view.function):
        return None
    return rules


def _domain(node: Node) -> list[Literal]:
    out = []
    for text in _feel_labels(node):
        value = feel.parse_literal(text, allow_null=True)
        out.append(value if value is not None else Literal("string", text))
    return out


def _output_values(node: Node) -> str:
    labels = _feel_labels(node)
    if node.get("dmn_null"):
        labels = labels[:-1]
    return ",".join(labels)


def write_dmn(cir: CIRGraph, views: list[CptView], header: dict[str, str]) -> str:
    meta = cir.metadata.get("dmn") or {}
    model_name = str(cir.metadata.get("model_name") or "decisions")
    root = Element(
        "definitions",
        {
            "xmlns": DMN13,
            "xmlns:gc": GC_NS,
            "id": str(meta.get("definitions_id") or "Definitions_gnn"),
            "name": model_name,
            "namespace": str(meta.get("namespace") or "urn:gnn-connector:dmn"),
        },
    )
    SubElement(SubElement(root, "extensionElements"), "gc:cir", header)
    produced = {v.output.id: v for v in views}
    used_ids: set[str] = set()
    input_ids: dict[str, str] = {}
    for view in views:
        for node in view.inputs:
            if node.id in produced or node.id in input_ids:
                continue
            ident = safe_name(f"InputData_{node.get('name')}", used_ids)
            input_ids[node.id] = ident
            data = SubElement(root, "inputData", {"id": ident, "name": _dmn_name(node)})
            SubElement(data, "variable", {"name": _dmn_name(node), "typeRef": _type_ref(node)})
    decision_ids: dict[str, str] = {}
    for view in views:
        dmn = view.node.get("dmn") or {}
        decision_ids[view.output.id] = safe_name(
            str(dmn.get("decision_id") or f"Decision_{view.output.get('name')}"), used_ids
        )
    for view in views:
        dmn = view.node.get("dmn") or {}
        name = str(dmn.get("decision_name") or _dmn_name(view.output))
        decision = SubElement(root, "decision", {"id": decision_ids[view.output.id], "name": name})
        if dmn.get("question"):
            SubElement(decision, "question").text = str(dmn["question"])
        SubElement(
            decision,
            "variable",
            {"name": _dmn_name(view.output), "typeRef": _type_ref(view.output)},
        )
        for node in view.inputs:
            requirement = SubElement(decision, "informationRequirement")
            if node.id in produced:
                SubElement(requirement, "requiredDecision", {"href": f"#{decision_ids[node.id]}"})
            else:
                SubElement(requirement, "requiredInput", {"href": f"#{input_ids[node.id]}"})
        rules = _stored_rules(view, dmn)
        hit_policy = str(dmn.get("hit_policy") or "UNIQUE") if rules is not None else "UNIQUE"
        table_id = safe_name(
            str(dmn.get("table_id") or f"Table_{view.output.get('name')}"), used_ids
        )
        table = SubElement(decision, "decisionTable", {"id": table_id, "hitPolicy": hit_policy})
        clauses = dmn.get("input_clauses") or []
        for k, node in enumerate(view.inputs):
            stored = clauses[k] if k < len(clauses) else {}
            attrs = {"id": stored["id"]} if stored.get("id") else {}
            attrs["label"] = str(stored.get("label") or _dmn_name(node))
            clause = SubElement(table, "input", attrs)
            expr = SubElement(clause, "inputExpression", {"typeRef": _type_ref(node)})
            SubElement(expr, "text").text = _dmn_name(node)
            _text(clause, "inputValues", ",".join(_feel_labels(node)))
        out_clause = dmn.get("output_clause") or {}
        attrs = {"id": out_clause["id"]} if out_clause.get("id") else {}
        attrs.update(name=_dmn_name(view.output), typeRef=_type_ref(view.output))
        output = SubElement(table, "output", attrs)
        _text(output, "outputValues", _output_values(view.output))
        if rules is not None and out_clause.get("default"):
            _text(output, "defaultOutputEntry", str(out_clause["default"]))
        if rules is None:
            rules = _generated_rules(view)
        for rule in rules:
            element = SubElement(table, "rule", {"id": str(rule["id"])})
            if rule.get("description"):
                SubElement(element, "description").text = str(rule["description"])
            for text in rule["inputs"]:
                _text(element, "inputEntry", text)
            _text(element, "outputEntry", rule["outputs"][0])
    indent(root)
    return tostring(root, encoding="unicode", xml_declaration=True) + "\n"


def _generated_rules(view: CptView) -> list[dict[str, Any]]:
    """One UNIQUE rule per input combination with a non-null output."""
    function = view.function or ()
    out_labels = _feel_labels(view.output)
    nulls = bool(view.output.get("dmn_null"))
    rules: list[dict[str, Any]] = []
    for k, combo in enumerate(combinations([_feel_labels(n) for n in view.inputs])):
        chosen = function[k]
        if nulls and chosen == len(out_labels) - 1:
            continue
        rules.append(
            {"id": f"Rule_{len(rules) + 1}", "inputs": list(combo), "outputs": [out_labels[chosen]]}
        )
    return rules


def _dmn_name(node: Node) -> str:
    return str(node.get("dmn_name") or node.get("name") or node.id)


def _type_ref(node: Node) -> str:
    return TYPE_REFS.get(str(node.get("dmn_type") or "string"), "string")


class DmnConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            defs = parse_dmn(src.data)
        except DmnError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-DMN-001", str(exc), span=Span(src.name))]
            )
        importer = _Importer(
            defs,
            Origin(self.id, src.hash),
            int(params.get("max_combinations", MAX_COMBINATIONS)),
        )
        reason = importer.unsupported()
        if reason:
            return OperationResult.unsupported("import", self.id, reason)
        graph = importer.run()
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], diagnostics=importer.diagnostics
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), importer.loss)
        result.loss = loss
        if graph is None or importer.diagnostics:
            return result.settle()
        if not any(n.get("cpt_axes") for n in graph.nodes.values()):
            return OperationResult.unsupported(
                "import", self.id, "no decision table over discrete inputs could be mapped"
            )
        graph = self.reattach_sidecar(graph, defs.header, opts, result, loss)
        result.cir = graph
        result.data["tables"] = sum(1 for n in graph.nodes.values() if n.get("cpt_axes"))
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        views = []
        for view in cpt_views(cir):
            if view.function is None:
                loss.add(
                    LossItem(
                        "LOSS-DMN-PROBABILISTIC",
                        LossSeverity.WARN,
                        "CPT is not deterministic; a decision table cannot carry it",
                        scope=view.node.id,
                        recoverable_via="sidecar",
                    )
                )
                continue
            views.append(view)
        if not views:
            return OperationResult.unsupported(
                "export",
                self.id,
                "no deterministic CPT over labeled categorical variables (cpt_axes) in the CIR",
            )
        shown = {v.node.id for v in views} | {n.id for v in views for n in (v.output, *v.inputs)}
        others = sorted(set(cir.nodes) - shown)
        if others:
            loss.add(
                LossItem(
                    "LOSS-NOT-IN-VIEW",
                    LossSeverity.INFO,
                    f"{len(others)} node(s) are not part of a decision table",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        for view in views:
            dropped = [
                r["id"]
                for r in (view.node.get("dmn") or {}).get("rules") or []
                if not r.get("mapped")
            ]
            if dropped:
                loss.add(
                    LossItem(
                        "LOSS-DMN-FEEL",
                        LossSeverity.INFO,
                        f"{len(dropped)} rule(s) outside the FEEL subset not written",
                        scope=view.node.id,
                        recoverable_via="sidecar",
                    )
                )
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        header = sidecar.header_attributes(cir=cir.graph_id, sidecar=side.hash)
        text = write_dmn(cir, views, header)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.dmn", MEDIA_TYPE, text), side],
            data={"tables": len(views)},
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return {"tables": sorted((v.comparable() for v in cpt_views(graph)), key=repr)}
