"""DMN XML (1.1 to 1.5) -> decision requirements and decision tables, safely.

The decision-table schema (``tDecisionTable``, ``tInputClause``,
``tOutputClause``, ``tDecisionRule``, ``tUnaryTests``) is the same in the five
OMG namespaces below (checked against the XSDs, see docs/audits/dmn.decision.md).
Only what the connector maps is kept; everything else is counted for the loss
report. XML goes through :mod:`gnn_connector.connectors.xmlsafe`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from xml.etree.ElementTree import Element

from gnn_connector.cir import sidecar
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.xmlsafe import child, child_text, children, local, namespace

DMN_NAMESPACES = {
    "http://www.omg.org/spec/DMN/20151101/dmn.xsd": "1.1",
    "http://www.omg.org/spec/DMN/20180521/MODEL/": "1.2",
    "https://www.omg.org/spec/DMN/20191111/MODEL/": "1.3",
    "https://www.omg.org/spec/DMN/20211108/MODEL/": "1.4",
    "https://www.omg.org/spec/DMN/20230324/MODEL/": "1.5",
}
DMN13 = "https://www.omg.org/spec/DMN/20191111/MODEL/"
GC_NS = "urn:aii:gnn-connector"
EXPRESSIONS = frozenset(
    {
        "literalExpression",
        "context",
        "invocation",
        "relation",
        "list",
        "functionDefinition",
        "conditional",
        "for",
        "every",
        "some",
        "filter",
    }
)


class DmnError(ValueError):
    pass


@dataclass
class InputClause:
    id: str | None
    label: str | None
    expression: str
    type_ref: str | None
    values: str | None  # inputValues text


@dataclass
class OutputClause:
    id: str | None
    name: str | None
    label: str | None
    type_ref: str | None
    values: str | None  # outputValues text
    default: str | None  # defaultOutputEntry text


@dataclass
class Rule:
    id: str | None
    inputs: list[str]
    outputs: list[str]
    annotations: list[str] = field(default_factory=list)
    description: str | None = None


@dataclass
class Table:
    id: str | None
    hit_policy: str
    aggregation: str | None
    inputs: list[InputClause]
    outputs: list[OutputClause]
    rules: list[Rule]


@dataclass
class Decision:
    id: str
    name: str
    variable: str | None
    type_ref: str | None
    required_decisions: list[str]
    required_inputs: list[str]
    table: Table | None
    logic: str | None  # local name of a non-table decision logic element
    question: str | None = None


@dataclass
class InputData:
    id: str
    name: str
    type_ref: str | None


@dataclass
class Definitions:
    id: str | None
    name: str | None
    namespace: str | None
    version: str
    input_data: list[InputData] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    header: sidecar.Header = field(default_factory=sidecar.Header)
    unmapped: dict[str, int] = field(default_factory=dict)  # element -> count
    layout: bool = False


def _href(element: Element) -> str:
    return str(element.get("href") or "").lstrip("#")


def _type_ref(element: Element) -> str | None:
    variable = child(element, "variable")
    return variable.get("typeRef") if variable is not None else None


def _table(element: Element) -> Table:
    inputs = []
    for clause in children(element, "input"):
        expr = child(clause, "inputExpression")
        declared = child(clause, "inputValues")
        inputs.append(
            InputClause(
                clause.get("id"),
                clause.get("label"),
                (child_text(expr, "text") or "") if expr is not None else "",
                expr.get("typeRef") if expr is not None else None,
                child_text(declared, "text") if declared is not None else None,
            )
        )
    outputs = []
    for clause in children(element, "output"):
        values = child(clause, "outputValues")
        default = child(clause, "defaultOutputEntry")
        outputs.append(
            OutputClause(
                clause.get("id"),
                clause.get("name"),
                clause.get("label"),
                clause.get("typeRef"),
                child_text(values, "text") if values is not None else None,
                child_text(default, "text") if default is not None else None,
            )
        )
    rules = [
        Rule(
            rule.get("id"),
            [child_text(e, "text") or "" for e in children(rule, "inputEntry")],
            [child_text(e, "text") or "" for e in children(rule, "outputEntry")],
            [child_text(e, "text") or "" for e in children(rule, "annotationEntry")],
            child_text(rule, "description"),
        )
        for rule in children(element, "rule")
    ]
    return Table(
        element.get("id"),
        (element.get("hitPolicy") or "UNIQUE").strip(),
        element.get("aggregation"),
        inputs,
        outputs,
        rules,
    )


def parse_dmn(data: bytes) -> Definitions:
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        raise DmnError(str(exc)) from exc
    ns = namespace(root.tag)
    if local(root.tag) != "definitions" or ns not in DMN_NAMESPACES:
        raise DmnError("root element is not a DMN 1.1-1.5 definitions element")
    out = Definitions(
        root.get("id"), root.get("name"), root.get("namespace"), DMN_NAMESPACES[str(ns)]
    )

    def unmapped(tag: str) -> None:
        out.unmapped[tag] = out.unmapped.get(tag, 0) + 1

    for element in root:
        tag = local(element.tag)
        if namespace(element.tag) != ns:
            if local(element.tag) == "DMNDI":
                out.layout = True
            else:
                unmapped(tag)
            continue
        if tag == "extensionElements":
            for ext in element.iter(f"{{{GC_NS}}}cir"):
                out.header = sidecar.decode_attributes(dict(ext.attrib))
            continue
        if tag == "DMNDI":
            out.layout = True
        elif tag == "inputData":
            out.input_data.append(
                InputData(
                    str(element.get("id") or ""), str(element.get("name") or ""), _type_ref(element)
                )
            )
        elif tag == "decision":
            requirements = children(element, "informationRequirement")
            table = child(element, "decisionTable")
            logic = next(
                (local(c.tag) for c in element if local(c.tag) in EXPRESSIONS),
                None,
            )
            variable = child(element, "variable")
            for extra in ("knowledgeRequirement", "authorityRequirement"):
                for _ in children(element, extra):
                    unmapped(extra)
            out.decisions.append(
                Decision(
                    str(element.get("id") or ""),
                    str(element.get("name") or element.get("id") or ""),
                    variable.get("name") if variable is not None else None,
                    variable.get("typeRef") if variable is not None else None,
                    [_href(r) for q in requirements for r in children(q, "requiredDecision")],
                    [_href(r) for q in requirements for r in children(q, "requiredInput")],
                    _table(table) if table is not None else None,
                    None if table is not None else (logic or "none"),
                    child_text(element, "question"),
                )
            )
        else:
            unmapped(tag)
    return out
