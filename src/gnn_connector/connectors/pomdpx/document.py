"""POMDPX XML (APPL, format version 1.0 of the PomdpX documentation): read and write.

Structure (``doc/POMDPX/pomdpx.xsd`` and ``PomdpxFileFormat-v1.0.pdf`` in
SARSOP; see docs/audits/pomdpx.appl.md)::

    <pomdpx version="0.1" id="...">
      <Description/> <Discount/>
      <Variable> StateVar(vnamePrev, vnameCurr, fullyObs) | ActionVar(vname)
                 | ObsVar(vname) | RewardVar(vname), each with ValueEnum or NumValues
      </Variable>
      InitialStateBelief / StateTransitionFunction / ObsFunction: CondProb(Var, Parent, Parameter)
      RewardFunction: Func(Var, Parent, Parameter)

A ``Parameter`` of type ``TBL`` holds ``Entry(Instance, ProbTable|ValueTable)``.
An ``Instance`` names one value per ``Parent`` variable, then per ``Var``:
a value name (``s0`` ... for ``NumValues``), an index, ``*`` (every value)
or ``-`` (every value, cycled in the table, the first ``-`` most
significant). ``ProbTable`` may be ``uniform`` or ``identity``. Later entries
override earlier ones; unspecified entries are zero. Decision diagrams
(``type="DD"``) are part of the format but not of SARSOP's parser; they are
refused here too. XML goes through ``defusedxml`` with DTDs forbidden.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element, ParseError
from xml.sax.saxutils import escape, quoteattr

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir import sidecar
from gnn_connector.cir.factor import ravel
from gnn_connector.connectors.pomdp.cassandra import number

MAX_BYTES = 32 * 1024 * 1024
MAX_ELEMENTS = 200_000
MAX_CELLS = 2_000_000
MAX_VALUES = 4096
SECTIONS = ("InitialStateBelief", "StateTransitionFunction", "ObsFunction", "RewardFunction")
KINDS = {"StateVar": "state", "ActionVar": "action", "ObsVar": "observation", "RewardVar": "reward"}
PREFIX = {"state": "s", "action": "a", "observation": "o"}
_TOKEN = re.compile(r"[^\s]+")
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


class PomdpxError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class PomdpxLimit(PomdpxError):
    """A document above the size caps, or a construct this reader does not read
    (decision diagrams): unsupported, not malformed."""


@dataclass
class Var:
    kind: str  # state | action | observation | reward
    name: str  # vname; for state variables vnamePrev
    curr: str | None = None  # vnameCurr of a state variable
    values: list[str] | None = None  # ValueEnum; None for NumValues
    size: int = 0
    fully_observed: bool = False

    def value_names(self) -> list[str]:
        """The names an Instance may use for this variable's values."""
        if self.values is not None:
            return list(self.values)
        return [f"{PREFIX.get(self.kind, 's')}{i}" for i in range(self.size)]


@dataclass
class Table:
    """One ``CondProb`` or ``Func`` with a TBL parameter, as written."""

    section: str
    var: list[str]
    parents: list[str]  # empty for ``null``
    entries: list[tuple[list[str], list[str]]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "section": self.section,
            "var": list(self.var),
            "parents": list(self.parents),
            "entries": [[list(i), list(v)] for i, v in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Table:
        return cls(
            str(data["section"]),
            [str(x) for x in data["var"]],
            [str(x) for x in data["parents"]],
            [([str(x) for x in i], [str(x) for x in v]) for i, v in data["entries"]],
        )


@dataclass
class PomdpxDocument:
    variables: list[Var]
    tables: list[Table]
    discount: float = 0.95
    description: str | None = None
    model_id: str | None = None
    header: sidecar.Header = field(default_factory=sidecar.Header)

    def of_kind(self, kind: str) -> list[Var]:
        return [v for v in self.variables if v.kind == kind]

    def lookup(self, name: str) -> Var | None:
        for v in self.variables:
            if name in (v.name, v.curr):
                return v
        return None

    def comparable(self) -> dict[str, Any]:
        return {
            "variables": [
                [v.kind, v.name, v.curr, v.values, v.size, v.fully_observed] for v in self.variables
            ],
            "tables": [t.to_dict() for t in self.tables],
        }


# --------------------------------------------------------------------- parse
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(element: Element, name: str) -> Element | None:
    return next((c for c in element if _local(c.tag) == name), None)


def _tokens(element: Element | None) -> list[str]:
    return _TOKEN.findall(element.text or "") if element is not None else []


def _variable(element: Element) -> Var:
    kind = KINDS[_local(element.tag)]
    if kind == "state":
        prev, curr = element.get("vnamePrev"), element.get("vnameCurr")
        if not prev or not curr:
            raise PomdpxError("GC-POMDPX-002", "a StateVar needs vnamePrev and vnameCurr")
        var = Var(kind, prev, curr, fully_observed=element.get("fullyObs") == "true")
    else:
        name = element.get("vname")
        if not name:
            raise PomdpxError("GC-POMDPX-002", f"a {_local(element.tag)} needs a vname")
        var = Var(kind, name)
    if kind == "reward":
        return var
    enum, count = _child(element, "ValueEnum"), _child(element, "NumValues")
    if enum is not None:
        var.values = _tokens(enum)
        var.size = len(var.values)
        if len(set(var.values)) != var.size:
            raise PomdpxError("GC-POMDPX-002", f"{var.name}: a value is listed twice")
    elif count is not None:
        text = (count.text or "").strip()
        if not text.isdigit():
            raise PomdpxError("GC-POMDPX-002", f"{var.name}: NumValues {text!r} is not a count")
        var.size = int(text)
    if var.size < 1:
        raise PomdpxError("GC-POMDPX-002", f"{var.name} has no values")
    if var.size > MAX_VALUES:
        raise PomdpxLimit("GC-POMDPX-003", f"{var.name} has {var.size} values (cap {MAX_VALUES})")
    return var


def _table(section: str, element: Element) -> Table:
    var = _tokens(_child(element, "Var"))
    parents = _tokens(_child(element, "Parent"))
    if parents == ["null"]:
        parents = []
    parameter = _child(element, "Parameter")
    if not var or parameter is None:
        raise PomdpxError("GC-POMDPX-001", f"a {_local(element.tag)} in {section} is incomplete")
    if (parameter.get("type") or "TBL") != "TBL":
        raise PomdpxLimit(
            "GC-POMDPX-005",
            f"Parameter type {parameter.get('type')!r} (decision diagrams) is not read",
        )
    table = Table(section, var, parents)
    for entry in parameter:
        if _local(entry.tag) != "Entry":
            raise PomdpxLimit("GC-POMDPX-005", f"{_local(entry.tag)} parameters are not read")
        instance = _tokens(_child(entry, "Instance"))
        values = _child(entry, "ProbTable")
        if values is None:
            values = _child(entry, "ValueTable")
        table.entries.append((instance, _tokens(values)))
    return table


def parse(data: bytes) -> PomdpxDocument:
    """Parse a POMDPX document (raises :class:`PomdpxError`)."""
    if len(data) > MAX_BYTES:
        raise PomdpxLimit("GC-POMDPX-003", f"{len(data)} bytes exceed the cap of {MAX_BYTES}")
    try:
        root = fromstring(data, forbid_dtd=True)
    except (ParseError, DefusedXmlException, ValueError) as exc:
        raise PomdpxError("GC-POMDPX-001", f"not well-formed or unsafe XML: {exc}") from exc
    if _local(root.tag) != "pomdpx":
        raise PomdpxError("GC-POMDPX-001", f"root element is {_local(root.tag)!r}, not pomdpx")
    if sum(1 for _ in root.iter()) > MAX_ELEMENTS:
        raise PomdpxLimit("GC-POMDPX-003", f"more than {MAX_ELEMENTS} elements")
    header = sidecar.Header()
    for node in root.iter():
        if isinstance(node.tag, str) and _local(node.tag) == "Description" and node.text:
            for line in node.text.splitlines():
                found = sidecar.decode_header(line)
                if found:
                    header = found
    variables: list[Var] = []
    tables: list[Table] = []
    discount_text = None
    description = None
    for child in root:
        tag = _local(child.tag)
        if tag == "Discount":
            discount_text = (child.text or "").strip()
        elif tag == "Description":
            lines = [ln for ln in (child.text or "").splitlines() if not sidecar.decode_header(ln)]
            description = "\n".join(lines).strip() or description
        elif tag == "Variable":
            variables.extend(_variable(v) for v in child if _local(v.tag) in KINDS)
        elif tag in SECTIONS:
            tables.extend(_table(tag, c) for c in child if _local(c.tag) in ("CondProb", "Func"))
        else:
            raise PomdpxError("GC-POMDPX-001", f"unexpected element {tag!r}")
    if discount_text is None or not _NUMBER.fullmatch(discount_text):
        raise PomdpxError("GC-POMDPX-001", "the document has no numeric Discount")
    discount = float(discount_text)
    if not 0.0 <= discount <= 1.0:
        raise PomdpxError("GC-POMDPX-001", f"Discount {discount} is outside [0, 1]")
    names = [n for v in variables for n in (v.name, v.curr) if n]
    if len(names) != len(set(names)):
        raise PomdpxError("GC-POMDPX-002", "two variables share a name")
    return PomdpxDocument(variables, tables, discount, description, root.get("id"), header)


# ------------------------------------------------------------- dense tables
def dense(
    doc: PomdpxDocument, table: Table, *, probabilities: bool
) -> tuple[list[Var], list[float]]:
    """The table over ``parents + var`` (row-major), entries applied in order."""
    axes: list[Var] = []
    reward = table.section == "RewardFunction"  # a Func's Instance covers its parents only
    for name in [*table.parents, *([] if reward else table.var)]:
        var = doc.lookup(name)
        if var is None or var.kind == "reward":
            raise PomdpxError("GC-POMDPX-002", f"{table.section}: unknown variable {name!r}")
        axes.append(var)
    sizes = [v.size for v in axes]
    total = math.prod(sizes) if sizes else 1
    if total > MAX_CELLS:
        raise PomdpxLimit("GC-POMDPX-003", f"{table.section}: {total} cells exceed {MAX_CELLS}")
    cells = [0.0] * total
    for instance, values in table.entries:
        if len(instance) != len(axes):
            raise PomdpxError(
                "GC-POMDPX-004",
                f"{table.section} {table.var}: an Instance has {len(instance)} values for "
                f"{len(axes)} variables",
            )
        choices: list[Sequence[int]] = []
        dashed: list[int] = []
        for position, (word, var) in enumerate(zip(instance, axes, strict=True)):
            if word in ("*", "-"):
                choices.append(range(var.size))
                if word == "-":
                    dashed.append(position)
                continue
            names = var.value_names()
            if word in names:
                choices.append([names.index(word)])
            elif word.isdigit() and int(word) < var.size:
                choices.append([int(word)])
            else:
                raise PomdpxError(
                    "GC-POMDPX-004", f"{table.section}: {word!r} is not a value of {var.name}"
                )
        dashed_sizes = [axes[i].size for i in dashed]
        expected = math.prod(dashed_sizes) if dashed else 1
        keyword = values[0] if len(values) == 1 else None
        if keyword in ("uniform", "identity"):
            if not probabilities:
                raise PomdpxError("GC-POMDPX-004", f"{keyword} is not a reward value")
            numbers: list[float] = []
        else:
            if not all(_NUMBER.fullmatch(v) for v in values) or len(values) not in (1, expected):
                raise PomdpxError(
                    "GC-POMDPX-004",
                    f"{table.section} {table.var}: {len(values)} values where {expected} "
                    "are expected",
                )
            numbers = [float(v) for v in values]
            if any(not math.isfinite(x) for x in numbers) or (
                probabilities and any(not 0.0 <= x <= 1.0 for x in numbers)
            ):
                raise PomdpxError("GC-POMDPX-004", f"{table.section}: values out of range")
        for digits in itertools.product(*choices):
            if keyword == "uniform":
                value = 1.0 / axes[-1].size
            elif keyword == "identity":
                picked = [digits[i] for i in dashed]
                value = 1.0 if len(set(picked)) == 1 else 0.0
            elif len(numbers) == 1:
                value = numbers[0]
            else:
                value = numbers[ravel([digits[i] for i in dashed], dashed_sizes)]
            cells[ravel(list(digits), sizes) if sizes else 0] = value
    return axes, cells


# --------------------------------------------------------------------- write
def _enum(var: Var) -> str:
    if var.values is None and var.size >= 2:
        return f"<NumValues>{var.size}</NumValues>"
    return f"<ValueEnum>{escape(' '.join(var.value_names()))}</ValueEnum>"


def write(doc: PomdpxDocument) -> str:
    out = ['<?xml version="1.0" encoding="UTF-8"?>']
    model_id = f" id={quoteattr(doc.model_id)}" if doc.model_id else ""
    out.append(f'<pomdpx version="0.1"{model_id}>')
    description = [*sidecar_lines(doc.header), *([doc.description] if doc.description else [])]
    if description:
        out.append(f"<Description>{escape(chr(10).join(description))}</Description>")
    out.append(f"<Discount>{number(doc.discount)}</Discount>")
    out.append("<Variable>")
    for var in doc.variables:
        if var.kind == "state":
            observed = "true" if var.fully_observed else "false"
            out.append(
                f"  <StateVar vnamePrev={quoteattr(var.name)} vnameCurr={quoteattr(str(var.curr))} "
                f'fullyObs="{observed}">{_enum(var)}</StateVar>'
            )
        elif var.kind == "reward":
            out.append(f"  <RewardVar vname={quoteattr(var.name)}/>")
        else:
            tag = "ActionVar" if var.kind == "action" else "ObsVar"
            out.append(f"  <{tag} vname={quoteattr(var.name)}>{_enum(var)}</{tag}>")
    out.append("</Variable>")
    for section in SECTIONS:
        tables = [t for t in doc.tables if t.section == section]
        if not tables:
            continue
        out.append(f"<{section}>")
        element = "Func" if section == "RewardFunction" else "CondProb"
        values = "ValueTable" if section == "RewardFunction" else "ProbTable"
        for table in tables:
            out.append(f"  <{element}>")
            out.append(f"    <Var>{escape(' '.join(table.var))}</Var>")
            out.append(f"    <Parent>{escape(' '.join(table.parents) or 'null')}</Parent>")
            out.append('    <Parameter type="TBL">')
            for instance, numbers in table.entries:
                out.append(
                    f"      <Entry><Instance>{escape(' '.join(instance))}</Instance>"
                    f"<{values}>{escape(' '.join(numbers))}</{values}></Entry>"
                )
            out.append("    </Parameter>")
            out.append(f"  </{element}>")
        out.append(f"</{section}>")
    out.append("</pomdpx>")
    return "\n".join(out) + "\n"


def sidecar_lines(header: sidecar.Header) -> list[str]:
    if not header:
        return []
    fields = {k: v for k, v in header.items() if k != "v"}
    return [sidecar.header_fields(**fields)]
