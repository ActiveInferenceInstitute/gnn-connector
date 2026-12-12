"""``uppaal.xml``: the transition support of a GNN model as an UPPAAL timed automaton (XML).

UPPAAL is free for academic use but not open source, so no UPPAAL binary is
integrated (license decision in ``docs/audits/uppaal.xml.md``); the export
follows the published flat XML layout (the ``flat-1_1`` DTD) and
``validate_target`` checks that layout structurally, parsing with DTDs and
entities forbidden.

One template ``Model`` whose locations are the joint states of the support LTS
(for a single-factor model, exactly that factor's values) and whose
transitions are its support edges; each transition assigns the joint action to
global ``int`` variables (one per control group). Declared durations (option
``durations``: a state predicate with ``min``/``max`` time units) become a
template clock ``x``, location invariants ``x <= max``, guards ``x >= min``
and a reset ``x = 0`` on every transition. Several initial states are reached
from a ``start`` location that time cannot stay in (``x <= 0``)::

    <nta>
      <declaration>int[0,2] u;</declaration>
      <template><name>Model</name><declaration>clock x;</declaration>
        <location id="id0"><name>idle</name><label kind="invariant">x &lt;= 30</label></location>
        <init ref="id0"/>
        <transition><source ref="id0"/><target ref="id1"/>
          <label kind="guard">x &gt;= 2</label><label kind="assignment">u = 1, x = 0</label>
        </transition>
      </template>
      <system>system Model;</system>
    </nta>
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir.factor import unravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import (
    MAX_ARTIFACT_BYTES,
    Mangler,
    PredicateError,
    Prepared,
    comment_safe,
    header_line,
    parse_predicate,
    prepare,
)
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/xml"
DOCTYPE = (
    "<!DOCTYPE nta PUBLIC '-//Uppaal Team//DTD Flat System 1.1//EN' "
    "'http://www.it.uu.se/research/group/darts/uppaal/flat-1_1.dtd'>"
)
_DOCTYPE = re.compile(r"<!DOCTYPE\s+nta\s+PUBLIC\s+'[^'\[\]<>]*'\s+'[^'\[\]<>]*'\s*>")
LABEL_KINDS = frozenset(
    {"invariant", "guard", "synchronisation", "assignment", "select", "comments"}
)
# Content models of the flat-1_1 DTD (element: allowed child sequence).
CONTENT = {
    "nta": r"(imports )?(declaration )?(template )+(instantiation )?system ",
    "template": r"name (parameter )?(declaration )?(location )*(init )?(transition )*",
    "location": r"(name )?(label )*(urgent )?(committed )?",
    "transition": r"source target (label )*(nail )*",
}
# UPPAAL's C-like keywords and types, and the generator's names.
RESERVED = frozenset(
    {
        "int", "bool", "clock", "chan", "const", "urgent", "broadcast", "commit", "committed",
        "true", "false", "for", "while", "do", "if", "else", "return", "typedef", "struct",
        "system", "process", "state", "trans", "init", "select", "guard", "sync", "assign",
        "imply", "and", "or", "not", "deadlock", "meta", "void", "double", "scalar", "forall",
        "exists", "sum", "priority", "default", "switch", "case", "break", "continue",
        "Model", "x", "start",
    }
)  # fmt: skip
GRID, COLUMNS = 220, 4


class UppaalXmlConnector(Connector):
    """Export: UPPAAL flat XML; validate_target: structural checks only (no UPPAAL run)."""

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED)
        prepared = prepare(self.id, cir, params, names)
        if isinstance(prepared, OperationResult):
            return prepared
        try:
            timing = durations(prepared, params.get("durations") or [])
        except PredicateError as exc:
            return OperationResult.failed(
                "export", self.id, str(exc), [error("GC-UPPAAL-001", str(exc))]
            )
        text, queries = render(prepared, timing, self.id, self.manifest.version)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(prepared.loss)
        if not timing:
            loss.add(
                LossItem(
                    "LOSS-UPPAAL-UNTIMED",
                    LossSeverity.INFO,
                    "no durations declared: the automaton has no clock constraints",
                )
            )
        if len(prepared.model.factors) > 1:
            loss.add(
                LossItem(
                    "LOSS-UPPAAL-PRODUCT",
                    LossSeverity.INFO,
                    f"{len(prepared.model.factors)} factors are one template over joint states, "
                    "not a network of factor templates",
                )
            )
        if prepared.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-UPPAAL-OBSERVATIONS",
                    LossSeverity.WARN,
                    "A and C are dropped: locations carry hidden states only",
                )
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.xml", MEDIA_TYPE, text)],
            data={"identifiers": names.table(), "queries": queries, "durations": timing},
        ).settle()

    # ------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        """The flat XML layout: content models, unique ids, references, label kinds."""
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if len(artifact.data) > MAX_ARTIFACT_BYTES:
            return OperationResult.refused(
                "validate_target", self.id, [f"{artifact.name} is above {MAX_ARTIFACT_BYTES} bytes"]
            )
        problems, summary = check_structure(artifact.data)
        result.diagnostics.extend(problems)
        result.data["structure"] = summary
        result.data["tool"] = (
            "none: UPPAAL is not open source; the layout is checked against the flat-1_1 DTD"
        )
        if problems:
            result.reasons.append("the XML does not follow the UPPAAL flat layout")
        return result.settle()


# ------------------------------------------------------------------ durations
def durations(prepared: Prepared, raw: Sequence[Any]) -> dict[int, dict[str, int]]:
    """Per LTS state: the tightest ``min`` and ``max`` of every duration matching it."""
    out: dict[int, dict[str, int]] = {}
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping) or "when" not in item:
            raise PredicateError(f"duration {i + 1}: expected {{when, min, max}}")
        pred = parse_predicate(
            item["when"], prepared.model, prepared.lts, ident=f"duration_{i + 1}", kind="duration"
        )
        low, high = item.get("min"), item.get("max")
        if low is None and high is None:
            raise PredicateError(f"duration {i + 1}: give min, max or both")
        if low is not None and high is not None and int(low) > int(high):
            raise PredicateError(f"duration {i + 1}: min {low} is above max {high}")
        for state in pred.states(prepared.lts):
            cell = out.setdefault(state, {})
            if low is not None:
                cell["min"] = max(cell.get("min", 0), int(low))
            if high is not None:
                cell["max"] = min(cell.get("max", int(high)), int(high))
    return out


# ------------------------------------------------------------------ rendering
def _sub(parent: ET.Element, tag: str, text: str | None = None, **attrs: str) -> ET.Element:
    node = ET.SubElement(parent, tag, attrs)
    if text is not None:
        node.text = text
    return node


def render(
    prepared: Prepared, timing: Mapping[int, Mapping[str, int]], connector: str, version: str
) -> tuple[str, list[dict[str, str]]]:
    """The XML document and the queries one would ask UPPAAL (not part of the XML)."""
    names, model, lts = prepared.names, prepared.model, prepared.lts
    cids = prepared.control_ids
    location_names = [
        names.name("location", "_".join(lts.state_labels[s].split("|")), prefix="L_")
        for s in range(lts.n_states)
    ]
    header = prepared.header(connector, locations=location_names)
    root = ET.Element("nta")
    globals_ = [f"// {header_line(header)}"]
    globals_.append(
        f"// Generated by GNN-Connector {connector} {version} from {prepared.model_name!r} "
        f"({prepared.graph.graph_id}); regenerate it, do not edit it."
    )
    for g, (cid, control) in enumerate(zip(cids, model.controls, strict=True)):
        labels = ", ".join(f"{v} = {prepared.action_label(g, v)}" for v in range(control.size))
        globals_.append(
            f"int[0,{control.size - 1}] {cid}; // {comment_safe(control.name)}: {labels}"
        )
    _sub(root, "declaration", "\n".join(globals_))
    template = _sub(root, "template")
    _sub(template, "name", "Model", x="0", y="-40")
    initial = list(lts.initial)
    timed = bool(timing) or len(initial) > 1
    if timed:
        _sub(template, "declaration", "clock x;")
    ids = {s: f"id{s}" for s in range(lts.n_states)}
    for s in range(lts.n_states):
        x, y = GRID * (s % COLUMNS), GRID * (s // COLUMNS)
        location = _sub(template, "location", id=ids[s], x=str(x), y=str(y))
        _sub(location, "name", location_names[s], x=str(x - 20), y=str(y - 30))
        if "max" in timing.get(s, {}):
            _sub(
                location,
                "label",
                f"x <= {timing[s]['max']}",
                kind="invariant",
                x=str(x - 20),
                y=str(y + 15),
            )
    start = None
    if len(initial) > 1:
        start = "id_start"
        location = _sub(template, "location", id=start, x="-220", y="0")
        _sub(location, "name", "start", x="-240", y="-30")
        _sub(location, "label", "x <= 0", kind="invariant", x="-240", y="15")
    _sub(template, "init", ref=start or ids[initial[0]])
    if start is not None:
        for s in initial:
            transition = _sub(template, "transition")
            _sub(transition, "source", ref=start)
            _sub(transition, "target", ref=ids[s])
    for s, a, t in lts.transitions:
        transition = _sub(template, "transition")
        _sub(transition, "source", ref=ids[s])
        _sub(transition, "target", ref=ids[t])
        low = timing.get(s, {}).get("min")
        if low:
            _sub(transition, "label", f"x >= {low}", kind="guard")
        assignments = []
        if cids:
            digits = unravel(a, lts.action_radices)
            assignments += [f"{cid} = {d}" for cid, d in zip(cids, digits, strict=True)]
        if timed:
            assignments.append("x = 0")
        if assignments:
            _sub(transition, "label", ", ".join(assignments), kind="assignment")
    _sub(root, "system", "system Model;")
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    queries = [{"formula": "A[] not deadlock", "comment": "deadlock freedom"}]
    for pred in prepared.goal:
        states = " || ".join(f"Model.{location_names[s]}" for s in pred.states(lts)) or "false"
        queries.append({"formula": f"E<> ({states})", "comment": f"goal {pred.text}"})
    for pred in prepared.forbid:
        states = " || ".join(f"Model.{location_names[s]}" for s in pred.states(lts)) or "false"
        queries.append({"formula": f"A[] not ({states})", "comment": f"forbid {pred.text}"})
    return f'<?xml version="1.0" encoding="utf-8"?>\n{DOCTYPE}\n{body}\n', queries


# ------------------------------------------------------------------ structure
def check_structure(data: bytes) -> tuple[list[Diagnostic], dict[str, Any]]:
    """Parse safely (the UPPAAL DOCTYPE line is dropped, any other DTD refused) and check
    the flat layout: content models, unique ids, references, label kinds."""
    text = data.decode("utf-8", "replace")
    text = _DOCTYPE.sub("", text, count=1)
    try:
        root = fromstring(
            text.encode("utf-8"), forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except (DefusedXmlException, ET.ParseError) as exc:
        return [error("GC-UPPAAL-002", f"not well-formed or unsafe XML: {exc}")], {}
    problems: list[Diagnostic] = []

    def content(node: ET.Element) -> None:
        pattern = CONTENT.get(node.tag)
        if pattern is not None:
            sequence = "".join(f"{child.tag} " for child in node)
            if not re.fullmatch(pattern, sequence):
                problems.append(
                    error(
                        "GC-UPPAAL-003",
                        f"<{node.tag}> children {sequence.split()} break the layout",
                    )
                )
        for child in node:
            content(child)

    if root.tag != "nta":
        return [error("GC-UPPAAL-003", f"the root is <{root.tag}>, not <nta>")], {}
    content(root)
    summary: dict[str, Any] = {"templates": []}
    for template in root.findall("template"):
        ids = [loc.get("id") for loc in template.findall("location")]
        known = set(ids)
        name = (template.findtext("name") or "").strip()
        if len(known) != len(ids) or None in known:
            problems.append(
                error("GC-UPPAAL-004", f"template {name}: missing or repeated location ids")
            )
        refs = [i.get("ref") for i in template.findall("init")]
        refs += [
            e.get("ref")
            for t in template.findall("transition")
            for e in t
            if e.tag in ("source", "target")
        ]
        for ref in refs:
            if ref not in known:
                problems.append(
                    error("GC-UPPAAL-004", f"template {name}: reference {ref!r} to no location")
                )
        for label in template.iter("label"):
            if label.get("kind") not in LABEL_KINDS:
                problems.append(
                    error("GC-UPPAAL-005", f"template {name}: label kind {label.get('kind')!r}")
                )
        summary["templates"].append(
            {
                "name": name,
                "locations": len(ids),
                "transitions": len(template.findall("transition")),
                "clocks": "clock" in (template.findtext("declaration") or ""),
            }
        )
    system = (root.findtext("system") or "").strip()
    declared = {t["name"] for t in summary["templates"]}
    if not re.search(r"\bsystem\b", system) or not any(n and n in system for n in declared):
        problems.append(error("GC-UPPAAL-006", "the system declaration names no template"))
    return problems, summary
