"""``eventb.machine``: Event-B machines and contexts for Rodin.

The transition support of a discrete model as a Rodin project:

* context ``C0`` (``.buc``): an enumerated carrier set per factor
  (``partition(S_s, {idle}, {busy})``) and, per factor and own action value, a
  constant relation ``T_s_a = {idle ↦ busy, ...}``, the support of ``B``;
* machine ``M0`` (``.bum``): a variable per factor typed by its set, an
  ``INITIALISATION`` from the support of ``D`` (``s :∈ {idle}``), and one event
  per joint action ``a`` moving every factor within the support:
  ``s :∈ T_s_a[{s}]`` (uncontrolled factors move in every event);
* a hierarchical statechart (``cir/statechart.py``: child regions gated by a
  parent state) becomes a refinement chain: ``M0`` holds the top region,
  ``M1`` refines it with the regions one level down, and so on. A refined
  event repeats the abstract actions and adds, for each child region ``c`` of
  parent ``p`` and composite state ``k``,
  ``c :∣ (p = k ⇒ c' ∈ T_c_a[{c}]) ∧ (¬(p = k) ⇒ c' ∈ I_c)`` (the region
  follows its transitions while the parent was in ``k``, and restarts from its
  initial states otherwise), a superposition refinement whose obligations are
  feasibility of the relations' images.

Formulas use Rodin's Unicode notation (Rodin's parser is Unicode-only).
``validate_target`` checks the files or the project archive structurally:
element and attribute names, unique internal names, identifiers, one
``INITIALISATION``, disjoint assignments to declared variables, and in an
archive the ``SEES``/``REFINES`` targets and refinement order. The structural
check runs no Event-B prover.
"""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Any

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir import sidecar
from gnn_connector.cir.chartview import chart_view
from gnn_connector.cir.factor import joint
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import probabilities_loss
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.checkers import MAX_ARTIFACT_BYTES, Mangler, Prepared, prepare
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

CORE = "org.eventb.core."
MACHINE_VERSION = "5"
CONTEXT_VERSION = "3"
MEDIA_TYPE = "application/xml"
ZIP_MEDIA_TYPE = "application/zip"
INIT = "INITIALISATION"
# Rodin's reserved words (exact case) and rossi's built-in words (any case).
RESERVED = frozenset(
    {
        "bool", "card", "dom", "finite", "inter", "max", "min", "mod", "partition", "ran",
        "union", "BOOL", "FALSE", "TRUE", "id", "pred", "prj1", "prj2", "succ", "nat",
        "nat1", "int", "pow", "pow1", "not", "or", "oftype", INIT, "C0",
    }
)  # fmt: skip
IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_LHS = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z][A-Za-z0-9_]*)*)\s*(≔|:∈|:∣)")
MAX_MEMBERS = 64
MAX_EVENTS = 4096
REQUIRED = {
    "variable": ("identifier",),
    "constant": ("identifier",),
    "carrierSet": ("identifier",),
    "invariant": ("label", "predicate"),
    "axiom": ("label", "predicate"),
    "guard": ("label", "predicate"),
    "action": ("label", "assignment"),
    "witness": ("label", "predicate"),
    "parameter": ("identifier",),
    "event": ("label", "convergence", "extended"),
    "refinesEvent": ("target",),
    "refinesMachine": ("target",),
    "seesContext": ("target",),
    "extendsContext": ("target",),
}
MACHINE_CHILDREN = {
    "refinesMachine", "seesContext", "variable", "invariant", "variant", "event",
}  # fmt: skip
CONTEXT_CHILDREN = {"extendsContext", "carrierSet", "constant", "axiom"}
EVENT_CHILDREN = {"refinesEvent", "parameter", "guard", "witness", "action"}


# ------------------------------------------------------------------ the model
@dataclass
class Var:
    """A state variable: a factor or a statechart region."""

    ident: str
    set_ident: str
    values: list[str]  # constant identifiers
    moves: list[dict[int, list[int]]]  # per own action digit: previous -> next values
    initial: list[int]
    depth: int = 0
    parent: int | None = None  # variable index
    parent_state: int | None = None
    source: str = ""  # the CIR factor


@dataclass
class Model:
    name: str
    variables: list[Var]
    events: list[str]  # one per joint action
    digits: list[list[int]]  # per event: each variable's own action digit
    relations: dict[tuple[int, int], str] = field(default_factory=dict)  # (var, digit) -> name

    @property
    def levels(self) -> int:
        return 1 + max(v.depth for v in self.variables)


def _from_support(prepared: Prepared, names: Mangler) -> Model:
    model = prepared.model
    variables = []
    for position, f in enumerate(model.factors):
        ident = prepared.factor_ids[position]  # prepare() named the factors
        set_ident = names.name("set", f"S_{ident}")
        labels = list(f.labels) if f.labels else [f"{ident}_{v}" for v in range(f.size)]
        values = [names.name(f"value:{set_ident}", label) for label in labels]
        moves: list[dict[int, list[int]]] = [{} for _ in range(f.n_actions)]
        for (prev, a), targets in prepared.successors(position).items():
            moves[a][prev] = list(targets)
        variables.append(
            Var(ident, set_ident, values, moves, prepared.initial_values(position), source=f.name)
        )
    groups = model.controls
    events, digits = [], []
    for action in joint([g.size for g in groups]) if groups else [()]:
        parts = [
            (g.labels[d] if g.labels else f"{g.name}_{d}")
            for g, d in zip(groups, action, strict=True)
        ]
        events.append(names.name("event", "_".join(parts) or "step"))
        drivers = [prepared.control_of(i) for i in range(len(model.factors))]
        digits.append([action[g] if g is not None else 0 for g in drivers])
    return Model(
        str(prepared.graph.metadata.get("model_name") or "model"), variables, events, digits
    )


def _from_chart(graph: CIRGraph, names: Mangler) -> Model:
    view = chart_view(graph)
    variables: list[Var] = []
    for region in view.regions:
        ident = names.name("variable", region.factor)
        set_ident = names.name("set", f"S_{ident}")
        labels = [
            region.names[i] if i < len(region.names) else region.labels[i]
            for i in range(region.n_states)
        ]
        values = [names.name(f"value:{set_ident}", label) for label in labels]
        moves: list[dict[int, list[int]]] = [{} for _ in view.actions]
        for prev, nxt, a in sorted(region.transitions):
            moves[a].setdefault(prev, []).append(nxt)
        depth = 0 if region.parent is None else variables[region.parent].depth + 1
        initial = region.initial if region.initial is not None else list(range(region.n_states))
        variables.append(
            Var(ident, set_ident, values, moves, initial, depth, region.parent,
                region.parent_state, region.factor)
        )  # fmt: skip
    events = [names.name("event", a) for a in view.actions]
    digits = [[a] * len(variables) for a in range(len(view.actions))]
    return Model(str(graph.metadata.get("model_name") or "model"), variables, events, digits)


# ------------------------------------------------------------------ writing
class _File:
    """A Rodin XML file under construction (internal names unique per parent)."""

    def __init__(self, root: str, version: str, comment: str) -> None:
        self.root = ET.Element(
            CORE + root,
            {CORE + "configuration": "org.eventb.core.fwd", "version": version},
        )
        if comment:
            self.root.set(CORE + "comment", comment)
        self.counts: dict[int, int] = {}

    def add(self, parent: ET.Element | None, tag: str, **attrs: str) -> ET.Element:
        parent = self.root if parent is None else parent
        n = self.counts.get(id(parent), 0)
        self.counts[id(parent)] = n + 1
        element = ET.SubElement(parent, CORE + tag, {"name": f"{tag}{n + 1}"})
        for key, value in attrs.items():
            element.set(CORE + key, value)
        return element

    def text(self) -> str:
        ET.indent(self.root, space="  ")
        body = ET.tostring(self.root, encoding="unicode")
        return '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n' + body + "\n"


def _set(values: Sequence[str]) -> str:
    return "{" + ", ".join(values) + "}"


def context(model: Model, names: Mangler, comment: str) -> str:
    out = _File("contextFile", CONTEXT_VERSION, comment)
    axiom = 0
    for var in model.variables:
        out.add(None, "carrierSet", identifier=var.set_ident)
        for value in var.values:
            out.add(None, "constant", identifier=value)
        axiom += 1
        parts = ", ".join("{" + v + "}" for v in var.values)
        out.add(
            None, "axiom", label=f"axm{axiom}", predicate=f"partition({var.set_ident}, {parts})"
        )
    for index, var in enumerate(model.variables):
        for digit, moves in enumerate(var.moves):
            name = names.name("relation", f"T_{var.ident}_{digit}")
            model.relations[(index, digit)] = name
            pairs = [
                f"{var.values[prev]} ↦ {var.values[nxt]}"
                for prev in sorted(moves)
                for nxt in moves[prev]
            ]
            out.add(None, "constant", identifier=name)
            axiom += 1
            out.add(None, "axiom", label=f"axm{axiom}", predicate=f"{name} = {_set(pairs)}")
    return out.text()


def _move(model: Model, index: int, event: int, refined: bool) -> str:
    var = model.variables[index]
    image = f"{model.relations[(index, model.digits[event][index])]}[{{{var.ident}}}]"
    if var.parent is None or not refined:
        return f"{var.ident} :∈ {image}"
    parent = model.variables[var.parent]
    state = parent.values[var.parent_state or 0]
    initial = _set([var.values[i] for i in var.initial])
    return (
        f"{var.ident} :∣ ({parent.ident} = {state} ⇒ {var.ident}' ∈ {image}) ∧ "
        f"(¬({parent.ident} = {state}) ⇒ {var.ident}' ∈ {initial})"
    )


def _init(var: Var) -> str:
    if len(var.initial) == 1:
        return f"{var.ident} ≔ {var.values[var.initial[0]]}"
    return f"{var.ident} :∈ {_set([var.values[i] for i in var.initial])}"


def machine(model: Model, level: int, names: list[str], comment: str) -> str:
    out = _File("machineFile", MACHINE_VERSION, comment)
    if level > 0:
        out.add(None, "refinesMachine", target=names[level - 1])
    out.add(None, "seesContext", target="C0")
    kept = [i for i, v in enumerate(model.variables) if v.depth <= level]
    new = [i for i in kept if model.variables[i].depth == level]
    for i in kept:
        out.add(None, "variable", identifier=model.variables[i].ident)
    for n, i in enumerate(new, start=1):
        var = model.variables[i]
        out.add(
            None, "invariant", label=f"inv{level}_{n}", predicate=f"{var.ident} ∈ {var.set_ident}"
        )
    init = out.add(None, "event", label=INIT, convergence="0", extended="false")
    for n, i in enumerate(kept, start=1):
        out.add(init, "action", label=f"act{n}", assignment=_init(model.variables[i]))
    for e, label in enumerate(model.events):
        event = out.add(None, "event", label=label, convergence="0", extended="false")
        if level > 0:
            out.add(event, "refinesEvent", target=label)
        for n, i in enumerate(kept, start=1):
            refined = model.variables[i].depth > 0
            out.add(event, "action", label=f"act{n}", assignment=_move(model, i, e, refined))
    return out.text()


def project_file(name: str) -> str:
    """The Eclipse project description Rodin keeps beside its files."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<projectDescription>\n'
        f"\t<name>{name}</name>\n\t<comment></comment>\n\t<projects>\n\t</projects>\n"
        "\t<buildSpec>\n\t\t<buildCommand>\n\t\t\t<name>org.rodinp.core.rodinbuilder</name>\n"
        "\t\t\t<arguments>\n\t\t\t</arguments>\n\t\t</buildCommand>\n\t</buildSpec>\n"
        "\t<natures>\n\t\t<nature>org.rodinp.core.rodinnature</nature>\n\t</natures>\n"
        "</projectDescription>\n"
    )


def archive(project: str, files: Mapping[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(files):
            info = zipfile.ZipInfo(f"{project}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(info, files[name])
    return buffer.getvalue()


# ------------------------------------------------------------------ structure
@dataclass
class Checked:
    kind: str  # machine | context
    labels: list[str] = field(default_factory=list)  # event labels
    variables: list[str] = field(default_factory=list)
    refines: str | None = None
    sees: list[str] = field(default_factory=list)
    refined_events: list[tuple[str, str]] = field(default_factory=list)  # (event, target)


def check_file(data: bytes, file: str) -> tuple[list[Diagnostic], Checked | None]:
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except (DefusedXmlException, ET.ParseError) as exc:
        return [error("GC-EVENTB-002", f"{file}: not well-formed or unsafe XML: {exc}")], None
    kinds = {CORE + "machineFile": "machine", CORE + "contextFile": "context"}
    if root.tag not in kinds:
        return [error("GC-EVENTB-003", f"{file}: the root is <{root.tag}>")], None
    found = Checked(kinds[root.tag])
    problems: list[Diagnostic] = []
    suffix = ".bum" if found.kind == "machine" else ".buc"
    if file.endswith((".bum", ".buc")) and not file.endswith(suffix):
        problems.append(error("GC-EVENTB-003", f"{file}: expected {suffix} for a {found.kind}"))
    allowed = MACHINE_CHILDREN if found.kind == "machine" else CONTEXT_CHILDREN

    def tag(element: ET.Element) -> str:
        return element.tag[len(CORE) :] if element.tag.startswith(CORE) else ""

    def check(element: ET.Element, children: set[str]) -> None:
        names = [c.get("name", "").strip() for c in element]
        if "" in names or len(set(names)) != len(names):
            problems.append(error("GC-EVENTB-004", f"{file}: missing or repeated internal names"))
        identifiers: set[str] = set()
        for child in element:
            kind = tag(child)
            if kind not in children:
                problems.append(
                    error("GC-EVENTB-003", f"{file}: <{child.tag}> is not allowed here")
                )
                continue
            for attribute in REQUIRED.get(kind, ()):
                if not child.get(CORE + attribute, "").strip():
                    problems.append(error("GC-EVENTB-005", f"{file}: <{kind}> without {attribute}"))
            ident = child.get(CORE + "identifier")
            if ident is not None:
                if not IDENT.fullmatch(ident) or ident in RESERVED or ident in identifiers:
                    problems.append(
                        error("GC-EVENTB-006", f"{file}: invalid or repeated identifier {ident!r}")
                    )
                identifiers.add(ident)
            if kind == "event":
                check(child, EVENT_CHILDREN)

    check(root, allowed)
    if found.kind == "machine":
        found.variables = [str(v.get(CORE + "identifier")) for v in root if tag(v) == "variable"]
        events = [e for e in root if tag(e) == "event"]
        found.labels = [str(e.get(CORE + "label")) for e in events]
        if found.labels.count(INIT) != 1:
            problems.append(error("GC-EVENTB-007", f"{file}: needs exactly one {INIT}"))
        if len(set(found.labels)) != len(found.labels):
            problems.append(error("GC-EVENTB-007", f"{file}: repeated event labels"))
        refines = [r.get(CORE + "target") for r in root if tag(r) == "refinesMachine"]
        if len(refines) > 1:
            problems.append(error("GC-EVENTB-007", f"{file}: refines several machines"))
        found.refines = refines[0] if refines else None
        found.sees = [str(s.get(CORE + "target")) for s in root if tag(s) == "seesContext"]
        declared = set(found.variables)
        for event in events:
            assigned: set[str] = set()
            label = event.get(CORE + "label")
            for child in event:
                if tag(child) == "refinesEvent":
                    found.refined_events.append(
                        (str(event.get(CORE + "label")), str(child.get(CORE + "target")))
                    )
                if tag(child) != "action":
                    continue
                assignment = child.get(CORE + "assignment", "")
                lhs = _LHS.match(assignment)
                targets = [x.strip() for x in lhs[1].split(",")] if lhs else []
                if (
                    not lhs
                    or not assignment[lhs.end() :].strip()
                    or not declared.issuperset(targets)
                ):
                    problems.append(
                        error(
                            "GC-EVENTB-008",
                            f"{file}: invalid assignment {assignment!r} in {label}",
                        )
                    )
                if len(set(targets)) != len(targets) or assigned.intersection(targets):
                    problems.append(
                        error("GC-EVENTB-008", f"{file}: overlapping assignments in {label}")
                    )
                assigned.update(targets)
            # Extended initialisations may inherit actions from the abstract event.
            inherited = found.refines and event.get(CORE + "extended") == "true"
            missing = declared - assigned
            if label == INIT and missing and not inherited:
                problems.append(
                    error("GC-EVENTB-008", f"{file}: uninitialised variables {sorted(missing)}")
                )
        if found.refined_events and found.refines is None:
            problems.append(
                error("GC-EVENTB-010", f"{file}: event refinement without a parent machine")
            )
    return problems, found


def check_archive(data: bytes) -> tuple[list[Diagnostic], dict[str, Any]]:
    problems: list[Diagnostic] = []
    files: dict[str, Checked] = {}
    directories: set[str] = set()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            members = [m for m in bundle.infolist() if not m.is_dir()]
            if len(members) > MAX_MEMBERS:
                return [error("GC-EVENTB-009", f"more than {MAX_MEMBERS} files")], {}
            for member in members:
                stem = member.filename.rsplit("/", 1)[-1]
                if not stem.endswith((".bum", ".buc")):
                    continue
                directories.add(member.filename.rpartition("/")[0])
                if member.file_size > MAX_ARTIFACT_BYTES:
                    return [error("GC-EVENTB-009", f"{stem} is too large")], {}
                found, checked = check_file(bundle.read(member), stem)
                problems += found
                if checked is not None:
                    if stem[:-4] in files:
                        problems.append(error("GC-EVENTB-004", f"repeated component {stem[:-4]}"))
                        continue
                    files[stem[:-4]] = checked
    except zipfile.BadZipFile as exc:
        return [error("GC-EVENTB-002", f"not a zip archive: {exc}")], {}
    if not files and not problems:
        problems.append(error("GC-EVENTB-003", "archive contains no .bum or .buc components"))
    if len(directories) > 1:
        problems.append(error("GC-EVENTB-010", "components span multiple project directories"))
    contexts = {n for n, c in files.items() if c.kind == "context"}
    machines = {n: c for n, c in files.items() if c.kind == "machine"}
    order: TopologicalSorter[str] = TopologicalSorter()
    for name, concrete in machines.items():
        for target in concrete.sees:
            if target not in contexts:
                problems.append(error("GC-EVENTB-010", f"{name} sees a missing context {target}"))
        if concrete.refines is not None:
            abstract = machines.get(concrete.refines)
            if abstract is None:
                problems.append(
                    error("GC-EVENTB-010", f"{name} refines a missing machine {concrete.refines}")
                )
                continue
            order.add(name, concrete.refines)
            for event, target in concrete.refined_events:
                if target not in abstract.labels:
                    problems.append(
                        error("GC-EVENTB-010", f"{name}.{event} refines a missing event {target}")
                    )
    try:
        order.prepare()
    except CycleError:
        problems.append(error("GC-EVENTB-010", "cyclic machine refinement"))
    summary = {
        "contexts": sorted(contexts),
        "machines": {n: {"variables": len(c.variables), "events": len(c.labels),
                         "refines": c.refines} for n, c in sorted(machines.items())},
    }  # fmt: skip
    return problems, summary


# ------------------------------------------------------------------ connector
class EventbMachineConnector(Connector):
    """Export: a Rodin project (context, machines, refinement chain); structural checks."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        return evaluate(self.manifest, request, missing_tools=[])

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        names = Mangler(RESERVED, case_insensitive=True)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        try:
            view = chart_view(cir)
        except SelectionError as exc:
            return OperationResult.unsupported(
                "export", self.id, f"{self.id} needs categorical hidden-state factors: {exc}"
            )
        if view.hierarchical:
            model = _from_chart(cir, names)
            loss.add(probabilities_loss())
            shown = view.shown
        else:
            prepared = prepare(self.id, cir, params, names)
            if isinstance(prepared, OperationResult):
                return prepared
            model = _from_support(prepared, names)
            loss.extend(prepared.loss)
            shown = {f"v:{f.name}" for f in prepared.model.factors}
            if prepared.model.modalities:
                loss.add(
                    LossItem(
                        "LOSS-EVENTB-OBSERVATIONS",
                        LossSeverity.WARN,
                        "A and C are dropped: Event-B machines carry the state support only",
                        recoverable_via="sidecar",
                    )
                )
        if len(model.events) > MAX_EVENTS:
            return OperationResult.refused(
                "export", self.id, [f"more than {MAX_EVENTS} joint actions"]
            )
        project = names.name("project", str(params.get("project") or model.name), prefix="")
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        machines = [f"M{level}" for level in range(model.levels)]
        header = {
            "header": "1",
            "connector": self.id,
            "cir": cir.graph_id,
            "sidecar": side.hash,
            "variables": {v.ident: v.source for v in model.variables},
        }
        comment = "gnn-connector " + json.dumps(header, sort_keys=True, separators=(",", ":"))
        files = {"C0.buc": context(model, names, comment)}
        for level, name in enumerate(machines):
            files[f"{name}.bum"] = machine(model, level, machines, comment)
        files[".project"] = project_file(project)
        others = sorted(set(cir.nodes) - shown - {n for n in cir.nodes if n.startswith("d:B")})
        if others:
            loss.add(
                LossItem(
                    "LOSS-NOT-IN-VIEW",
                    LossSeverity.INFO,
                    f"{len(others)} node(s) are not part of the machines",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        if model.levels > 1:
            loss.add(
                LossItem(
                    "LOSS-EVENTB-REFINEMENT",
                    LossSeverity.INFO,
                    f"{model.levels} statechart levels are a refinement chain "
                    f"{' < '.join(reversed(machines))}: child regions are new variables of the "
                    "refining machine (superposition)",
                )
            )
        artifacts = [
            Artifact(name, MEDIA_TYPE, text) for name, text in files.items() if name != ".project"
        ]
        artifacts.append(Artifact(f"{project}.zip", ZIP_MEDIA_TYPE, archive(project, files)))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[*artifacts, side],
            data={
                "project": project,
                "machines": machines,
                "variables": [
                    {"name": v.ident, "factor": v.source, "level": v.depth} for v in model.variables
                ],
                "events": model.events,
                "identifiers": names.table(),
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Rodin's file structure (one file) or a whole project archive (with its links)."""
        if len(artifact.data) > MAX_ARTIFACT_BYTES:
            return OperationResult.refused(
                "validate_target", self.id, [f"{artifact.name} is above {MAX_ARTIFACT_BYTES} bytes"]
            )
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if (
            artifact.name.lower().endswith(".zip")
            or artifact.media_type == ZIP_MEDIA_TYPE
            or artifact.data.startswith(b"PK")
        ):
            problems, summary = check_archive(artifact.data)
        else:
            problems, checked = check_file(artifact.data, artifact.name)
            summary = {
                "kind": checked.kind if checked else None,
                "variables": len(checked.variables) if checked else 0,
                "events": len(checked.labels) if checked else 0,
            }
        result.diagnostics.extend(problems)
        result.data["structure"] = summary
        result.data["tool"] = (
            "none: structural checks only (no Event-B prover or model checker is pinned)"
        )
        if problems:
            result.reasons.append("the files do not follow Rodin's Event-B structure")
        return result.settle()
