"""SED-ML Level 1 (Versions 1-4) <-> a normalized document (plain data) <-> XML.

The reader keeps the subset this connector maps (models with
``changeAttribute`` changes, ``uniformTimeCourse``/``oneStep``/``steadyState``
simulations with their algorithm, tasks, data generators with variables,
parameters and math, and ``plot2D``/``plot3D``/``report`` outputs) as a
normalized dictionary. Everything else is listed for the loss report. The
writer prints that dictionary as SED-ML Level 1 Version 4. XML in and out
goes through :mod:`..sysbio.xml` (defusedxml) and ``xml.etree.ElementTree``.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import mathml
from gnn_connector.connectors.sysbio.xml import XmlError, child, listed, local, namespace, parse

SEDML_NS = "http://sed-ml.org/sed-ml/level1/version{}"
MATHML_NS = mathml.MATHML_NS
SBML_L3V2 = "http://www.sbml.org/sbml/level3/version2/core"
TIME_SYMBOLS = ("KISAO:0000832", "urn:sedml:symbol:time")
SIMULATIONS = ("uniformTimeCourse", "oneStep", "steadyState")
OUTPUTS = ("plot2D", "plot3D", "report")
_TARGET_ID = re.compile(r"\[@id\s*=\s*['\"]([^'\"]+)['\"]\]")
_TARGET_KIND = re.compile(r"(?:^|/)(?:\w+:)?(species|parameter|compartment|reaction)\[")


class SedmlError(ValueError):
    """Unsafe, malformed or inconsistent SED-ML."""


def target_entity(target: str | None) -> dict[str, str] | None:
    """``/sbml:sbml/.../sbml:species[@id='S']`` -> ``{"kind": "species", "id": "S"}``."""
    if not target:
        return None
    ids = _TARGET_ID.findall(target)
    kinds = _TARGET_KIND.findall(target)
    if not ids:
        return None
    out = {"id": ids[-1]}
    if kinds:
        out["kind"] = kinds[-1]
    attribute = re.search(r"/@(\w+)\s*$", target)
    if attribute:
        out["attribute"] = attribute.group(1)
    return out


def plain(element: Element) -> Element:
    """A copy with local tag names (namespaces become literal ``xmlns`` attributes)."""
    out = ET.Element(local(element.tag), {local(k): v for k, v in element.attrib.items()})
    out.text, out.tail = element.text, element.tail
    for item in element:
        out.append(plain(item))
    return out


def _math(element: Element, owner: str, skipped: list[str]) -> tuple[str | None, str | None]:
    """(infix text, MathML text) of a data generator's ``<math>``."""
    holder = child(element, "math")
    if holder is None:
        return None, None
    copy = plain(holder)
    for item in copy.iter():  # MathML trims token content; layout whitespace is not content
        item.text = (item.text or "").strip() or None
        item.tail = None
    copy.set("xmlns", MATHML_NS)
    text = ET.tostring(copy, encoding="unicode")
    try:
        return ex.to_infix(mathml.read_math(holder)), text
    except ex.ExprError as exc:
        skipped.append(f"math of {owner} kept verbatim: {exc}")
        return None, text


def _attrs(element: Element, *names: str) -> dict[str, str]:
    return {n: str(element.get(n)) for n in names if element.get(n) is not None}


def _number(element: Element, name: str, owner: str) -> float | None:
    value = element.get(name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        raise SedmlError(f"{owner}: {name} {value!r} is not a number") from None


def read(data: bytes) -> dict[str, Any]:
    """The normalized document; ``skipped`` lists what was not read."""
    try:
        root = parse(data)
    except XmlError as exc:
        raise SedmlError(str(exc)) from None
    start = re.search(rb"<(?:\w+:)?sedML\b[^>]*>", data)
    declared = (
        dict(re.findall(r'xmlns:(\w+)\s*=\s*"([^"]*)"', start.group(0).decode("utf-8", "replace")))
        if start
        else {}
    )
    ns = namespace(root.tag)
    if local(root.tag) != "sedML" or not ns.startswith("http://sed-ml.org/sed-ml/level1/version"):
        raise SedmlError("root element is not a SED-ML Level 1 <sedML>")
    version = ns.rsplit("version", 1)[-1]
    if version not in ("1", "2", "3", "4"):
        raise SedmlError(f"SED-ML Level 1 Version {version} is not known")
    skipped: list[str] = []
    known = {
        "listOfModels",
        "listOfSimulations",
        "listOfTasks",
        "listOfDataGenerators",
        "listOfOutputs",
        "notes",
        "annotation",
    }
    for element in root:
        if local(element.tag) not in known:
            skipped.append(local(element.tag))
    doc: dict[str, Any] = {
        "level": 1,
        "version": int(version),
        "models": [],
        "simulations": [],
        "tasks": [],
        "data_generators": [],
        "outputs": [],
        "namespaces": dict(sorted(declared.items())),
    }
    ids: set[str] = set()

    def claim(element: Element, what: str) -> str:
        ident = element.get("id")
        if not ident:
            raise SedmlError(f"<{what}> without an id")
        if ident in ids:
            raise SedmlError(f"duplicate id {ident!r}")
        ids.add(ident)
        return ident

    for model in listed(root, "listOfModels", "model"):
        ident = claim(model, "model")
        changes = []
        holder = child(model, "listOfChanges")
        for change in holder if holder is not None else []:
            kind = local(change.tag)
            if kind == "changeAttribute":
                changes.append(
                    {
                        "target": str(change.get("target") or ""),
                        "new_value": str(change.get("newValue") or ""),
                        "entity": target_entity(change.get("target")),
                    }
                )
            else:
                skipped.append(f"{kind} in model {ident}")
        doc["models"].append(
            {"id": ident, **_attrs(model, "name", "language", "source"), "changes": changes}
        )
    holder = child(root, "listOfSimulations")
    for sim in holder if holder is not None else []:
        kind = local(sim.tag)
        if kind not in SIMULATIONS:
            skipped.append(f"{kind} simulation {sim.get('id')}")
            continue
        ident = claim(sim, kind)
        record: dict[str, Any] = {"id": ident, "class": kind, **_attrs(sim, "name")}
        if kind == "uniformTimeCourse":
            for name in ("initialTime", "outputStartTime", "outputEndTime"):
                value = _number(sim, name, ident)
                if value is None:
                    raise SedmlError(f"uniformTimeCourse {ident} has no {name}")
                record[name] = value
            steps = sim.get("numberOfSteps") or sim.get("numberOfPoints")
            if steps is None or not steps.strip().isdigit():
                raise SedmlError(f"uniformTimeCourse {ident} needs an integer numberOfSteps")
            record["numberOfSteps"] = int(steps)
        elif kind == "oneStep":
            record["step"] = _number(sim, "step", ident)
        algorithm = child(sim, "algorithm")
        if algorithm is None:
            raise SedmlError(f"simulation {ident} has no algorithm")
        record["algorithm"] = {
            **_attrs(algorithm, "kisaoID", "name"),
            "parameters": [
                _attrs(p, "kisaoID", "name", "value")
                for p in listed(algorithm, "listOfAlgorithmParameters", "algorithmParameter")
            ],
        }
        doc["simulations"].append(record)
    holder = child(root, "listOfTasks")
    for task in holder if holder is not None else []:
        kind = local(task.tag)
        if kind != "task":
            skipped.append(f"{kind} {task.get('id')}")
            continue
        ident = claim(task, "task")
        doc["tasks"].append(
            {"id": ident, **_attrs(task, "name", "modelReference", "simulationReference")}
        )
    for generator in listed(root, "listOfDataGenerators", "dataGenerator"):
        ident = claim(generator, "dataGenerator")
        variables = []
        for variable in listed(generator, "listOfVariables", "variable"):
            vid = claim(variable, "variable")
            variables.append(
                {
                    "id": vid,
                    **_attrs(
                        variable, "name", "target", "symbol", "taskReference", "modelReference"
                    ),
                    "entity": target_entity(variable.get("target")),
                }
            )
        parameters = [
            {"id": claim(p, "parameter"), "value": _number(p, "value", ident)}
            for p in listed(generator, "listOfParameters", "parameter")
        ]
        infix, math_text = _math(generator, ident, skipped)
        doc["data_generators"].append(
            {
                "id": ident,
                **_attrs(generator, "name"),
                "variables": variables,
                "parameters": parameters,
                "math": infix,
                "mathml": math_text,
            }
        )
    holder = child(root, "listOfOutputs")
    for output in holder if holder is not None else []:
        kind = local(output.tag)
        if kind not in OUTPUTS:
            skipped.append(f"{kind} output {output.get('id')}")
            continue
        ident = claim(output, kind)
        items: list[dict[str, Any]] = []
        if kind == "report":
            for item in listed(output, "listOfDataSets", "dataSet"):
                items.append(
                    {"id": claim(item, "dataSet"), **_attrs(item, "name", "label", "dataReference")}
                )
        else:
            wrapper, tag = (
                ("listOfCurves", "curve") if kind == "plot2D" else ("listOfSurfaces", "surface")
            )
            for item in listed(output, wrapper, tag):
                items.append(
                    {
                        "id": claim(item, tag),
                        **_attrs(
                            item,
                            "name",
                            "xDataReference",
                            "yDataReference",
                            "zDataReference",
                            "type",
                        ),
                    }
                )
        doc["outputs"].append(
            {"id": ident, "class": kind, **_attrs(output, "name"), "items": items}
        )
    doc["skipped"] = sorted(set(skipped))
    check(doc)
    return doc


def check(doc: dict[str, Any]) -> None:
    """References between models, simulations, tasks, data generators and outputs."""
    models = {m["id"] for m in doc["models"]}
    sims = {s["id"] for s in doc["simulations"]}
    tasks = {t["id"] for t in doc["tasks"]}
    generators = {g["id"] for g in doc["data_generators"]}
    for task in doc["tasks"]:
        if task.get("modelReference") not in models:
            raise SedmlError(f"task {task['id']}: unknown model {task.get('modelReference')!r}")
        if task.get("simulationReference") not in sims:
            raise SedmlError(
                f"task {task['id']}: unknown simulation {task.get('simulationReference')!r}"
            )
    for generator in doc["data_generators"]:
        for variable in generator["variables"]:
            if variable.get("taskReference") and variable["taskReference"] not in tasks:
                raise SedmlError(
                    f"variable {variable['id']}: unknown task {variable['taskReference']!r}"
                )
    for output in doc["outputs"]:
        for item in output["items"]:
            for key in ("dataReference", "xDataReference", "yDataReference", "zDataReference"):
                if key in item and item[key] not in generators:
                    raise SedmlError(
                        f"{output['id']}/{item['id']}: unknown data generator {item[key]!r}"
                    )


# ------------------------------------------------------------------ writing
def _sub(parent: Element, tag: str, attrs: dict[str, Any]) -> Element:
    return ET.SubElement(parent, tag, {k: _text(v) for k, v in attrs.items() if v is not None})


def _text(value: Any) -> str:
    if isinstance(value, float):
        return repr(value) if value != int(value) or abs(value) >= 1e15 else str(int(value))
    return str(value)


def write(doc: dict[str, Any]) -> bytes:
    """SED-ML Level 1 Version 4 for a normalized document (tags unqualified, declared by
    literal ``xmlns`` attributes, so the XPath prefixes of targets stay declared)."""
    root = ET.Element("sedML", {"xmlns": SEDML_NS.format(4)})
    for prefix, uri in (doc.get("namespaces") or {}).items():
        root.set(f"xmlns:{prefix}", uri)
    root.set("level", "1")
    root.set("version", "4")
    models = ET.SubElement(root, "listOfModels")
    for model in doc["models"]:
        element = _sub(
            models, "model", {k: model.get(k) for k in ("id", "name", "language", "source")}
        )
        if model["changes"]:
            changes = ET.SubElement(element, "listOfChanges")
            for change in model["changes"]:
                _sub(
                    changes,
                    "changeAttribute",
                    {"target": change["target"], "newValue": change["new_value"]},
                )
    sims = ET.SubElement(root, "listOfSimulations")
    for sim in doc["simulations"]:
        attrs: dict[str, Any] = {"id": sim["id"], "name": sim.get("name")}
        for key in ("initialTime", "outputStartTime", "outputEndTime", "numberOfSteps", "step"):
            if sim.get(key) is not None:
                attrs[key] = sim[key]
        element = _sub(sims, sim["class"], attrs)
        algorithm = sim["algorithm"]
        algo = _sub(
            element,
            "algorithm",
            {"kisaoID": algorithm.get("kisaoID"), "name": algorithm.get("name")},
        )
        if algorithm["parameters"]:
            holder = ET.SubElement(algo, "listOfAlgorithmParameters")
            for parameter in algorithm["parameters"]:
                _sub(holder, "algorithmParameter", parameter)
    tasks = ET.SubElement(root, "listOfTasks")
    for task in doc["tasks"]:
        _sub(tasks, "task", task)
    generators = ET.SubElement(root, "listOfDataGenerators")
    for generator in doc["data_generators"]:
        element = _sub(
            generators, "dataGenerator", {"id": generator["id"], "name": generator.get("name")}
        )
        if generator["variables"]:
            holder = ET.SubElement(element, "listOfVariables")
            for variable in generator["variables"]:
                keys = ("id", "name", "symbol", "target", "taskReference", "modelReference")
                _sub(holder, "variable", {k: variable.get(k) for k in keys})
        if generator["parameters"]:
            holder = ET.SubElement(element, "listOfParameters")
            for parameter in generator["parameters"]:
                _sub(holder, "parameter", parameter)
        if generator.get("mathml"):
            element.append(plain(parse(str(generator["mathml"]).encode("utf-8"))))
            element[-1].set("xmlns", MATHML_NS)
    outputs = ET.SubElement(root, "listOfOutputs")
    for output in doc["outputs"]:
        element = _sub(outputs, output["class"], {"id": output["id"], "name": output.get("name")})
        wrapper, tag = {
            "report": ("listOfDataSets", "dataSet"),
            "plot2D": ("listOfCurves", "curve"),
            "plot3D": ("listOfSurfaces", "surface"),
        }[output["class"]]
        if output["items"]:
            holder = ET.SubElement(element, wrapper)
            for item in output["items"]:
                _sub(holder, tag, item)
    ET.indent(root)
    text: bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return text + b"\n"


def math_ci(name: str) -> str:
    """``<math><ci>name</ci></math>`` as MathML text."""
    return f'<math xmlns="{MATHML_NS}"><ci>{name}</ci></math>'
