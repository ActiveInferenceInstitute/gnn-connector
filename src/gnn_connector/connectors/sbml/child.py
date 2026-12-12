"""libSBML / libRoadRunner probe. Runs INSIDE the pinned ``sbml`` tool environment only.

Contract: the standard library plus ``libsbml`` and ``roadrunner`` from the
pinned environment (``.tools/sbml``); this file never imports
``gnn_connector`` and the connector process never imports it. It is written
into a lease's scratch directory and run as ``python -I child.py request.json``;
it prints one JSON document (``gnn-connector/sbml-tool/v1``) on stdout.

The request names the SBML file and asks for any of:

* ``convert``: ``[level, version]``, libSBML's level/version converter (the
  converted document is returned as text);
* ``consistency``: libSBML's ``checkConsistency`` (all categories, units
  included), every failure with its id, severity, category, line and message;
* ``jacobian``: libRoadRunner's full Jacobian (amount mode) at a given point
  (floating species amounts and parameter values), with the floating
  species order and their rates of change there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gnn-connector/sbml-tool/v1"


def _errors(document: Any, libsbml: Any, start: int = 0) -> list[dict[str, Any]]:
    out = []
    for index in range(start, document.getNumErrors()):
        error = document.getError(index)
        out.append(
            {
                "id": int(error.getErrorId()),
                "severity": str(error.getSeverityAsString()).lower(),
                "category": str(error.getCategoryAsString()),
                "line": int(error.getLine()),
                "message": " ".join(str(error.getMessage()).split()),
            }
        )
    return out


def main(argv: list[str]) -> int:
    import libsbml

    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    text = Path(request["model"]).read_text(encoding="utf-8")
    out: dict[str, Any] = {"schema": SCHEMA, "libsbml": libsbml.getLibSBMLDottedVersion()}
    document = libsbml.readSBMLFromString(text)
    out["read_errors"] = _errors(document, libsbml)
    out["level"], out["version"] = int(document.getLevel()), int(document.getVersion())
    if any(e["severity"] in ("error", "fatal") for e in out["read_errors"]):
        print(json.dumps(out, sort_keys=True))
        return 0
    target = request.get("convert")
    if target and [out["level"], out["version"]] != list(target):
        properties = libsbml.ConversionProperties()
        properties.setTargetNamespaces(libsbml.SBMLNamespaces(int(target[0]), int(target[1])))
        properties.addOption("strict", True)
        properties.addOption("setLevelAndVersion", True)
        before = document.getNumErrors()
        status = document.convert(properties)
        out["converted"] = {
            "status": int(status),
            "ok": status == libsbml.LIBSBML_OPERATION_SUCCESS,
            "to": [int(document.getLevel()), int(document.getVersion())],
            "messages": _errors(document, libsbml, before),
        }
        if out["converted"]["ok"]:
            text = libsbml.writeSBMLToString(document)
            out["document"] = text
    if request.get("consistency"):
        document.setConsistencyChecks(libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, True)
        before = document.getNumErrors()
        document.checkConsistency()
        out["consistency"] = _errors(document, libsbml, before)
    point = request.get("jacobian")
    if point is not None:
        import roadrunner

        out["roadrunner"] = roadrunner.__version__
        runner = roadrunner.RoadRunner(text)
        config = roadrunner.Config
        config.setValue(config.ROADRUNNER_JACOBIAN_MODE, config.ROADRUNNER_JACOBIAN_MODE_AMOUNTS)
        for name, value in sorted((point.get("parameters") or {}).items()):
            runner.setValue(name, float(value))
        species = [str(n) for n in runner.model.getFloatingSpeciesIds()]
        amounts = point.get("amounts") or {}
        for name in species:
            if name in amounts:
                runner.setValue(name, float(amounts[name]))
        base = {n: float(runner.getValue(n)) for n in species}

        def rates() -> list[float]:
            return [float(runner.getValue(n + "'")) for n in species]

        try:
            matrix = runner.getFullJacobian()
            rows, cols = list(matrix.rownames), list(matrix.colnames)
            values = [[float(v) for v in row] for row in matrix]
            method = "roadrunner getFullJacobian (amounts)"
        except RuntimeError as exc:  # libRoadRunner 2.11 fails on constant non-boundary species
            columns = []
            for name in species:
                step = 1e-6 * max(1.0, abs(base[name]))
                runner.setValue(name, base[name] + step)
                high = rates()
                runner.setValue(name, base[name] - step)
                low = rates()
                runner.setValue(name, base[name])
                columns.append([(a - b) / (2 * step) for a, b in zip(high, low, strict=True)])
            rows, cols = species, species
            values = [list(row) for row in zip(*columns, strict=True)]
            method = (
                "central differences of roadrunner amount rates (getFullJacobian: "
                + " ".join(str(exc).split())
                + ")"
            )
        out["jacobian"] = {
            "method": method,
            "rows": rows,
            "columns": cols,
            "matrix": values,
            "amounts": base,
            "rates": dict(zip(species, rates(), strict=True)),
        }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
