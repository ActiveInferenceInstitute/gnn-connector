"""PyNWB reader. Runs INSIDE the pinned ``nwb`` tool environment only.

Contract: the standard library plus ``pynwb``, ``hdmf``, ``h5py`` and ``numpy``
from ``.tools/nwb``; never imports ``gnn_connector``. Run as
``python -I child.py request.json`` in a lease (no network, scratch working
directory); prints one JSON document (``gnn-connector/nwb-tool/v1``):

* ``file``: NWB version, identifier, session description and start time,
  subject id;
* ``trials``: column names, descriptions and values (JSON scalars), when the
  file has a trials table;
* ``series``: for each requested time series, its unit, conversion, offset,
  timing (rate and starting time, or timestamps) and at most ``max_samples``
  values; only one-dimensional series are read;
* ``inventory``: every other object (acquisition, processing interfaces,
  intervals, units) by path and neurodata type, never its data.

A file with HDF5 external links is refused before PyNWB opens it.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gnn-connector/nwb-tool/v1"


def scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def external_links(path: str) -> list[str]:
    import h5py

    found: list[str] = []
    with h5py.File(path, "r") as handle:

        def visit(name: str, link: Any) -> None:
            if isinstance(link, h5py.ExternalLink):
                found.append(name)

        handle.visititems_links(visit)
        version = handle.attrs.get("nwb_version")
    if isinstance(version, bytes):
        version = version.decode()
    found.sort()
    return found + ([] if version is None else [f"@nwb_version={version}"])


def main(argv: list[str]) -> int:
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    out: dict[str, Any] = {"schema": SCHEMA}
    import pynwb

    out["pynwb"] = pynwb.__version__
    path = request["file"]
    try:
        links = external_links(path)
    except Exception as exc:
        out["read_error"] = " ".join(f"{type(exc).__name__}: {exc}".split())[:500]
        print(json.dumps(out, sort_keys=True))
        return 0
    version = next((x.split("=", 1)[1] for x in links if x.startswith("@nwb_version=")), None)
    external = [x for x in links if not x.startswith("@")]
    if external:
        out["read_error"] = f"external links refused: {external[:5]}"
        print(json.dumps(out, sort_keys=True))
        return 0
    max_samples = int(request.get("max_samples", 100_000))
    wanted = list(request.get("series") or [])
    try:
        with pynwb.NWBHDF5IO(path, "r", load_namespaces=True) as io:
            nwb = io.read()
            out["file"] = {
                "nwb_version": version,
                "identifier": nwb.identifier,
                "session_description": nwb.session_description,
                "session_start_time": nwb.session_start_time.isoformat(),
                "subject_id": nwb.subject.subject_id if nwb.subject is not None else None,
            }
            if nwb.trials is not None:
                table = nwb.trials
                columns = list(table.colnames)
                out["trials"] = {
                    "columns": columns,
                    "descriptions": {c: table[c].description for c in columns},
                    "rows": [
                        [scalar(v) for v in values]
                        for values in zip(*(table[c].data[:] for c in columns), strict=True)
                    ],
                }
            objects: dict[str, Any] = {}
            for name, item in sorted(nwb.acquisition.items()):
                objects[f"acquisition/{name}"] = item
            for module_name, module in sorted(nwb.processing.items()):
                for name, item in sorted(module.data_interfaces.items()):
                    objects[f"processing/{module_name}/{name}"] = item
            series: dict[str, Any] = {}
            for path_name in wanted:
                item = objects.get(path_name)
                if item is None or not hasattr(item, "data") or not hasattr(item, "unit"):
                    series[path_name] = {"error": "no such time series"}
                    continue
                shape = list(item.data.shape)
                if len(shape) != 1:
                    series[path_name] = {"error": "not one-dimensional", "shape": shape}
                    continue
                count = shape[0]
                data = item.data[: min(count, max_samples)]
                entry: dict[str, Any] = {
                    "unit": item.unit,
                    "conversion": float(item.conversion),
                    "offset": float(getattr(item, "offset", 0.0)),
                    "samples": count,
                    "data": [scalar(v) for v in data],
                }
                if item.timestamps is not None:
                    entry["timestamps"] = [scalar(t) for t in item.timestamps[: len(data)]]
                else:
                    entry["rate"] = float(item.rate)
                    entry["starting_time"] = float(item.starting_time or 0.0)
                series[path_name] = entry
            out["series"] = series
            inventory = {
                path_name: type(item).__name__
                for path_name, item in objects.items()
                if path_name not in wanted
            }
            for name, item in sorted((nwb.intervals or {}).items()):
                if name != "trials":
                    inventory[f"intervals/{name}"] = type(item).__name__
            if nwb.units is not None:
                inventory["units"] = type(nwb.units).__name__
            out["inventory"] = inventory
    except Exception as exc:
        out["read_error"] = " ".join(f"{type(exc).__name__}: {exc}".split())[:500]
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
