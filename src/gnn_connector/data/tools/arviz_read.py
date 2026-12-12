"""Read an ArviZ InferenceData NetCDF file and summarize its draws, for ``arviz.posterior``.

Runs ONLY in the pinned ``arviz`` tool environment (``.tools/arviz``: netCDF4,
numpy), in a lease; never imported by GNN-Connector. Reads with netCDF4
directly: groups, variables, dimensions and attributes; nothing is decoded as
an object and nothing is unpickled.

    python -I arviz_read.py FILE GROUP[,GROUP...]

Prints one JSON document: every group with its attributes and variables
(dimensions, shape, dtype); for variables of the listed groups that have the
sample dimensions ``chain`` and ``draw`` (or ``sample``), a summary of each
element over the draws: mean, variance, sd, the 5 %, 50 % and 95 % quantiles,
and the split R-hat (Gelman et al., BDA3, 11.4; ``null`` with fewer than four
draws per chain).
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

EXIT_REFUSED = 3
EXIT_ERROR = 2
MAX_VALUES = 20_000_000  # numbers read across the file
MAX_ELEMENTS = 10_000  # summarized elements per variable
MAX_DEPTH = 8
SAMPLE_DIMS = ("chain", "draw")


class Refused(Exception):
    pass


def _plain(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")[:500]
    if isinstance(value, str):
        return value[:500]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (int, bool)):
        return value
    if isinstance(value, list):
        return [_plain(v) for v in value[:50]]
    return str(value)[:500]


def _number(x: Any) -> float | None:
    value = float(x)
    return value if math.isfinite(value) else None


def split_rhat(draws: Any) -> float | None:
    """``draws``: (chains, n) for one element."""
    import numpy as np

    n = draws.shape[1]
    half = n // 2
    if half < 2:
        return None
    parts = np.concatenate([draws[:, :half], draws[:, n - half :]], axis=0)
    means = parts.mean(axis=1)
    within = parts.var(axis=1, ddof=1).mean()
    between = half * means.var(ddof=1)
    if within <= 0:
        return 1.0 if between == 0 else None
    pooled = (half - 1) / half * within + between / half
    return _number(math.sqrt(pooled / within))


def summarize(data: Any, dims: list[str]) -> dict[str, Any] | None:
    import numpy as np

    if "chain" in dims and "draw" in dims:
        order = [dims.index("chain"), dims.index("draw")]
    elif "sample" in dims:
        order = [dims.index("sample")]
    else:
        return None
    rest = [i for i in range(len(dims)) if i not in order]
    array = np.transpose(np.asarray(data, dtype=float), order + rest)
    if len(order) == 1:
        array = array[np.newaxis, ...]
    chains, draws = array.shape[0], array.shape[1]
    element_shape = list(array.shape[2:])
    flat = array.reshape(chains, draws, -1)
    if flat.shape[2] > MAX_ELEMENTS:
        return {"skipped": f"{flat.shape[2]} elements; the cap is {MAX_ELEMENTS}"}
    pooled = flat.reshape(chains * draws, -1)
    quantiles = np.quantile(pooled, [0.05, 0.5, 0.95], axis=0)
    out = {
        "chains": chains,
        "draws": draws,
        "element_dims": [dims[i] for i in rest],
        "element_shape": element_shape,
        "mean": [_number(x) for x in pooled.mean(axis=0)],
        "variance": [_number(x) for x in pooled.var(axis=0, ddof=1)]
        if pooled.shape[0] > 1
        else [None] * pooled.shape[1],
        "q05": [_number(x) for x in quantiles[0]],
        "q50": [_number(x) for x in quantiles[1]],
        "q95": [_number(x) for x in quantiles[2]],
        "r_hat": [split_rhat(flat[:, :, k]) for k in range(flat.shape[2])],
    }
    out["sd"] = [math.sqrt(v) if v is not None and v >= 0 else None for v in out["variance"]]
    return out


def read_group(group: Any, name: str, wanted: set[str], budget: list[int]) -> dict[str, Any]:
    variables = {}
    for var_name, var in sorted(group.variables.items()):
        dims = [str(d) for d in var.dimensions]
        entry: dict[str, Any] = {
            "dims": dims,
            "shape": [int(s) for s in var.shape],
            "dtype": str(var.dtype),
            "attrs": {k: _plain(var.getncattr(k)) for k in sorted(var.ncattrs())},
        }
        if var_name in dims:  # a coordinate
            entry["coordinate"] = True
        kind = getattr(var.dtype, "kind", "O")
        if name in wanted and kind in "fiub" and not entry.get("coordinate"):
            size = math.prod(entry["shape"]) if entry["shape"] else 1
            budget[0] += size
            if budget[0] > MAX_VALUES:
                raise Refused(f"more than {MAX_VALUES} numbers in the groups read")
            var.set_auto_mask(False)
            summary = summarize(var[...], dims)
            if summary is not None:
                entry["summary"] = summary
        variables[str(var_name)] = entry
    return {
        "attrs": {k: _plain(group.getncattr(k)) for k in sorted(group.ncattrs())},
        "variables": variables,
    }


def read(path: str, wanted: set[str]) -> dict[str, Any]:
    import netCDF4

    with open(path, "rb") as handle:
        head = handle.read(8)
    if head[:4] != b"\x89HDF" and head[:3] != b"CDF":
        raise Refused("not a NetCDF file (neither HDF5- nor classic-based)")
    budget = [0]
    with netCDF4.Dataset(path, "r") as root:
        groups = {}

        def walk(group: Any, prefix: str, depth: int) -> None:
            if depth > MAX_DEPTH:
                raise Refused(f"groups nested deeper than {MAX_DEPTH}")
            for name, child in sorted(group.groups.items()):
                full = f"{prefix}{name}"
                groups[full] = read_group(child, full, wanted, budget)
                walk(child, full + "/", depth + 1)

        walk(root, "", 0)
        return {
            "format": root.data_model,
            "attrs": {k: _plain(root.getncattr(k)) for k in sorted(root.ncattrs())},
            "root_variables": sorted(str(v) for v in root.variables),
            "groups": groups,
        }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: arviz_read.py FILE GROUP[,GROUP...]", file=sys.stderr)
        return 64
    try:
        payload = read(argv[0], set(argv[1].split(",")))
    except Refused as exc:
        print(json.dumps({"refused": str(exc)}))
        return EXIT_REFUSED
    except Exception as exc:  # a malformed file: report it, never a traceback with paths
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return EXIT_ERROR
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
