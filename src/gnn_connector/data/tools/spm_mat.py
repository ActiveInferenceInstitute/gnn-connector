"""MAT-file reader and writer for ``spm.mdp``. Runs ONLY in the pinned ``spm`` tool
environment (``.tools/spm``: numpy, scipy, h5py), in a lease; never imported by
GNN-Connector.

    python -I spm_mat.py read FILE      one JSON document on stdout: the file's variables
    python -I spm_mat.py write SPEC     write the variables of SPEC (JSON) as a MAT v5 file,
                                        load it back, print the file (base64) and the check

Values are a JSON tree, the same in both directions:

* ``{"t": "array", "class": C, "shape": [...], "data": nested lists}``: numeric
  or logical arrays in MATLAB dimension order (``data`` is C-order nested, so
  ``data[i][j]`` is MATLAB's ``X(i+1, j+1)``); sparse matrices are densified
  (``"sparse": true``); non-finite numbers are the strings ``"NaN"``,
  ``"Infinity"`` and ``"-Infinity"``; complex arrays are ``opaque``;
* ``{"t": "char", "value": str}`` (a char matrix is a list of rows);
* ``{"t": "cell", "shape": [...], "items": [...]}``, items in MATLAB linear
  (column-major) order, so ``items[g-1]`` is ``X{g}``;
* ``{"t": "struct", "shape": [...], "fields": {...}}`` for a scalar struct, or
  ``"items": [{...}, ...]`` (column-major) for a struct array;
* ``{"t": "opaque", "class": ...}`` for function handles, objects and anything
  else: never evaluated, never decoded.

MAT v5 files are read with ``scipy.io.loadmat``; MAT v7.3 (HDF5) files with
h5py, following the layout MATLAB writes (``MATLAB_class`` attributes, cell
arrays as object references into ``#refs#``, dimensions reversed). Writing is
MAT v5 only (``scipy.io.savemat``, uncompressed); the 116-byte header text is
replaced by a fixed one so the same variables give the same bytes.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import sys
from typing import Any

import numpy as np

MAX_ELEMENTS = 5_000_000  # numbers across the whole file
MAX_DEPTH = 32
HEADER = b"MATLAB 5.0 MAT-file, written by GNN-Connector spm.mdp with scipy.io (MAT v5)"
EXIT_REFUSED = 3
EXIT_ERROR = 2


class Refused(Exception):
    pass


class Budget:
    def __init__(self) -> None:
        self.elements = 0

    def spend(self, count: int) -> None:
        self.elements += int(count)
        if self.elements > MAX_ELEMENTS:
            raise Refused(f"more than {MAX_ELEMENTS} numbers in the file")


def _number(x: Any) -> Any:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    value = float(x)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _nested(array: np.ndarray) -> Any:
    if array.ndim == 0:
        return _number(array.item())
    return [_nested(array[i]) for i in range(array.shape[0])]


# numpy dtype -> MATLAB class (MAT v7.3 files name the class themselves)
CLASSES = {"bool": "logical", "float64": "double", "float32": "single"}


def _array(array: np.ndarray, budget: Budget, matlab_class: str | None = None) -> dict[str, Any]:
    budget.spend(array.size)
    if np.iscomplexobj(array):
        return {"t": "opaque", "class": "complex"}
    if array.dtype.kind not in "biuf":
        return {"t": "opaque", "class": str(array.dtype)}
    cls = matlab_class or CLASSES.get(array.dtype.name, array.dtype.name)
    return {"t": "array", "class": cls, "shape": list(array.shape), "data": _nested(array)}


# ------------------------------------------------------------------ MAT v5
def _from_v5(value: Any, budget: Budget, depth: int = 0) -> Any:
    from scipy import sparse
    from scipy.io import matlab

    if depth > MAX_DEPTH:
        raise Refused(f"values nested deeper than {MAX_DEPTH}")
    if sparse.issparse(value):
        out = _array(np.asarray(value.todense()), budget)
        out["sparse"] = True
        return out
    if isinstance(value, (matlab.MatlabFunction, matlab.MatlabOpaque)):
        return {"t": "opaque", "class": "function_handle"}
    if isinstance(value, matlab.MatlabObject):
        return {"t": "opaque", "class": str(getattr(value, "classname", "object"))}
    if isinstance(value, str):
        return {"t": "char", "value": value}
    if isinstance(value, np.ndarray):
        if value.dtype.names is not None:  # struct (array)
            items = [
                {name: _from_v5(record[name], budget, depth + 1) for name in value.dtype.names}
                for record in value.flatten(order="F")
            ]
            if value.size == 1:
                return {"t": "struct", "shape": list(value.shape), "fields": items[0]}
            return {"t": "struct", "shape": list(value.shape), "items": items}
        if value.dtype.kind == "O":
            return {
                "t": "cell",
                "shape": list(value.shape),
                "items": [_from_v5(v, budget, depth + 1) for v in value.flatten(order="F")],
            }
        if value.dtype.kind == "U":
            rows = ["".join(r) for r in np.atleast_2d(value)] if value.size else [""]
            return {"t": "char", "value": rows[0] if len(rows) == 1 else rows}
        return _array(value, budget)
    if isinstance(value, (int, float, bool, np.generic)):
        return _array(np.asarray(value), budget)
    return {"t": "opaque", "class": type(value).__name__}


def read_v5(data: bytes) -> dict[str, Any]:
    from scipy.io import loadmat

    budget = Budget()
    raw = loadmat(io.BytesIO(data), squeeze_me=False, chars_as_strings=True, mat_dtype=False)
    variables = {
        name: _from_v5(value, budget) for name, value in raw.items() if not name.startswith("__")
    }
    header = raw.get("__header__", b"")
    return {
        "format": "v5",
        "header": header.decode("latin-1") if isinstance(header, bytes) else str(header),
        "variables": variables,
    }


# ---------------------------------------------------------------- MAT v7.3
def _attr(node: Any, key: str) -> str | None:
    value = node.attrs.get(key)
    if value is None:
        return None
    return value.decode("ascii", "replace") if isinstance(value, bytes) else str(value)


def _from_h5(node: Any, h5: Any, budget: Budget, depth: int = 0) -> Any:
    import h5py

    if depth > MAX_DEPTH:
        raise Refused(f"values nested deeper than {MAX_DEPTH}")
    cls = _attr(node, "MATLAB_class")
    if isinstance(node, h5py.Group):
        if cls not in (None, "struct"):
            return {"t": "opaque", "class": cls}
        order = node.attrs.get("MATLAB_fields")
        names = (
            ["".join(c.decode() if isinstance(c, bytes) else str(c) for c in f) for f in order]
            if order is not None
            else sorted(node.keys())
        )
        fields = {}
        for name in names:
            if name not in node:
                continue
            child = node[name]
            if (
                isinstance(child, h5py.Dataset)
                and child.dtype == h5py.ref_dtype
                and _attr(child, "MATLAB_class") != "cell"
            ):
                return {"t": "opaque", "class": "struct array"}
            fields[name] = _from_h5(child, h5, budget, depth + 1)
        return {"t": "struct", "shape": [1, 1], "fields": fields}
    if node.attrs.get("MATLAB_empty"):
        dims = [int(d) for d in np.asarray(node[()]).ravel()][::-1]
        if cls == "char":
            return {"t": "char", "value": ""}
        if cls == "cell":
            return {"t": "cell", "shape": dims, "items": []}
        return {"t": "array", "class": cls or "double", "shape": dims, "data": []}
    if cls == "cell" or node.dtype == h5py.ref_dtype:
        refs = np.asarray(node[()])
        shape = list(refs.shape[::-1])
        items = [_from_h5(h5[ref], h5, budget, depth + 1) for ref in refs.ravel(order="C")]
        return {"t": "cell", "shape": shape, "items": items}
    if cls in ("function_handle", "object") or (cls or "").startswith("matlab."):
        return {"t": "opaque", "class": cls}
    raw = np.asarray(node[()])
    if raw.dtype.names is not None:  # complex numbers are stored as (real, imag)
        return {"t": "opaque", "class": "complex"}
    array = raw.T
    if cls == "char":
        budget.spend(array.size)
        rows = ["".join(chr(int(c)) for c in row) for row in np.atleast_2d(array)]
        return {"t": "char", "value": rows[0] if len(rows) == 1 else rows}
    if cls == "logical":
        return _array(array.astype(bool), budget, "logical")
    return _array(array, budget, cls)


def read_v73(data: bytes) -> dict[str, Any]:
    import h5py

    budget = Budget()
    with h5py.File(io.BytesIO(data), "r") as h5:
        variables = {
            name: _from_h5(h5[name], h5, budget) for name in h5 if not name.startswith("#")
        }
    return {
        "format": "v7.3",
        "header": data[:116].decode("latin-1").rstrip(" \x00"),
        "variables": variables,
    }


def read(data: bytes) -> dict[str, Any]:
    if len(data) < 128:
        raise Refused("not a MAT file: shorter than the 128-byte header")
    if data[:4] == b"\x00\x00\x00\x00":
        raise Refused("MAT v4 files are not supported")
    if data[126:128] == b"IM" and data[124:126] == b"\x00\x02":
        return read_v73(data)
    if data[512:520] == b"\x89HDF\r\n\x1a\n":
        return read_v73(data)
    return read_v5(data)


# ------------------------------------------------------------------ write
def _to_py(value: dict[str, Any]) -> Any:
    kind = value["t"]
    if kind == "array":
        dtype = bool if value.get("class") == "logical" else np.float64
        array = np.asarray(value["data"], dtype=dtype)
        return array.reshape(value["shape"])
    if kind == "char":
        return str(value["value"])
    if kind == "cell":
        shape = value["shape"]
        out = np.empty(int(np.prod(shape)), dtype=object)
        for index, item in enumerate(value["items"]):
            out[index] = _to_py(item)
        return out.reshape(shape, order="F")
    if kind == "struct":
        return {name: _to_py(item) for name, item in value["fields"].items()}
    raise Refused(f"cannot write a {kind!r} value")


def _same(a: Any, b: dict[str, Any]) -> bool:
    if b["t"] == "array":
        return (
            isinstance(a, dict)
            and a.get("t") == "array"
            and a["shape"] == b["shape"]
            and np.array_equal(
                np.asarray(a["data"], dtype=float), np.asarray(b["data"], dtype=float)
            )
        )
    if b["t"] == "cell":
        return (
            a.get("t") == "cell"
            and a["shape"] == b["shape"]
            and len(a["items"]) == len(b["items"])
            and all(_same(x, y) for x, y in zip(a["items"], b["items"], strict=True))
        )
    if b["t"] == "struct":
        return a.get("t") == "struct" and all(
            name in a["fields"] and _same(a["fields"][name], item)
            for name, item in b["fields"].items()
        )
    return bool(a == b)


def write(spec: dict[str, Any]) -> dict[str, Any]:
    from scipy.io import savemat

    variables = {name: _to_py(value) for name, value in spec["variables"].items()}
    buffer = io.BytesIO()
    savemat(buffer, variables, format="5", do_compression=False, oned_as="column")
    data = bytearray(buffer.getvalue())
    data[:116] = HEADER.ljust(116, b" ")
    data = bytes(data)
    back = read(data)["variables"]
    checked = {name: _same(back.get(name, {}), value) for name, value in spec["variables"].items()}
    return {
        "format": "v5",
        "mat_base64": base64.b64encode(data).decode("ascii"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "loads_back": all(checked.values()),
        "checked": checked,
    }


def main(argv: list[str]) -> int:
    try:
        if len(argv) == 2 and argv[0] == "read":
            with open(argv[1], "rb") as handle:
                payload = read(handle.read())
        elif len(argv) == 2 and argv[0] == "write":
            with open(argv[1], encoding="utf-8") as handle:
                payload = write(json.load(handle))
        else:
            print("usage: spm_mat.py read FILE | write SPEC", file=sys.stderr)
            return 64
    except Refused as exc:
        print(json.dumps({"refused": str(exc)}))
        return EXIT_REFUSED
    except Exception as exc:  # a malformed file: report it, never a traceback with paths
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return EXIT_ERROR
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
