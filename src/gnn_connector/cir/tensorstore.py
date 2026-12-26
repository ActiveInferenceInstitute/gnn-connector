"""Out-of-line tensors: a content-addressed NPY store for large CIR documents.

A CIR document can keep its large tensors outside the JSON. Each one is
replaced by a reference

    {"$tensor": "sha256:<hex>", "shape": [64, 64], "dtype": "float64", "store": "npy"}

where the hash is the SHA-256 of the ``.npy`` file's bytes, stored at
``<store>/<hex>.npy``. The document names its store in the top-level
``"tensors"`` key (``{"store": "npy", "path": "<relative dir>"}``), which sits
outside the hashed content.

Out-of-line is a storage form only. ``graph_id`` is always the hash of the
inline content, so packing and unpacking leave it unchanged, and connectors
only ever see inline tensors: loading a document restores every reference
(verifying each blob's hash) before the graph is built and its ``graph_id``
checked.

Only tensors that NPY holds losslessly are moved: rectangular nested lists of
all-``int`` (``int64``) or all-``float`` (``float64``) values. Mixed, boolean,
symbolic and ragged values stay inline, so the round trip is the identity.
The codec is pure Python (the parent process has no NumPy) and writes NPY
format version 1.0 in C order, the layout ``numpy.save`` writes.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gnn_connector.core.hashing import HASH_PREFIX

TENSOR_KEY = "$tensor"
STORE_KEY = "tensors"
STORE_KIND = "npy"
DEFAULT_MIN_ELEMENTS = 64
MAX_BLOB_BYTES = 256 * 1024 * 1024
MAX_DIMS = 32

MAGIC = b"\x93NUMPY"
DTYPES = {"float64": ("<f8", "d"), "int64": ("<i8", "q")}
DESCR_TO_DTYPE = {descr: name for name, (descr, _) in DTYPES.items()}
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
HEADER_PATTERN = re.compile(
    r"^\{'descr': '(?P<descr><[fi]8)', 'fortran_order': (?P<fortran>False|True), "
    r"'shape': \((?P<shape>[0-9, ]*)\), \}\s*$"
)
HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class TensorStoreError(ValueError):
    """A reference, blob or store location is invalid."""


# -- NPY codec ----------------------------------------------------------------


@dataclass(frozen=True)
class Tensor:
    """A flat C-order tensor with its shape and dtype."""

    shape: tuple[int, ...]
    dtype: str
    flat: tuple[int | float, ...]

    def nested(self) -> Any:
        """The nested-list value (a scalar for shape ``()``)."""
        if not self.shape:
            return self.flat[0]
        items: list[Any] = list(self.flat)
        for size in reversed(self.shape[1:]):
            items = [items[i : i + size] for i in range(0, len(items), size)]
        return items


def classify(value: Any) -> Tensor | None:
    """Return ``value`` as a tensor when NPY can hold it losslessly, else ``None``."""
    if not isinstance(value, list):
        return None
    shape: list[int] = []
    probe: Any = value
    while isinstance(probe, list):
        if not probe or len(shape) >= MAX_DIMS:
            return None
        shape.append(len(probe))
        probe = probe[0]
    flat: list[Any] = []
    if not _flatten(value, shape, 0, flat):
        return None
    if all(type(x) is float for x in flat):
        if not all(math.isfinite(x) for x in flat):
            return None
        return Tensor(tuple(shape), "float64", tuple(flat))
    if all(type(x) is int and INT64_MIN <= x <= INT64_MAX for x in flat):
        return Tensor(tuple(shape), "int64", tuple(flat))
    return None


def _flatten(value: Any, shape: list[int], depth: int, out: list[Any]) -> bool:
    if depth == len(shape):
        if isinstance(value, list):
            return False
        out.append(value)
        return True
    if not isinstance(value, list) or len(value) != shape[depth]:
        return False
    return all(_flatten(item, shape, depth + 1, out) for item in value)


def encode_npy(tensor: Tensor) -> bytes:
    """NPY 1.0 bytes for ``tensor`` (little-endian, C order)."""
    descr, code = DTYPES[tensor.dtype]
    dims = ", ".join(str(n) for n in tensor.shape)
    if len(tensor.shape) == 1:
        dims += ","
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({dims}), }}"
    # Pad with spaces so magic + version + length + header + newline is 64-aligned.
    unpadded = len(MAGIC) + 2 + 2 + len(header) + 1
    header += " " * (-unpadded % 64) + "\n"
    raw = header.encode("latin-1")
    body = struct.pack(f"<{len(tensor.flat)}{code}", *tensor.flat)
    return MAGIC + b"\x01\x00" + struct.pack("<H", len(raw)) + raw + body


def decode_npy(data: bytes, *, max_bytes: int = MAX_BLOB_BYTES) -> Tensor:
    """Parse NPY 1.0/2.0 bytes holding ``<f8`` or ``<i8`` in C order; refuse anything else."""
    if len(data) > max_bytes:
        raise TensorStoreError(f"NPY blob of {len(data)} bytes exceeds the {max_bytes} cap")
    if not data.startswith(MAGIC) or len(data) < 10:
        raise TensorStoreError("not an NPY file")
    major = data[6]
    if major == 1:
        (length,) = struct.unpack("<H", data[8:10])
        start = 10
    elif major in (2, 3):
        if len(data) < 12:
            raise TensorStoreError("truncated NPY header")
        (length,) = struct.unpack("<I", data[8:12])
        start = 12
    else:
        raise TensorStoreError(f"unsupported NPY version {major}")
    if start + length > len(data):
        raise TensorStoreError("truncated NPY header")
    try:
        header = data[start : start + length].decode("latin-1" if major < 3 else "utf-8")
    except UnicodeDecodeError as exc:
        raise TensorStoreError("NPY header is not text") from exc
    match = HEADER_PATTERN.match(header)
    if match is None:
        raise TensorStoreError(f"unsupported NPY header: {header.strip()[:120]!r}")
    if match["fortran"] == "True":
        raise TensorStoreError("Fortran-order NPY arrays are not supported")
    dims = [d.strip() for d in match["shape"].split(",") if d.strip()]
    shape = tuple(int(d) for d in dims)
    if len(shape) > MAX_DIMS:
        raise TensorStoreError("too many dimensions")
    dtype = DESCR_TO_DTYPE[match["descr"]]
    count = math.prod(shape)
    body = data[start + length :]
    if len(body) != 8 * count:
        raise TensorStoreError(f"NPY body is {len(body)} bytes; shape {shape} needs {8 * count}")
    if count == 0:
        raise TensorStoreError("empty tensors are kept inline, never stored")
    flat = struct.unpack(f"<{count}{DTYPES[dtype][1]}", body)
    if dtype == "float64" and not all(math.isfinite(x) for x in flat):
        raise TensorStoreError("non-finite value in a float64 tensor")
    return Tensor(shape, dtype, tuple(flat))


# -- store --------------------------------------------------------------------


@dataclass(frozen=True)
class TensorStore:
    """A directory of ``<sha256 hex>.npy`` blobs."""

    root: Path

    def put(self, tensor: Tensor) -> str:
        data = encode_npy(tensor)
        digest = hashlib.sha256(data).hexdigest()
        path = self.root / f"{digest}.npy"
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        return HASH_PREFIX + digest

    def get(self, ref: str, *, max_bytes: int = MAX_BLOB_BYTES) -> Tensor:
        digest = ref.removeprefix(HASH_PREFIX)
        if not ref.startswith(HASH_PREFIX) or not HEX_PATTERN.match(digest):
            raise TensorStoreError(f"malformed tensor reference {ref!r}")
        path = self.root / f"{digest}.npy"
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise TensorStoreError(f"tensor {ref} is missing from {self.root}") from exc
        if size > max_bytes:
            raise TensorStoreError(f"tensor {ref} is {size} bytes, over the {max_bytes} cap")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise TensorStoreError(f"tensor {ref} does not match its content hash")
        return decode_npy(data, max_bytes=max_bytes)


def store_for(document_path: Path, doc: Mapping[str, Any]) -> TensorStore | None:
    """The store a document at ``document_path`` names, confined to its directory."""
    entry = doc.get(STORE_KEY)
    if entry is None:
        return None
    if not isinstance(entry, Mapping) or entry.get("store") != STORE_KIND:
        raise TensorStoreError(f"unsupported tensor store declaration: {entry!r}")
    rel = entry.get("path")
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise TensorStoreError(f"tensor store path must be relative and inside: {rel!r}")
    return TensorStore(document_path.parent / rel)


def default_store_path(document_path: Path) -> Path:
    """``model.cir.json`` -> ``model.cir.tensors`` beside it."""
    name = document_path.name.removesuffix(".json")
    return document_path.parent / f"{name}.tensors"


# -- document transforms --------------------------------------------------------


def is_reference(value: Any) -> bool:
    return isinstance(value, Mapping) and TENSOR_KEY in value


def _attributes(doc: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for node in doc.get("nodes", []):
        if isinstance(node, dict):
            yield node
    for edge in doc.get("edges", []):
        if isinstance(edge, dict):
            yield edge


RESERVED = frozenset({"id", "kind", "origin", "from", "to"})


def externalize(
    doc: Mapping[str, Any],
    store: TensorStore,
    *,
    store_path: str,
    min_elements: int = DEFAULT_MIN_ELEMENTS,
) -> dict[str, Any]:
    """A copy of the CIR document ``doc`` with large tensors moved into ``store``.

    Node and edge attribute values with at least ``min_elements`` elements that
    NPY holds losslessly are replaced by references; everything else is copied.
    """
    out = dict(doc)
    out["nodes"] = [dict(n) for n in doc.get("nodes", [])]
    out["edges"] = [dict(e) for e in doc.get("edges", [])]
    moved = 0
    for item in _attributes(out):
        for key, value in list(item.items()):
            if key in RESERVED:
                continue
            tensor = classify(value)
            if tensor is None or len(tensor.flat) < min_elements:
                continue
            item[key] = {
                TENSOR_KEY: store.put(tensor),
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
                "store": STORE_KIND,
            }
            moved += 1
    if moved:
        out[STORE_KEY] = {"store": STORE_KIND, "path": store_path}
    else:
        out.pop(STORE_KEY, None)
    return out


def internalize(doc: Mapping[str, Any], store: TensorStore | None) -> dict[str, Any]:
    """A copy of ``doc`` with every tensor reference replaced by its values."""
    out = dict(doc)
    out.pop(STORE_KEY, None)
    out["nodes"] = [dict(n) for n in doc.get("nodes", [])]
    out["edges"] = [dict(e) for e in doc.get("edges", [])]
    for item in _attributes(out):
        for key, value in list(item.items()):
            if not is_reference(value):
                continue
            if store is None:
                raise TensorStoreError(
                    f"attribute {key!r} references tensor {value[TENSOR_KEY]} "
                    "but the document names no tensor store"
                )
            tensor = store.get(str(value[TENSOR_KEY]))
            if list(tensor.shape) != list(value.get("shape", [])) or tensor.dtype != value.get(
                "dtype"
            ):
                raise TensorStoreError(
                    f"tensor {value[TENSOR_KEY]} is {tensor.dtype}{list(tensor.shape)}, "
                    f"the reference says {value.get('dtype')}{value.get('shape')}"
                )
            item[key] = tensor.nested()
    return out


def has_references(doc: Mapping[str, Any]) -> bool:
    return STORE_KEY in doc or any(
        is_reference(v) for item in _attributes(dict(doc)) for v in item.values()
    )


def load_document(path: Path, doc: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve a CIR document read from ``path`` to its inline form."""
    if not has_references(doc):
        return dict(doc)
    return internalize(doc, store_for(path, doc))
