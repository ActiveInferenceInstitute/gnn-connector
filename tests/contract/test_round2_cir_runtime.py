# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Round-2 CIR/runtime coverage: projection labels, tensor store, rate limits."""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

import pytest

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.jsonld import to_jsonld
from gnn_connector.cir.projections import compare_projections, variable_graph_projection
from gnn_connector.cir.tensorstore import (
    MAGIC,
    Tensor,
    TensorStore,
    TensorStoreError,
    classify,
    decode_npy,
    encode_npy,
    externalize,
    internalize,
    is_reference,
    load_document,
    store_for,
)
from gnn_connector.interfaces import api, cli
from gnn_connector.runtime.lease import RateLimit, RateLimiter

# -- projections --------------------------------------------------------------


def _graph_with_agent(agent_id: str, *, agent_name: str | None = None) -> CIRGraph:
    graph = CIRGraph(metadata={"model_name": "Groups"})
    graph.add_node(
        Node(
            "v:x",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "x",
                "role": Role.HIDDEN_STATE.value,
                "domain": {"type": "categorical", "size": 2},
            },
        )
    )
    attrs = {} if agent_name is None else {"name": agent_name}
    graph.add_node(Node(agent_id, NodeKind.AGENT, Origin("test"), attrs))
    graph.add_edge(Edge(agent_id, "v:x", EdgeKind.CONTAINS, Origin("test")))
    return graph


def test_unnamed_agent_group_uses_node_id_not_none():
    view = variable_graph_projection(_graph_with_agent("agent:alpha"))
    assert view["groups"] == [["agent:alpha", "x"]]

    named_none = variable_graph_projection(_graph_with_agent("agent:named", agent_name="None"))
    assert named_none["groups"] == [["None", "x"]]
    assert view["groups"] != named_none["groups"]


def test_compare_projections_reports_groups_differing_only_by_agent_id():
    first = variable_graph_projection(_graph_with_agent("agent:alpha"))
    second = variable_graph_projection(_graph_with_agent("agent:beta"))
    assert compare_projections(first, second) == [
        {
            "field": "groups",
            "a": [["agent:alpha", "x"]],
            "b": [["agent:beta", "x"]],
        }
    ]


# -- tensor store codec and transforms ----------------------------------------


@pytest.mark.parametrize(
    ("tensor", "nested"),
    [
        (Tensor((), "int64", (42,)), 42),
        (Tensor((), "float64", (-1.5,)), -1.5),
        (Tensor((3,), "int64", (1, -2, 3)), [1, -2, 3]),
        (Tensor((2, 2), "float64", (1.0, 2.0, 3.0, 4.0)), [[1.0, 2.0], [3.0, 4.0]]),
        (Tensor((2, 2), "int64", (1, 2, 3, 4)), [[1, 2], [3, 4]]),
    ],
)
def test_npy_round_trip_scalars_and_c_order_shapes(tensor, nested):
    data = encode_npy(tensor)
    decoded = decode_npy(data)
    assert decoded == tensor
    assert decoded.nested() == nested


def test_decode_npy_accepts_version_2_header():
    tensor = Tensor((2,), "int64", (1, 2))
    data = encode_npy(tensor)
    header_len = struct.unpack("<H", data[8:10])[0]
    header = data[10 : 10 + header_len]
    body = data[10 + header_len :]
    version2 = MAGIC + b"\x02\x00" + struct.pack("<I", header_len) + header + body
    assert decode_npy(version2) == tensor


def test_classify_round_trips_numeric_lists_and_leaves_others_inline():
    assert classify([1, 2, 3]) == Tensor((3,), "int64", (1, 2, 3))
    nested = [[1.0, 2.0], [3.0, 4.0]]
    tensor = classify(nested)
    assert tensor == Tensor((2, 2), "float64", (1.0, 2.0, 3.0, 4.0))
    assert tensor is not None and tensor.nested() == nested
    assert classify([[1, 2], [3, 4]]) == Tensor((2, 2), "int64", (1, 2, 3, 4))

    inline = [
        [],
        [[]],
        [[], []],
        [1, [2]],
        [[1, 2], [3]],
        [1, 2.0],
        [True, False],
        [1, True],
        [float("nan")],
        [float("inf")],
        [2**63],
        7,
        "text",
        None,
        {"values": [1, 2]},
        (1, 2),
    ]
    for value in inline:
        assert classify(value) is None


def test_externalize_internalize_round_trip(tmp_path):
    graph = CIRGraph(metadata={"model_name": "Store"})
    graph.add_node(
        Node(
            "v:x",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "x",
                "role": Role.HIDDEN_STATE.value,
                "domain": {"type": "categorical", "size": 2},
                "small": [1, 2],
            },
        )
    )
    graph.add_node(
        Node(
            "d:F",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {
                "name": "F",
                "family": "other",
                "normalization": "none",
                "shape": [2, 2],
                "values": [[0.5, 0.25], [0.125, 0.125]],
            },
        )
    )
    graph.add_edge(
        Edge(
            "v:x",
            "d:F",
            EdgeKind.DEPENDS_ON,
            Origin("test"),
            {"directed": False, "weights": [1, 2, 3, 4], "flags": [True, False]},
        )
    )
    document = graph.to_dict()
    before = copy.deepcopy(document)
    store = TensorStore(tmp_path / "model.cir.tensors")
    packed = externalize(document, store, store_path="model.cir.tensors", min_elements=4)

    assert document == before
    assert set(packed) == set(document) | {"tensors"}
    assert packed["tensors"] == {"store": "npy", "path": "model.cir.tensors"}
    assert not Path(packed["tensors"]["path"]).is_absolute()
    assert packed["tensors"]["path"].endswith(".tensors")

    nodes = {node["id"]: node for node in packed["nodes"]}
    values_ref = nodes["d:F"]["values"]
    assert is_reference(values_ref)
    assert values_ref["shape"] == [2, 2]
    assert values_ref["dtype"] == "float64"
    assert values_ref["store"] == "npy"
    assert nodes["d:F"]["shape"] == [2, 2]
    assert nodes["v:x"]["small"] == [1, 2]

    edge = packed["edges"][0]
    weights_ref = edge["weights"]
    assert is_reference(weights_ref)
    assert weights_ref["shape"] == [4]
    assert weights_ref["dtype"] == "int64"
    assert edge["flags"] == [True, False]
    assert edge["directed"] is False

    values_digest = values_ref["$tensor"].split(":", 1)[1]
    weights_digest = weights_ref["$tensor"].split(":", 1)[1]
    assert len(values_digest) == 64 and len(weights_digest) == 64
    assert store.root == tmp_path / "model.cir.tensors"
    assert {path.name for path in store.root.glob("*.npy")} == {
        f"{values_digest}.npy",
        f"{weights_digest}.npy",
    }
    assert store_for(tmp_path / "model.cir.json", packed) == store

    restored = internalize(packed, store)
    assert "tensors" not in restored
    assert restored == document
    restored_nodes = {node["id"]: node for node in restored["nodes"]}
    assert restored_nodes["d:F"]["values"] == [[0.5, 0.25], [0.125, 0.125]]
    assert restored_nodes["v:x"]["small"] == [1, 2]
    assert restored["edges"][0]["weights"] == [1, 2, 3, 4]
    assert restored["graph_id"] == graph.graph_id
    assert CIRGraph.from_dict(restored).graph_id == graph.graph_id
    assert load_document(tmp_path / "model.cir.json", packed) == document


def test_store_for_confines_paths_to_the_document_directory(tmp_path):
    doc_path = tmp_path / "model.cir.json"
    assert store_for(doc_path, {}) is None
    assert store_for(
        doc_path, {"tensors": {"store": "npy", "path": "model.cir.tensors"}}
    ) == TensorStore(tmp_path / "model.cir.tensors")

    unsafe = [
        str(tmp_path / "outside"),
        "/tmp/outside",
        "..",
        "../outside",
        "nested/../../outside",
        "",
        None,
        7,
    ]
    for rel in unsafe:
        with pytest.raises(TensorStoreError, match="relative and inside"):
            store_for(doc_path, {"tensors": {"store": "npy", "path": rel}})

    for entry in ("not a mapping", {"store": "zarr", "path": "model.cir.tensors"}):
        with pytest.raises(TensorStoreError, match="unsupported tensor store declaration"):
            store_for(doc_path, {"tensors": entry})
    with pytest.raises(TensorStoreError, match="relative and inside"):
        store_for(doc_path, {"tensors": {"store": "npy"}})


def _mutate_header(data: bytes, old: bytes, new: bytes) -> bytes:
    """Replace equal-length text inside the version-1 header."""
    assert len(old) == len(new)
    header_len = struct.unpack("<H", data[8:10])[0]
    header = data[10 : 10 + header_len]
    assert old in header
    mutated = header.replace(old, new, 1)
    return data[:10] + mutated + data[10 + header_len :]


def test_decode_npy_rejects_malformed_magic_header_and_version():
    with pytest.raises(TensorStoreError, match="not an NPY file"):
        decode_npy(b"not npy")
    with pytest.raises(TensorStoreError, match="not an NPY file"):
        decode_npy(MAGIC + b"\x01\x00")
    with pytest.raises(TensorStoreError, match="truncated NPY header"):
        decode_npy(MAGIC + b"\x02\x00\x00\x00")
    with pytest.raises(TensorStoreError, match="truncated NPY header"):
        decode_npy(MAGIC + b"\x01\x00" + struct.pack("<H", 999) + b"{}")
    with pytest.raises(TensorStoreError, match="unsupported NPY version"):
        decode_npy(MAGIC + b"\x09\x00" + b"\x00" * 6)

    valid = encode_npy(Tensor((2,), "int64", (1, 2)))
    bad_header = bytearray(valid)
    bad_header[10:12] = b"XX"
    with pytest.raises(TensorStoreError, match="unsupported NPY header"):
        decode_npy(bytes(bad_header))
    for replacement in (b"<i4", b">i8"):
        with pytest.raises(TensorStoreError, match="unsupported NPY header"):
            decode_npy(_mutate_header(valid, b"<i8", replacement))


def test_decode_npy_rejects_fortran_order():
    valid = encode_npy(Tensor((2,), "int64", (1, 2)))
    header_len = struct.unpack("<H", valid[8:10])[0]
    header = valid[10 : 10 + header_len]
    fortran = header.replace(b"False", b"True", 1)
    fortran = fortran[:-1] + b" \n"
    assert len(fortran) == header_len
    data = valid[:10] + fortran + valid[10 + header_len :]
    with pytest.raises(TensorStoreError, match="Fortran-order"):
        decode_npy(data)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_decode_npy_rejects_nonfinite_float64(value):
    data = encode_npy(Tensor((2,), "float64", (1.0, value)))
    with pytest.raises(TensorStoreError, match="non-finite"):
        decode_npy(data)


def test_decode_npy_rejects_empty_and_short_body_tensors():
    with pytest.raises(TensorStoreError, match="empty tensors"):
        decode_npy(encode_npy(Tensor((0,), "int64", ())))
    valid = encode_npy(Tensor((2,), "int64", (1, 2)))
    with pytest.raises(TensorStoreError, match="NPY body"):
        decode_npy(valid[:-1])


def test_tensor_store_enforces_small_byte_caps(tmp_path):
    tensor = Tensor((2,), "int64", (1, 2))
    data = encode_npy(tensor)
    assert decode_npy(data, max_bytes=len(data)) == tensor
    with pytest.raises(TensorStoreError, match="exceeds the"):
        decode_npy(data, max_bytes=len(data) - 1)

    store = TensorStore(tmp_path / "store")
    ref = store.put(tensor)
    assert store.get(ref, max_bytes=len(data)) == tensor
    with pytest.raises(TensorStoreError, match="over the"):
        store.get(ref, max_bytes=len(data) - 1)


def test_store_get_rejects_bad_references_missing_blobs_and_corruption(tmp_path):
    tensor = Tensor((4,), "int64", (1, 2, 3, 4))
    store = TensorStore(tmp_path / "store")
    ref = store.put(tensor)
    assert store.get(ref) == tensor
    digest = ref.split(":", 1)[1]
    assert (store.root / f"{digest}.npy").is_file()

    for bad in (
        "",
        "md5:" + "0" * 64,
        "sha256:" + "0" * 63,
        "sha256:" + "A" * 64,
        "../" + digest,
    ):
        with pytest.raises(TensorStoreError, match="malformed tensor reference"):
            store.get(bad)
    with pytest.raises(TensorStoreError, match="missing"):
        store.get("sha256:" + "0" * 64)

    (store.root / f"{digest}.npy").write_bytes(encode_npy(Tensor((4,), "int64", (9, 9, 9, 9))))
    with pytest.raises(TensorStoreError, match="does not match its content hash"):
        store.get(ref)


def test_internalize_rejects_wrong_reference_shape_dtype_or_missing_store(tmp_path):
    store = TensorStore(tmp_path / "store")
    ref = store.put(Tensor((4,), "int64", (1, 2, 3, 4)))
    base = {
        "nodes": [
            {
                "id": "d:F",
                "kind": "Distribution",
                "origin": {"connector": "test"},
                "values": {"$tensor": ref, "shape": [4], "dtype": "int64", "store": "npy"},
            }
        ],
        "edges": [],
    }
    assert internalize(base, store)["nodes"][0]["values"] == [1, 2, 3, 4]

    wrong_dtype = copy.deepcopy(base)
    wrong_dtype["nodes"][0]["values"]["dtype"] = "float64"
    with pytest.raises(TensorStoreError, match="the reference says"):
        internalize(wrong_dtype, store)

    wrong_shape = copy.deepcopy(base)
    wrong_shape["nodes"][0]["values"]["shape"] = [2, 2]
    with pytest.raises(TensorStoreError, match="the reference says"):
        internalize(wrong_shape, store)

    with pytest.raises(TensorStoreError, match="names no tensor store"):
        load_document(tmp_path / "model.cir.json", base)


def test_cli_import_externalizes_tensors_and_api_load_restores_inline(tmp_path, capsys):
    graph = CIRGraph(metadata={"model_name": "Tiny"})
    graph.add_node(
        Node(
            "v:x",
            NodeKind.VARIABLE,
            Origin("test"),
            {
                "name": "x",
                "role": Role.HIDDEN_STATE.value,
                "domain": {"type": "categorical", "size": 2},
            },
        )
    )
    graph.add_node(
        Node(
            "d:F",
            NodeKind.DISTRIBUTION,
            Origin("test"),
            {
                "name": "F",
                "family": "other",
                "normalization": "none",
                "shape": [2, 2],
                "values": [[0.5, 0.25], [0.125, 0.125]],
            },
        )
    )
    graph.add_edge(Edge("v:x", "d:F", EdgeKind.DEPENDS_ON, Origin("test"), {"directed": False}))

    src = tmp_path / "tiny.cir.jsonld"
    src.write_text(json.dumps(to_jsonld(graph)), encoding="utf-8")
    target = tmp_path / "model.cir.json"
    code = cli.main(
        [
            "--config-dir",
            str(tmp_path),
            "import",
            "jsonld.cir",
            str(src),
            "--cir",
            str(target),
            "--tensors-out-of-line",
            "--tensor-min-elements",
            "4",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["outcome"] == "ok"

    stored = json.loads(target.read_text(encoding="utf-8"))
    assert stored["tensors"] == {"store": "npy", "path": "model.cir.tensors"}
    nodes = {node["id"]: node for node in stored["nodes"]}
    assert is_reference(nodes["d:F"]["values"])
    assert nodes["d:F"]["values"]["shape"] == [2, 2]
    assert nodes["d:F"]["values"]["dtype"] == "float64"
    assert nodes["d:F"]["shape"] == [2, 2]  # below the threshold: stays inline
    store_dir = tmp_path / "model.cir.tensors"
    assert store_dir.is_dir()
    assert len(list(store_dir.glob("*.npy"))) == 1

    restored = api.load_cir(target, stored)
    assert restored.to_dict() == graph.to_dict()
    assert restored.graph_id == graph.graph_id
    restored_nodes = {node.id: node for node in restored.nodes.values()}
    assert restored_nodes["d:F"].get("values") == [[0.5, 0.25], [0.125, 0.125]]


# -- rate limiter -------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_frees_budget_at_exact_window_boundary():
    clock = _Clock()
    limiter = RateLimiter(clock)
    budget = RateLimit(requests=1, window_seconds=10, scope="host")
    assert limiter.acquire("conn", ["api.example"], [budget]) == []
    assert limiter.acquire("conn", ["api.example"], [budget])
    clock.now = 9.999
    assert limiter.acquire("conn", ["api.example"], [budget])
    clock.now = 10.0
    assert limiter.acquire("conn", ["api.example"], [budget]) == []


def test_rate_limiter_host_and_connector_scopes_count_separately():
    limiter = RateLimiter(_Clock())
    host = RateLimit(requests=1, window_seconds=60, scope="host")
    assert limiter.acquire("c", ["a.example"], [host]) == []
    assert limiter.acquire("c", ["A.EXAMPLE."], [host])  # same normalized host
    assert limiter.acquire("c", ["b.example"], [host]) == []
    assert limiter.acquire("other", ["a.example"], [host]) == []

    connector = RateLimit(requests=2, window_seconds=60, scope="connector")
    assert limiter.acquire("c2", ["a.example", "b.example"], [connector]) == []
    assert limiter.acquire("c2", ["a.example"], [connector])
    assert limiter.acquire("c2", ["a.example", "a.example."], [connector])
    assert limiter.acquire("c3", ["a.example"], [connector]) == []

    assert limiter.acquire("c4", ["a.example"], [connector]) == []
    assert limiter.acquire("c4", ["b.example"], [connector]) == []
    assert limiter.acquire("c4", ["c.example"], [connector])


def test_rate_limiter_refuses_more_hosts_than_the_budget_allows():
    limiter = RateLimiter(_Clock())
    budget = RateLimit(requests=1, window_seconds=60, scope="connector")
    reasons = limiter.acquire("c", ["a.example", "b.example"], [budget])
    assert len(reasons) == 1
    assert "2 hosts" in reasons[0]
    assert "more than" in reasons[0]
    assert limiter.acquire("c", ["a.example"], [budget]) == []


def test_rate_limiter_reports_retry_after_from_oldest_expiring_request():
    clock = _Clock()
    limiter = RateLimiter(clock)
    budget = RateLimit(requests=2, window_seconds=10, scope="connector")
    assert limiter.acquire("c", ["a.example"], [budget]) == []
    clock.now = 5.0
    assert limiter.acquire("c", ["b.example"], [budget]) == []
    clock.now = 6.0
    reasons = limiter.acquire("c", ["a.example"], [budget])
    assert len(reasons) == 1
    assert "rate limit exhausted for c (all hosts)" in reasons[0]
    assert "retry after 4.000 s" in reasons[0]
    clock.now = 9.5
    assert "retry after 0.500 s" in limiter.acquire("c", ["a.example"], [budget])[0]
    clock.now = 10.0
    assert limiter.acquire("c", ["a.example"], [budget]) == []


def test_rate_limiter_draw_is_atomic_across_budgets():
    clock = _Clock()
    limiter = RateLimiter(clock)
    host = RateLimit(requests=1, window_seconds=10, scope="host")
    connector = RateLimit(requests=2, window_seconds=10, scope="connector")
    assert limiter.acquire("c", ["a.example"], [host, connector]) == []

    clock.now = 1.0
    refused = limiter.acquire("c", ["a.example"], [host, connector])
    assert any("host a.example" in reason for reason in refused)
    # Neither budget was drawn by the refusal: b.example still fits both.
    assert limiter.acquire("c", ["b.example"], [host, connector]) == []
    full = limiter.acquire("c", ["c.example"], [host, connector])
    assert any("all hosts" in reason for reason in full)
    assert all("host c.example" not in reason for reason in full)

    clock.now = 10.0
    # The connector budget's oldest request expires; host c was never consumed.
    assert limiter.acquire("c", ["c.example"], [host, connector]) == []
