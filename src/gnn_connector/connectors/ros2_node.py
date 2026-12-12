"""``ros2.node``: ROS 2 simulation node and recorded ``rosbag2`` replay (W7, SPEC 23.9).

Audited against Apache-2.0 ``ros2/rosbag2`` (rolling commit ``11104532``;
``docs/audits/ros2.node.md``).

* **Import** reads a declared ROS 2 node binding (YAML/JSON: ``node_name``,
  ``ros_distro``, ``simulation_only: true``, ``subscribed_topics``,
  ``published_topics``) into CIR: an ``Agent`` node (``ros2:<node_name>``),
  ``OBSERVATION`` modalities (``observes``), and ``ACTION`` factors
  (``controls``).
* **Step (P6)** replays recorded bag messages deterministically from inline
  JSON/YAML bag lists or read-only ``rosbag2`` SQLite3 ``.db3`` files
  (``topics`` + ``messages`` tables), driving observations and simulated
  outbound action publications.
* **Safety (S2):** publishing commands to robots is physical actuation. Any
  target outside ``simulation`` and any binding with ``simulation_only: false``
  is refused in both ``admit()`` and ``step()``; ``api.step`` enforces signed,
  hash-bound, replay-protected S2 approvals (#147). No DDS network socket is
  ever opened (``network: none``).
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.actioncatalog import CatalogError, load_document
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core import units
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.discretize import from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import content_hash, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

CODE = "GC-ROS2"
TOPIC_RE = re.compile(r"^/[A-Za-z0-9_~/]+$")
MSG_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]*/msg/[A-Za-z][A-Za-z0-9_]*$")
MAX_STEPS = 10_000
MAX_BAG_MESSAGES = 50_000
NO_HARDWARE = (
    "ros2.node is restricted to simulation and recorded bag replay (SPEC 23.9): "
    "publishing outside a simulation target is refused"
)


class Ros2Error(ValueError):
    def __init__(self, message: str, *, refused: bool = False) -> None:
        super().__init__(message)
        self.refused = refused


def validate_binding(data: Any) -> dict[str, Any]:
    """Validate and normalize a ROS 2 node binding document."""
    if not isinstance(data, Mapping):
        raise Ros2Error("binding must be a mapping")
    if data.get("simulation_only") is not True:
        raise Ros2Error(
            "binding must declare simulation_only: true; physical robot bindings are refused",
            refused=True,
        )
    node_name = str(data.get("node_name") or "").strip()
    if not node_name:
        raise Ros2Error("binding requires a non-empty node_name")
    subs = data.get("subscribed_topics") or []
    pubs = data.get("published_topics") or []
    if not isinstance(subs, list) or not isinstance(pubs, list):
        raise Ros2Error("subscribed_topics and published_topics must be lists")
    if not subs and not pubs:
        raise Ros2Error("binding must declare at least one subscribed or published topic")

    norm_subs: list[dict[str, Any]] = []
    for idx, item in enumerate(subs):
        if not isinstance(item, Mapping):
            raise Ros2Error(f"subscribed_topics[{idx}] must be a mapping")
        topic = str(item.get("topic") or "")
        msg_type = str(item.get("msg_type") or "")
        factor = str(item.get("factor") or "")
        if not TOPIC_RE.match(topic):
            raise Ros2Error(f"subscribed_topics[{idx}]: invalid topic {topic!r}")
        if not MSG_TYPE_RE.match(msg_type):
            raise Ros2Error(f"subscribed_topics[{idx}]: invalid msg_type {msg_type!r}")
        if not factor:
            raise Ros2Error(f"subscribed_topics[{idx}]: missing factor")
        unit = item.get("units")
        if unit is not None and not units.is_known(str(unit)):
            raise Ros2Error(f"subscribed_topics[{idx}]: unknown unit {unit!r}")
        domain = item.get("domain")
        if not isinstance(domain, Mapping) or domain.get("type") not in (
            "categorical",
            "continuous",
        ):
            raise Ros2Error(f"subscribed_topics[{idx}]: domain must be categorical or continuous")
        norm_subs.append(dict(item))

    norm_pubs: list[dict[str, Any]] = []
    for idx, item in enumerate(pubs):
        if not isinstance(item, Mapping):
            raise Ros2Error(f"published_topics[{idx}] must be a mapping")
        topic = str(item.get("topic") or "")
        msg_type = str(item.get("msg_type") or "")
        factor = str(item.get("factor") or "")
        actions = item.get("actions")
        if not TOPIC_RE.match(topic):
            raise Ros2Error(f"published_topics[{idx}]: invalid topic {topic!r}")
        if not MSG_TYPE_RE.match(msg_type):
            raise Ros2Error(f"published_topics[{idx}]: invalid msg_type {msg_type!r}")
        if not factor:
            raise Ros2Error(f"published_topics[{idx}]: missing factor")
        if not isinstance(actions, list) or not actions:
            raise Ros2Error(f"published_topics[{idx}]: actions must be a non-empty list")
        for a_idx, act in enumerate(actions):
            if not isinstance(act, Mapping) or not str(act.get("label") or "").strip():
                raise Ros2Error(f"published_topics[{idx}].actions[{a_idx}]: needs label")
        norm_pubs.append(dict(item))

    return {
        "node_name": node_name,
        "ros_distro": str(data.get("ros_distro") or "jazzy"),
        "simulation_only": True,
        "subscribed_topics": norm_subs,
        "published_topics": norm_pubs,
    }


def read_rosbag2_sqlite(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read messages from a ``rosbag2`` SQLite3 ``.db3`` file in read-only mode.

    Returns ``(messages, opaque_cdr_count)``.
    """
    if not path.is_file():
        raise Ros2Error(f"bag_path does not exist: {path}")
    uri = f"file:{path.resolve()}?mode=ro"
    messages: list[dict[str, Any]] = []
    opaque = 0
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise Ros2Error(f"cannot open rosbag2 sqlite3 database: {exc}") from exc
    try:
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT t.name, t.type, m.timestamp, m.data "
            "FROM messages m JOIN topics t ON m.topic_id = t.id "
            "ORDER BY m.timestamp ASC, m.id ASC LIMIT ?",
            (MAX_BAG_MESSAGES + 1,),
        ).fetchall()
    except sqlite3.Error as exc:
        raise Ros2Error(f"invalid rosbag2 sqlite3 schema: {exc}") from exc
    finally:
        conn.close()
    if len(rows) > MAX_BAG_MESSAGES:
        raise Ros2Error(f"bag exceeds {MAX_BAG_MESSAGES} messages (GC-PRF-001)")
    for topic_name, topic_type, ts_ns, raw_data in rows:
        payload: Any
        if isinstance(raw_data, (bytes, bytearray)):
            raw_bytes = bytes(raw_data)
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                opaque += 1
                payload = {
                    "cdr_opaque": True,
                    "bytes": len(raw_bytes),
                    "sha256": sha256_bytes(raw_bytes),
                }
        else:
            payload = raw_data
        messages.append(
            {
                "topic": str(topic_name),
                "msg_type": str(topic_type),
                "timestamp_ns": int(ts_ns),
                "data": payload,
            }
        )
    return messages, opaque


class Ros2NodeConnector(Connector):
    """Implements ``import``, S2 simulation-only ``step``, and ``validate_target``."""

    # ---------------------------------------------------------- admission
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        result = evaluate(self.manifest, request, missing_tools=self.missing_tools())
        if result.outcome is not Outcome.OK:
            return result
        if request.direction == "step" and not request.target_is_simulation:
            result.outcome = Outcome.REFUSED
            result.reasons.append(NO_HARDWARE)
        result.checks.append(
            {
                "check": "ros2_simulation_only",
                "passed": result.outcome is Outcome.OK,
                "detail": "simulation and recorded-bag replay only (SPEC 23.9)",
            }
        )
        return result

    # ------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            raw = load_document(src.data)
            binding = validate_binding(raw)
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        except Ros2Error as exc:
            if exc.refused:
                return OperationResult.refused("import", self.id, [str(exc)])
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )

        origin = Origin(self.id, src.hash)
        graph = CIRGraph()
        agent_id = f"ros2:{binding['node_name']}"
        order = 0
        graph.add_node(
            Node(
                agent_id,
                NodeKind.AGENT,
                origin,
                {
                    "name": binding["node_name"],
                    "ros_distro": binding["ros_distro"],
                    "simulation_only": True,
                    "order": order,
                },
            )
        )
        order += 1

        continuous_factors: list[str] = []
        qos_count = 0

        for sub in binding["subscribed_topics"]:
            factor = str(sub["factor"])
            domain = dict(sub["domain"])
            if sub.get("qos"):
                qos_count += 1
            attrs: dict[str, Any] = {
                "name": factor,
                "role": Role.OBSERVATION.value,
                "topic": sub["topic"],
                "msg_type": sub["msg_type"],
                "order": order,
            }
            if sub.get("units"):
                attrs["units"] = str(sub["units"])
            if domain["type"] == "categorical":
                labels = [str(x) for x in (domain.get("labels") or [])]
                size = int(domain.get("size") or len(labels))
                if size < 1:
                    return OperationResult.failed(
                        "import", self.id, f"{factor}: categorical domain size must be >= 1"
                    )
                attrs["dtype"] = "integer"
                attrs["dimensions"] = [size, 1]
                attrs["domain"] = {
                    "type": "categorical",
                    "size": size,
                    **({"labels": labels} if labels else {}),
                }
            else:
                dim = int(domain.get("dim", 1))
                attrs["dtype"] = "float"
                attrs["dimensions"] = [dim]
                cont_dom: dict[str, Any] = {"type": "continuous", "dim": dim}
                if domain.get("low") is not None and domain.get("high") is not None:
                    cont_dom["low"] = [float(x) for x in domain["low"]]
                    cont_dom["high"] = [float(x) for x in domain["high"]]
                attrs["domain"] = cont_dom
                continuous_factors.append(factor)
            var_id = f"v:{factor}"
            graph.add_node(Node(var_id, NodeKind.VARIABLE, origin, attrs))
            graph.add_edge(
                Edge(agent_id, var_id, EdgeKind.OBSERVES, origin, {"topic": sub["topic"]})
            )
            order += 1

        for pub in binding["published_topics"]:
            factor = str(pub["factor"])
            labels = [str(a["label"]) for a in pub["actions"]]
            if pub.get("qos"):
                qos_count += 1
            var_id = f"v:{factor}"
            graph.add_node(
                Node(
                    var_id,
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": factor,
                        "role": Role.ACTION.value,
                        "dtype": "integer",
                        "dimensions": [len(labels), 1],
                        "domain": {
                            "type": "categorical",
                            "size": len(labels),
                            "labels": labels,
                        },
                        "topic": pub["topic"],
                        "msg_type": pub["msg_type"],
                        "order": order,
                    },
                )
            )
            graph.add_edge(
                Edge(agent_id, var_id, EdgeKind.CONTROLS, origin, {"topic": pub["topic"]})
            )
            order += 1

        graph.metadata = {
            "model_name": f"ros2:{binding['node_name']}",
            "model_kind": "hybrid" if continuous_factors else "discrete",
            "model_kinds": ["factored", "continuous"] if continuous_factors else ["factored"],
            "ros2": {
                "node_name": binding["node_name"],
                "ros_distro": binding["ros_distro"],
                "simulation_only": True,
                "subscribed_topics": [s["topic"] for s in binding["subscribed_topics"]],
                "published_topics": [p["topic"] for p in binding["published_topics"]],
            },
            "completion_required": [
                "hidden states, A, B, C, D: ROS 2 node bindings declare topic interfaces only"
            ],
        }
        loss = LossReport(self.id, "import", self.claimed_level("import") or Level.L1)
        loss.add(
            LossItem(
                "LOSS-ROS2-DYNAMICS",
                LossSeverity.WARN,
                "plant and simulator dynamics live outside the ROS 2 topic binding; only "
                "agent, observation and action interfaces are imported",
            )
        )
        if qos_count:
            loss.add(
                LossItem(
                    "LOSS-ROS2-QOS",
                    LossSeverity.INFO,
                    f"{qos_count} topic QoS profile(s) kept outside CIR dynamics",
                )
            )
        if continuous_factors:
            loss.add(
                LossItem(
                    "LOSS-ROS2-CONTINUOUS-OBSERVATION",
                    LossSeverity.INFO,
                    "continuous ROS 2 topic modalities require a discretization map for "
                    "discrete models (core.discretize)",
                    scope=",".join(continuous_factors),
                )
            )
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=validate(graph),
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={
                "node_name": binding["node_name"],
                "subscribed_topics": len(binding["subscribed_topics"]),
                "published_topics": len(binding["published_topics"]),
            },
        ).settle()

    # ------------------------------------------------------------ step
    def step(self, session: dict[str, Any], inp: dict[str, Any]) -> OperationResult:
        target = str(inp.get("target", "simulation"))
        if target.split(":", 1)[0] != "simulation":
            return OperationResult.refused("step", self.id, [f"{NO_HARDWARE}; got {target!r}"])
        if not isinstance(session, Mapping) or "binding" not in session:
            return OperationResult.failed("step", self.id, "session requires a ROS 2 binding")
        try:
            binding = validate_binding(session["binding"])
        except Ros2Error as exc:
            if exc.refused:
                return OperationResult.refused("step", self.id, [str(exc)])
            return OperationResult.failed("step", self.id, f"binding: {exc}")

        opaque_cdr = 0
        if session.get("bag_path") is not None:
            try:
                bag, opaque_cdr = read_rosbag2_sqlite(Path(str(session["bag_path"])))
            except Ros2Error as exc:
                return OperationResult.failed("step", self.id, str(exc))
        else:
            raw_bag = session.get("bag")
            if not isinstance(raw_bag, list):
                return OperationResult.failed(
                    "step", self.id, "session requires bag (list of recorded messages) or bag_path"
                )
            if len(raw_bag) > MAX_BAG_MESSAGES:
                return OperationResult.refused(
                    "step", self.id, [f"bag exceeds {MAX_BAG_MESSAGES} messages (GC-PRF-001)"]
                )
            bag = [dict(m) for m in raw_bag if isinstance(m, Mapping)]

        cursor = 0 if inp.get("reset") else int(session.get("cursor", 0))
        published_history = [] if inp.get("reset") else list(session.get("published") or [])
        if len(published_history) >= MAX_STEPS:
            return OperationResult.refused(
                "step", self.id, [f"session exceeds {MAX_STEPS} steps (GC-PRF-001)"]
            )

        subs_by_topic = {str(s["topic"]): s for s in binding["subscribed_topics"]}
        pubs_by_factor = {str(p["factor"]): p for p in binding["published_topics"]}

        # Publish simulated action if supplied and not reset
        published_now: list[dict[str, Any]] = []
        if not inp.get("reset") and inp.get("action") is not None:
            act_req = inp["action"]
            if not isinstance(act_req, Mapping):
                return OperationResult.failed(
                    "step",
                    self.id,
                    "action must map published factor names to action index or label",
                )
            for factor, choice in sorted(act_req.items()):
                pub = pubs_by_factor.get(str(factor))
                if pub is None:
                    return OperationResult.failed(
                        "step", self.id, f"unknown published action factor {factor!r}"
                    )
                actions = pub["actions"]
                if isinstance(choice, str):
                    matched = next((a for a in actions if a["label"] == choice), None)
                    if matched is None:
                        return OperationResult.failed(
                            "step", self.id, f"{factor}: unknown action label {choice!r}"
                        )
                elif (
                    isinstance(choice, int)
                    and not isinstance(choice, bool)
                    and 0 <= choice < len(actions)
                ):
                    matched = actions[choice]
                else:
                    return OperationResult.failed(
                        "step", self.id, f"{factor}: invalid action choice {choice!r}"
                    )
                entry = {
                    "topic": pub["topic"],
                    "msg_type": pub["msg_type"],
                    "factor": factor,
                    "label": matched["label"],
                    "payload": matched.get("payload", {}),
                    "simulated": True,
                }
                published_now.append(entry)
                published_history.append(entry)

        # Replay next batch of recorded bag messages (default 1 message per step, or batch_size)
        batch = int(inp.get("batch_size", 1))
        if batch < 1:
            return OperationResult.failed("step", self.id, "batch_size must be >= 1")
        sliced = bag[cursor : cursor + batch]
        next_cursor = cursor + len(sliced)

        observations: list[dict[str, Any]] = []
        for msg in sliced:
            topic = str(msg.get("topic") or "")
            sub = subs_by_topic.get(topic)
            if sub is None:
                continue
            obs = self._map_observation(sub, msg)
            observations.append(obs)

        loss = LossReport(self.id, "step", self.claimed_level("step") or Level.L1)
        if opaque_cdr:
            loss.add(
                LossItem(
                    "LOSS-ROS2-CDR-OPAQUE",
                    LossSeverity.INFO,
                    f"{opaque_cdr} binary CDR message(s) in sqlite3 bag recorded by byte length "
                    "and digest only",
                )
            )

        next_session: dict[str, Any] = {
            **{k: v for k, v in session.items() if k not in ("cursor", "published")},
            "binding": binding,
            "cursor": next_cursor,
            "published": published_history,
        }
        trajectory = {
            "node_name": binding["node_name"],
            "cursor": next_cursor,
            "observations": observations,
            "published": published_history,
        }
        return OperationResult(
            "step",
            self.id,
            Outcome.OK,
            loss=loss,
            data={
                "t": len(published_history),
                "cursor": next_cursor,
                "observations": observations,
                "published": published_now,
                "done": next_cursor >= len(bag),
                "session": next_session,
                "trajectory_hash": content_hash(trajectory),
                "target": target,
            },
        ).settle()

    @staticmethod
    def _map_observation(sub: Mapping[str, Any], msg: Mapping[str, Any]) -> dict[str, Any]:
        raw_val = msg.get("data")
        obs: dict[str, Any] = {
            "topic": sub["topic"],
            "factor": sub["factor"],
            "timestamp_ns": int(msg.get("timestamp_ns", 0)),
            "raw": raw_val,
        }
        domain = sub["domain"]
        if domain["type"] == "categorical":
            labels = list(domain.get("labels") or [])
            val = (
                raw_val.get("value")
                if isinstance(raw_val, Mapping) and "value" in raw_val
                else raw_val
            )
            if isinstance(val, str) and val in labels:
                obs["value"] = {"type": "categorical", "index": labels.index(val), "label": val}
            elif isinstance(val, int) and not isinstance(val, bool):
                obs["value"] = {"type": "categorical", "index": val}
            else:
                obs["value"] = {"type": "raw", "data": raw_val}
        else:
            val = (
                raw_val.get("value")
                if isinstance(raw_val, Mapping) and "value" in raw_val
                else raw_val
            )
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if sub.get("discretize"):
                    binned = from_declaration(sub["discretize"]).apply(float(val))
                    obs["value"] = {"type": "categorical", "index": binned.index}
                else:
                    obs["value"] = {"type": "continuous", "vector": [float(val)]}
            elif isinstance(val, list) and all(isinstance(x, (int, float)) for x in val):
                obs["value"] = {"type": "continuous", "vector": [float(x) for x in val]}
            else:
                obs["value"] = {"type": "raw", "data": raw_val}
        return obs

    # ---------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        diagnostics: list[Diagnostic] = []
        try:
            raw = load_document(artifact.data)
            binding = validate_binding(raw)
        except (CatalogError, Ros2Error) as exc:
            diagnostics.append(error(f"{CODE}-001", str(exc)))
            return OperationResult(
                "validate_target",
                self.id,
                Outcome.REFUSED if isinstance(exc, Ros2Error) and exc.refused else Outcome.FAILED,
                inputs=[artifact.ref()],
                diagnostics=diagnostics,
                reasons=[str(exc)],
                data={"valid": False},
            )
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            data={
                "valid": True,
                "node_name": binding["node_name"],
                "simulation_only": True,
            },
        ).settle()
