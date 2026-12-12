"""``urdf.robot``: URDF robot descriptions as joint state and action schemas (import only).

URDF (``urdfdom`` 6.0.2, schema ``xsd/urdf.xsd``, versions 1.0 to 1.2) describes
a robot as links joined by joints. This connector keeps what an embodied agent
can sense and move:

* the ``robot`` is an ``Agent`` (``variant: robot``) containing its variables;
* every ``revolute`` and ``prismatic`` joint is a continuous hidden-state
  variable bounded by its ``limit`` (``lower``, ``upper``), in ``rad`` or ``m``;
  a ``continuous`` joint is an unbounded angle; ``planar`` (3) and
  ``floating`` (6) joints are unbounded continuous states of that dimension;
  ``fixed`` joints are kinematic structure only (``metadata.urdf.tree``);
* every *actuated* joint gets a continuous action variable ``u_<joint>``,
  bounded by the joint's ``effort`` limit (``N.m`` or ``N``), wired to the
  joint (``u_j > j``). Actuated means named by a ``transmission`` when the
  document has any; otherwise every movable joint that does not mimic another
  (``options.actuated`` overrides; the rule used is in ``metadata.assumptions``);
* a ``mimic`` joint depends on the joint it mimics (``multiplier``,
  ``offset`` kept on the edge) and is never actuated.

Axes, origins, velocity limits, damping and friction stay on the joint
variables; link masses and inertias in ``metadata.urdf.links``. Visual and
collision geometry, materials, calibration, safety controllers, transmission
details and extension elements (``gazebo``, ``ros2_control``, sensors) are
loss items. URDF has kinematics, not a generative model: the result is a
schema and ``completion_required`` asks for the joint dynamics.
"""

from __future__ import annotations

from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import NodeKind, Origin, Role
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.schemabuild import (
    SchemaBuilder,
    continuous,
    finite,
    import_result,
)
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossSeverity
from gnn_connector.core.results import OperationResult

ID = "urdf.robot"
JOINT_TYPES = ("revolute", "continuous", "prismatic", "fixed", "floating", "planar")
DIMENSION = {"revolute": 1, "continuous": 1, "prismatic": 1, "planar": 3, "floating": 6}
COORDINATES = {
    "planar": ["x", "y", "theta"],
    "floating": ["x", "y", "z", "roll", "pitch", "yaw"],
}
VERSIONS = ("1.0", "1.1", "1.2")
GEOMETRY = ("visual", "collision")
EXTENSIONS_NOTE = "extension elements not read"


class UrdfError(ValueError):
    """A document the URDF reader cannot accept (code, message)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _floats(text: str | None, count: int, what: str) -> list[float] | None:
    if text is None:
        return None
    try:
        values = [float(x) for x in text.split()]
    except ValueError:
        raise UrdfError("GC-URDF-003", f"{what}: {text!r} is not {count} numbers") from None
    if len(values) != count:
        raise UrdfError("GC-URDF-003", f"{what}: {text!r} is not {count} numbers")
    return values


def _number(element: Element | None, attr: str, what: str) -> float | None:
    if element is None or element.get(attr) is None:
        return None
    try:
        return float(str(element.get(attr)))
    except ValueError:
        raise UrdfError("GC-URDF-003", f"{what}: {attr}={element.get(attr)!r}") from None


def _pose(element: Element | None, what: str) -> dict[str, list[float]] | None:
    if element is None:
        return None
    out: dict[str, list[float]] = {}
    for key in ("xyz", "rpy"):
        values = _floats(element.get(key), 3, f"{what} origin {key}")
        if values is not None:
            out[key] = values
    return out or None


class _Reader:
    def __init__(self, root: Element, origin: Origin, actuated: str) -> None:
        self.root, self.actuated = root, actuated
        self.b = SchemaBuilder(origin)
        self.version = str(root.get("version") or "1.0")
        self.links: dict[str, dict[str, Any]] = {}
        self.joints: dict[str, Element] = {}

    # -- links ---------------------------------------------------------------
    def read_links(self) -> None:
        geometry = 0
        for link in xmlsafe.children(self.root, "link"):
            name = link.get("name")
            if not name or name in self.links:
                raise UrdfError("GC-URDF-002", f"link name {name!r} missing or repeated")
            info: dict[str, Any] = {}
            inertial = xmlsafe.child(link, "inertial")
            if inertial is not None:
                mass = _number(xmlsafe.child(inertial, "mass"), "value", f"link {name} mass")
                inertia = xmlsafe.child(inertial, "inertia")
                info["mass_kg"] = mass if mass is not None else 0.0
                if inertia is not None:
                    info["inertia_kg_m2"] = {
                        k: _number(inertia, k, f"link {name} inertia") or 0.0
                        for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
                    }
                pose = _pose(xmlsafe.child(inertial, "origin"), f"link {name} inertial")
                if pose:
                    info["inertial_origin"] = pose
            counts = {g: len(xmlsafe.children(link, g)) for g in GEOMETRY}
            geometry += sum(counts.values())
            info.update({f"{g}_elements": n for g, n in counts.items() if n})
            self.links[name] = info
        if not self.links:
            raise UrdfError("GC-URDF-003", "a robot needs at least one link")
        if geometry:
            self.b.lose(
                "LOSS-URDF-GEOMETRY",
                LossSeverity.INFO,
                f"{geometry} visual/collision element(s) (shapes, meshes, materials) not imported",
            )

    # -- joints --------------------------------------------------------------
    def read_joints(self) -> None:
        children: dict[str, str] = {}
        for joint in xmlsafe.children(self.root, "joint"):
            name = joint.get("name")
            if not name or name in self.joints:
                raise UrdfError("GC-URDF-002", f"joint name {name!r} missing or repeated")
            kind = joint.get("type")
            if kind not in JOINT_TYPES:
                raise UrdfError("GC-URDF-003", f"joint {name}: unknown type {kind!r}")
            parent = xmlsafe.child(joint, "parent")
            child = xmlsafe.child(joint, "child")
            ends = [e.get("link") if e is not None else None for e in (parent, child)]
            for end in ends:
                if end not in self.links:
                    raise UrdfError("GC-URDF-003", f"joint {name}: unknown link {end!r}")
            if ends[1] in children:
                raise UrdfError(
                    "GC-URDF-003", f"link {ends[1]} is the child of two joints: not a tree"
                )
            children[str(ends[1])] = name
            self.joints[name] = joint
        roots = [link for link in self.links if link not in children]
        if len(roots) != 1:
            raise UrdfError(
                "GC-URDF-003", f"the kinematic tree needs exactly one root link, found {roots}"
            )
        self.root_link = roots[0]
        self.parent_of = children  # child link -> joint

    def limit(self, name: str, joint: Element, kind: str) -> dict[str, float | None]:
        element = xmlsafe.child(joint, "limit")
        if element is None:
            if kind in ("revolute", "prismatic"):
                raise UrdfError("GC-URDF-003", f"joint {name}: {kind} joints need a limit")
            return {}
        what = f"joint {name} limit"
        out = {k: _number(element, k, what) for k in ("lower", "upper", "effort", "velocity")}
        if kind in ("revolute", "prismatic"):
            if self.version == "1.2" and (out["lower"] is None or out["upper"] is None):
                raise UrdfError(
                    "GC-URDF-003", f"joint {name}: URDF 1.2 needs both lower and upper limits"
                )
            # URDF 1.0/1.1 default a missing position limit to 0 (urdfdom joint.cpp)
            low = out["lower"] = 0.0 if out["lower"] is None else out["lower"]
            high = out["upper"] = 0.0 if out["upper"] is None else out["upper"]
            if high < low:
                raise UrdfError("GC-URDF-003", f"joint {name}: upper limit below lower limit")
        return out

    def actuated_joints(self) -> tuple[set[str], str]:
        movable = {n for n, j in self.joints.items() if j.get("type") != "fixed"}
        mimics = {n for n, j in self.joints.items() if xmlsafe.child(j, "mimic") is not None}
        named: set[str] = set()
        for transmission in xmlsafe.children(self.root, "transmission"):
            for joint in xmlsafe.children(transmission, "joint"):
                if joint.get("name"):
                    named.add(str(joint.get("name")))
        unknown = sorted(named - set(self.joints))
        if unknown:
            raise UrdfError("GC-URDF-003", f"transmission names unknown joint(s) {unknown}")
        rule = self.actuated
        if rule == "auto":
            rule = "transmissions" if named else "all"
        if rule == "none":
            return set(), "no joint is actuated (options.actuated = none)"
        if rule == "transmissions":
            return named & movable, "joints named by a transmission are actuated"
        return movable - mimics, "every movable joint that does not mimic another is actuated"

    def build(self) -> None:
        robot = str(self.root.get("name") or "robot")
        agent = self.b.agent(robot, "robot", {"urdf_name": robot})
        actuated, rule = self.actuated_joints()
        names: dict[str, str] = {}
        tree: list[dict[str, Any]] = []
        for jname, joint in self.joints.items():
            kind = str(joint.get("type"))
            parent = str(xmlsafe.child(joint, "parent").get("link"))  # type: ignore[union-attr]
            child = str(xmlsafe.child(joint, "child").get("link"))  # type: ignore[union-attr]
            entry: dict[str, Any] = {"joint": jname, "type": kind, "parent": parent, "child": child}
            pose = _pose(xmlsafe.child(joint, "origin"), f"joint {jname}")
            if pose:
                entry["origin"] = pose
            tree.append(entry)
            limit = self.limit(jname, joint, kind)
            if kind == "fixed":
                continue
            attrs: dict[str, Any] = {
                "urdf_name": jname,
                "urdf_joint_type": kind,
                "parent_link": parent,
                "child_link": child,
                "description": f"{kind} joint {jname} ({parent} -> {child})",
            }
            axis_element = xmlsafe.child(joint, "axis")
            axis = _floats(
                axis_element.get("xyz") if axis_element is not None else None, 3, f"{jname} axis"
            )
            if kind in ("revolute", "continuous", "prismatic"):
                attrs["axis"] = axis or [1.0, 0.0, 0.0]
            if kind in COORDINATES:
                attrs["coordinates"] = COORDINATES[kind]
            if finite(limit.get("velocity")) is not None:
                attrs["velocity_limit"] = limit["velocity"]
            dynamics = xmlsafe.child(joint, "dynamics")
            if dynamics is not None:
                attrs["dynamics"] = {
                    k: _number(dynamics, k, f"joint {jname} dynamics") or 0.0
                    for k in ("damping", "friction")
                }
            lower = finite(limit.get("lower")) if kind in ("revolute", "prismatic") else None
            upper = finite(limit.get("upper")) if kind in ("revolute", "prismatic") else None
            unit = {"prismatic": "m", "revolute": "rad", "continuous": "rad"}.get(kind)
            if kind == "continuous":
                attrs["periodic"] = True
            node = self.b.variable(
                jname,
                Role.HIDDEN_STATE,
                continuous(DIMENSION[kind], lower, upper),
                attrs,
                unit=unit,
            )
            names[jname] = node.id
            self.b.contain(agent.id, node.id)
            if jname in actuated:
                effort = finite(limit.get("effort"))
                action = self.b.variable(
                    f"u_{node.get('name')}",
                    Role.ACTION,
                    continuous(
                        DIMENSION[kind],
                        -effort if effort is not None else None,
                        effort,
                    ),
                    {
                        "actuates": jname,
                        "description": f"{'force' if kind == 'prismatic' else 'torque'} "
                        f"command for joint {jname}",
                    },
                    unit=("N" if kind == "prismatic" else "N.m") if DIMENSION[kind] == 1 else None,
                )
                self.b.contain(agent.id, action.id)
                self.b.connect(action.id, node.id, attrs={"relation": "actuates"})
        for jname, joint in self.joints.items():
            mimic = xmlsafe.child(joint, "mimic")
            if mimic is None or jname not in names:
                continue
            target = str(mimic.get("joint"))
            if target not in names:
                raise UrdfError("GC-URDF-003", f"joint {jname} mimics unknown joint {target!r}")
            what = f"joint {jname} mimic"
            mult = _number(mimic, "multiplier", what)
            off = _number(mimic, "offset", what)
            self.b.graph.nodes[names[jname]].attrs["mimic"] = {
                "joint": target,
                "multiplier": 1.0 if mult is None else mult,
                "offset": 0.0 if off is None else off,
            }
            self.b.connect(names[target], names[jname], attrs={"relation": "mimic"})
        self.losses()
        self.b.finish(
            {
                "model_name": robot,
                "model_kind": "continuous",
                "urdf": {
                    "version": self.version,
                    "root_link": self.root_link,
                    "links": dict(sorted(self.links.items())),
                    "tree": tree,
                },
                "assumptions": {"actuated_joints": rule},
            },
            [
                "dynamics: a transition model for the joint states "
                "(URDF describes kinematics and limits, not a generative model)",
                "observation model: which joint states are sensed, and with what noise",
            ],
        )

    def losses(self) -> None:
        controllers = [
            j
            for j, joint in self.joints.items()
            if xmlsafe.child(joint, "calibration") is not None
            or xmlsafe.child(joint, "safety_controller") is not None
        ]
        if controllers:
            self.b.lose(
                "LOSS-URDF-CONTROLLER",
                LossSeverity.INFO,
                "calibration and safety_controller elements not imported",
                controllers,
            )
        transmissions = xmlsafe.children(self.root, "transmission")
        if transmissions:
            self.b.lose(
                "LOSS-URDF-TRANSMISSION",
                LossSeverity.INFO,
                f"{len(transmissions)} transmission(s) read only as joint-to-actuator links "
                "(types, reductions and hardware interfaces dropped)",
                [str(t.get("name")) for t in transmissions],
            )
        known = {"link", "joint", "transmission", "material"}
        other = sorted({xmlsafe.local(c.tag) for c in self.root} - known)
        if other:
            self.b.lose(
                "LOSS-URDF-EXTENSION",
                LossSeverity.INFO,
                f"{EXTENSIONS_NOTE}: {', '.join(other)}",
                other,
            )


def read_urdf(data: bytes, origin: Origin, actuated: str = "auto") -> SchemaBuilder:
    root = xmlsafe.parse(data)
    if xmlsafe.local(root.tag) != "robot" or xmlsafe.namespace(root.tag) is not None:
        raise xmlsafe.XmlError("root element is not <robot>")
    reader = _Reader(root, origin, actuated)
    if reader.version not in VERSIONS:
        raise UrdfError("GC-URDF-003", f"URDF version {reader.version!r} is not 1.0 to 1.2")
    reader.read_links()
    reader.read_joints()
    reader.build()
    return reader.b


class UrdfRobotConnector(Connector):
    """Import of URDF robot descriptions (``urdf.robot.yaml``)."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = opts.params if opts else {}
        try:
            builder = read_urdf(
                src.data, Origin(self.id, src.hash), str(params.get("actuated", "auto"))
            )
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-URDF-001", str(exc), span=Span(src.name))]
            )
        except UrdfError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        graph = builder.graph
        states = [n for n in graph.nodes_of(NodeKind.VARIABLE) if n.get("role") == "hidden_state"]
        if not states:
            return OperationResult.unsupported(
                "import", self.id, "no movable joint: the robot has no state to model"
            )
        return import_result(
            self.id,
            self.claimed_level("import"),
            src,
            builder,
            {
                "joints": len(states),
                "actuated": sum(1 for n in graph.nodes.values() if n.get("actuates")),
                "links": len(graph.metadata["urdf"]["links"]),
            },
        )
