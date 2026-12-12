"""GNN bridge record -> GNN-CIR (SPEC 4.6, read in reverse).

The record (``gnn-connector/gnn-record/v1``) combines GNN's parser, headless
extractor and model-kind detector. Mapping:

* every tensor GNN extracts, or every ``InitialParameterization`` array, is a
  ``Distribution`` (A/B/C/D/E or F/H/Q/R/prior_mean/prior_cov/goal_mean/...);
* every other declared variable is a ``Variable`` whose role comes, in order,
  from its ontology term (time, policy, free energy -> ``auxiliary``), GNN's
  extracted factor lists, then the parser's variable type;
* every GNN connection becomes ``depends_on`` edges that keep the operator and
  the connection index, so the emitter regroups ``(a,b)>c`` exactly;
* model-level fields, ``ModelParameters`` and verbatim extra sections
  (``Equations``, ``Time``, custom sections such as ``BPLBinding``) live in
  ``metadata``.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.core.fidelity import nested_shape
from gnn_connector.core.loss import LossItem, LossSeverity

CONNECTOR_ID = "gnn.model"
CANONICAL_B = ["next_state", "previous_state", "action"]
AUX_TERMS = frozenset(
    {
        "Time",
        "ExpectedFreeEnergy",
        "PolicyVector",
        "Policy",
        "VariationalFreeEnergy",
        "FreeEnergy",
        "TimeHorizon",
        "Precision",
        "PolicyPrecision",
    }
)
_FAMILIES = (
    "prior_mean",
    "prior_cov",
    "goal_mean",
    "control_gain",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "H",
    "Q",
    "R",
)
_NORMALIZATION = {"A": "column", "B": "column", "D": "sum", "E": "sum"}
_OPS = {"directed": ">", "undirected": "-"}


def family_of(name: str) -> str:
    for family in _FAMILIES:
        if name == family or name.startswith(family + "_"):
            return family
    return "other"


def var_id(name: str) -> str:
    return f"v:{name}"


def dist_id(name: str) -> str:
    return f"d:{name}"


def parse_declaration(decl: str | None) -> tuple[list[Any], str | None]:
    """``"4,1,type=float"`` -> ([4, 1], "float"); symbolic dimensions stay strings."""
    dims: list[Any] = []
    dtype = None
    for item in (decl or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            key, _, value = item.partition("=")
            if key.strip() == "type":
                dtype = value.strip()
        else:
            dims.append(int(item) if item.isdigit() else item)
    return dims, dtype


def _domain(dims: list[Any], continuous: bool) -> dict[str, Any]:
    first = dims[0] if dims and isinstance(dims[0], int) else None
    if continuous:
        return {"type": "continuous", "dim": first}
    return {"type": "categorical", "size": first}


def _role(name: str, var_type: str | None, term: str | None, ext: dict[str, Any] | None) -> Role:
    if term in AUX_TERMS:
        return Role.AUXILIARY
    if ext:
        for item in ext.get("control_factors") or []:
            if item.get("name") == name and item.get("role") == "bookkeeping":
                return Role.AUXILIARY
        lists = (
            ("state_variables", Role.HIDDEN_STATE),
            ("observation_variables", Role.OBSERVATION),
            ("action_variables", Role.ACTION),
        )
        for key, role in lists:
            if any(v.get("name") == name for v in ext.get(key) or []):
                return role
    return {
        "hidden_state": Role.HIDDEN_STATE,
        "observation": Role.OBSERVATION,
        "action": Role.ACTION,
    }.get(var_type or "", Role.AUXILIARY)


def record_to_cir(record: dict[str, Any]) -> CIRGraph:
    model = record["model"]
    ext = record.get("extraction")
    source_hash = record["source"]["sha256"]
    origin = Origin(CONNECTOR_ID, source_hash)
    continuous = bool(ext and ext.get("model_kind") == "continuous")
    matrices: dict[str, Any] = dict((ext or {}).get("matrices") or {})
    provenance: dict[str, Any] = dict((ext or {}).get("matrix_provenance") or {})
    ontology: dict[str, str] = dict(model.get("ontology") or {})
    params = {p["name"]: p for p in model.get("parameters", [])}
    resolution: dict[str, Any] = record.get("ontology_resolution") or {}
    initial = {
        n
        for n, p in params.items()
        if p.get("section") == "InitialParameterization" and isinstance(p.get("value"), list)
    }

    graph = CIRGraph()
    # Which GNN surface produced the record (``reader``) is not part of the
    # model: both readers yield the same record, so the CIR stays identical.
    tool = {key: value for key, value in record["gnn"].items() if key != "reader"}
    graph.provenance = {"tools": [{"name": "gnn", **tool}], "source": record["source"]}
    names: dict[str, str] = {}
    for order, var in enumerate(model.get("variables", [])):
        name = var["name"]
        term = ontology.get(name)
        common: dict[str, Any] = {
            "name": name,
            "order": order,
            "dtype": var.get("data_type"),
            "dimensions": var.get("dimensions"),
        }
        if var.get("declaration"):
            common["declaration"] = var["declaration"]
        if var.get("description"):
            common["description"] = var["description"]
        if term:
            common["ontology"] = [term]
            ident = (resolution.get("labels", {}).get(term) or {}).get("identifier")
            if ident:
                common["ontology_ids"] = [ident]
        if name in matrices or name in initial:
            values = matrices.get(name, params.get(name, {}).get("value"))
            family = family_of(name)
            attrs = {
                **common,
                "family": family,
                "normalization": _NORMALIZATION.get(family, "none"),
                "values": values,
            }
            try:
                attrs["shape"] = nested_shape(values)
            except ValueError:
                attrs["shape"] = None
            info = provenance.get(name) or {}
            if family == "B":
                attrs["orientation"] = list(info.get("canonical_order") or CANONICAL_B)
                if info.get("source_order") and info.get("stored_order") and attrs["shape"]:
                    # Emit dimensions for the stored canonical values, even when the
                    # source declared action-major dimensions of a different shape.
                    attrs["dimensions"] = attrs["shape"]
                    if common.get("declaration"):
                        fields = str(common["declaration"]).split(",")
                        attrs["declaration"] = ",".join(
                            [*map(str, attrs["shape"]), *(f for f in fields if "=" in f)]
                        )
            node = graph.add_node(Node(dist_id(name), NodeKind.DISTRIBUTION, origin, attrs))
        else:
            role = _role(name, var.get("var_type"), term, ext)
            dims = (
                parse_declaration(var["declaration"])[0]
                if var.get("declaration")
                else list(var.get("dimensions") or [])
            )
            attrs = {
                **common,
                "role": role.value,
                "gnn_var_type": var.get("var_type"),
                "domain": _domain(dims, continuous),
            }
            node = graph.add_node(Node(var_id(name), NodeKind.VARIABLE, origin, attrs))
        names[name] = node.id

    for index, conn in enumerate(model.get("connections", [])):
        ctype = conn.get("type") or "undirected"
        op = _OPS.get(ctype)
        if op is None:
            graph.add_loss(
                LossItem(
                    "LOSS-GNN-CONNECTION-TYPE",
                    LossSeverity.WARN,
                    f"connection type {ctype!r} kept as undirected",
                    scope=f"connection[{index}]",
                )
            )
            op = "-"
        for position, source in enumerate(conn["sources"]):
            for target in conn["targets"]:
                for end in (source, target):
                    if end not in names:
                        attrs = {
                            "name": end,
                            "role": Role.AUXILIARY.value,
                            "undeclared": True,
                            "domain": _domain([], continuous),
                        }
                        names[end] = graph.add_node(
                            Node(var_id(end), NodeKind.VARIABLE, origin, attrs)
                        ).id
                graph.add_edge(
                    Edge(
                        names[source],
                        names[target],
                        EdgeKind.DEPENDS_ON,
                        origin,
                        {
                            "gnn_op": op,
                            "directed": op == ">",
                            "connection": index,
                            "group_sources": list(conn["sources"]),
                            "group_targets": list(conn["targets"]),
                            "position": position,
                        },
                    )
                )

    model_parameters = {
        k: v
        for k, v in ((ext or {}).get("model_parameters") or {}).items()
        if k not in matrices and k not in initial
    }
    for name, p in params.items():
        if p.get("section") == "ModelParameters" and name not in model_parameters:
            model_parameters[name] = p.get("value")
    graph.metadata = {
        "model_name": model.get("name"),
        "annotation": model.get("annotation"),
        "gnn_section": model.get("gnn_section"),
        "version_flags": model.get("version_flags"),
        "model_kind": (ext or {}).get("model_kind"),
        "model_kinds": record.get("model_kinds"),
        "model_parameters": model_parameters,
        "sections": dict(model.get("sections") or {}),
        "section_order": list(model.get("section_order") or []),
        "ontology_release": {k: resolution.get(k) for k in ("release", "sha256", "pin_commit")}
        if resolution
        else None,
        "gnn_validated": bool(
            record["parse"]["success"]
            and ext is not None
            and not record.get("extraction_errors")
            and (record.get("typecheck") or {}).get("verdict") is True
        ),
    }
    return graph
