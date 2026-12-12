"""``attack.matrix``: MITRE ATT&CK techniques and tactics as a hidden-state taxonomy (SPEC 23.7).

ATT&CK publishes its matrices as STIX 2.1 bundles (``mitre-attack/attack-stix-data``):
an ``x-mitre-matrix`` lists its tactics in order (``tactic_refs``), each
``x-mitre-tactic`` has a short name, and each technique (``attack-pattern``)
names its tactics through ``kill_chain_phases`` (``kill_chain_name``
``mitre-attack``, ``phase_name`` the tactic's short name).

Import builds a factored discrete taxonomy:

* ``tactic``: a hidden-state factor whose values are the matrix's tactics in
  matrix order; its ``B_tactic`` is the **declared** support of the tactic
  order (stay, or advance to the next tactic; the last tactic stays), uniform
  over that support as :mod:`cir.builders` records it, never learned; its
  prior is left to complete;
* ``technique``: a categorical factor whose values are the techniques
  (``T....``, sorted), with each technique's tactics in
  ``metadata.attack.membership``.

Identifiers are ATT&CK's external ids (``label_by: external_id``, default) or
names, sorted or in matrix order, so the same release always gives the same
CIR. The release's version, the matrix, the source hash and MITRE's copyright
statement (from the bundle's marking definition) are kept in
``metadata.attack``. Revoked and deprecated objects, sub-techniques (unless
``subtechniques: include``) and everything that is not a tactic or technique
are loss items.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model, transitions_to_b
from gnn_connector.cir.graph import Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.stix.bundle import Bundle, BundleError, external_id, read_bundle
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

CODE = "GC-ATTACK"
CHAINS = ("mitre-attack", "mitre-mobile-attack", "mitre-ics-attack")
SOURCES = ("mitre-attack", "mitre-mobile-attack", "mitre-ics-attack")


def _attack_id(obj: dict[str, Any]) -> str | None:
    for source in SOURCES:
        found = external_id(obj, source)
        if found:
            return found
    return None


def _live(obj: dict[str, Any]) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


class AttackMatrixConnector(Connector):
    """Implements the directions declared in ``attack.matrix.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            bundle = read_bundle(
                src.data, src.name, validate=bool(params.get("validate", True)), code=CODE
            )
        except BundleError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        if bundle.problems:
            return OperationResult.failed(
                "import",
                self.id,
                f"{len(bundle.problems)} invalid STIX object(s)",
                list(bundle.problems[:50]),
            )
        try:
            matrix = self._matrix(bundle, params.get("matrix"))
        except ValueError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-002", str(exc))]
            )
        label_by = str(params.get("label_by", "external_id"))
        tactics: list[tuple[str, str]] = []  # (shortname, label)
        for ref in matrix.get("tactic_refs") or []:
            tactic = bundle.objects.get(str(ref))
            if tactic is None or tactic.get("type") != "x-mitre-tactic":
                return OperationResult.failed(
                    "import", self.id, f"matrix tactic {ref} is not in the bundle"
                )
            label = _attack_id(tactic) if label_by == "external_id" else None
            tactics.append((str(tactic.get("x_mitre_shortname")), label or str(tactic["name"])))
        if not tactics or len({label for _, label in tactics}) != len(tactics):
            return OperationResult.failed("import", self.id, "the matrix has no distinct tactics")
        include_subs = params.get("subtechniques", "exclude") == "include"
        by_short = dict(tactics)
        membership: dict[str, list[str]] = {}
        counted = Counter[str]()
        for pattern in bundle.of_type("attack-pattern"):
            if pattern.get("revoked"):
                counted["revoked"] += 1
                continue
            if pattern.get("x_mitre_deprecated"):
                counted["deprecated"] += 1
                continue
            if pattern.get("x_mitre_is_subtechnique") and not include_subs:
                counted["subtechniques"] += 1
                continue
            label = (_attack_id(pattern) if label_by == "external_id" else None) or str(
                pattern.get("name")
            )
            phases = [
                by_short[str(p.get("phase_name"))]
                for p in pattern.get("kill_chain_phases") or []
                if p.get("kill_chain_name") in CHAINS and str(p.get("phase_name")) in by_short
            ]
            if not phases:
                counted["outside"] += 1
                continue
            if label in membership:
                return OperationResult.failed(
                    "import", self.id, f"technique label {label!r} is not unique"
                )
            order = [t for _, t in tactics]
            membership[label] = sorted(set(phases), key=order.index)
        if not membership:
            return OperationResult.failed("import", self.id, "no technique belongs to the matrix")
        graph = self._graph(src, bundle, matrix, tactics, membership, label_by, include_subs)
        loss = self._loss(bundle, counted)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=validate(graph),
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={
                "matrix": matrix.get("name"),
                "version": graph.metadata["attack"].get("version"),
                "tactics": len(tactics),
                "techniques": len(membership),
            },
        )
        return result.settle()

    @staticmethod
    def _matrix(bundle: Bundle, wanted: Any) -> dict[str, Any]:
        matrices = [m for m in bundle.of_type("x-mitre-matrix") if _live(m)]
        if wanted is not None:
            matrices = [m for m in matrices if wanted in (m.get("name"), _attack_id(m))]
        if len(matrices) != 1:
            names = sorted(str(m.get("name")) for m in bundle.of_type("x-mitre-matrix"))
            raise ValueError(
                f"{len(matrices)} matrices match; choose one with matrix (available: {names})"
            )
        return matrices[0]

    def _graph(
        self,
        src: Source,
        bundle: Bundle,
        matrix: dict[str, Any],
        tactics: list[tuple[str, str]],
        membership: dict[str, list[str]],
        label_by: str,
        include_subs: bool,
    ) -> Any:
        labels = [label for _, label in tactics]
        n = len(labels)
        targets = {(j, 0): [j, min(j + 1, n - 1)] for j in range(n)}
        b, _ = transitions_to_b(n, 1, targets)
        spec = DiscreteModelSpec(
            states=labels,
            b=b,
            actions=["noop"],
            factor="tactic",
            names={"B": "B_tactic", "D": "D_tactic"},
            descriptions={
                "tactic": f"ATT&CK tactics of {matrix.get('name')} in matrix order",
                "B_tactic": "declared support of the tactic order (stay or advance), uniform",
            },
            controllable=False,
        )
        collection = next(iter(bundle.of_type("x-mitre-collection")), {})
        statements = sorted(
            str((m.get("definition") or {}).get("statement"))
            for m in bundle.of_type("marking-definition")
            if (m.get("definition") or {}).get("statement")
        )
        metadata = {
            "model_kinds": ["factored"],
            "assumptions": [
                "B_tactic: the matrix's tactic order as transition support (stay or advance "
                "one tactic, the last stays), uniform over the support; declared, not learned"
            ],
            "attack": {
                "matrix": matrix.get("name"),
                "matrix_id": _attack_id(matrix),
                "domains": matrix.get("x_mitre_domains"),
                "version": collection.get("x_mitre_version"),
                "spec_version": collection.get("x_mitre_attack_spec_version")
                or matrix.get("x_mitre_attack_spec_version"),
                "modified": collection.get("modified") or matrix.get("modified"),
                "source": {"name": src.name, "hash": src.hash},
                "label_by": label_by,
                "subtechniques": "include" if include_subs else "exclude",
                "tactic_order": [{"label": label, "shortname": s} for s, label in tactics],
                "membership": dict(sorted(membership.items())),
                **({"notice": statements} if statements else {}),
            },
        }
        origin = Origin(self.id, src.hash)
        graph = build_discrete_model(spec, origin, metadata=metadata)
        techniques = sorted(membership)
        graph.add_node(
            Node(
                "v:technique",
                NodeKind.VARIABLE,
                origin,
                {
                    "name": "technique",
                    "role": Role.HIDDEN_STATE.value,
                    "dtype": "integer",
                    "dimensions": [len(techniques), 1],
                    "domain": {
                        "type": "categorical",
                        "size": len(techniques),
                        "labels": techniques,
                    },
                    "description": "ATT&CK techniques; tactic membership in metadata.attack",
                    "order": len(graph.nodes),
                },
            )
        )
        graph.metadata["completion_required"] = [
            *graph.metadata.get("completion_required", []),
            "technique: dynamics and its dependence on tactic (membership is a support only)",
        ]
        return graph

    def _loss(self, bundle: Bundle, counted: Counter[str]) -> LossReport:
        loss = LossReport(self.id, "import", self.manifest.fidelity("import") or Level.L1)
        for key, code, what in (
            ("revoked", "LOSS-ATTACK-REVOKED", "revoked technique(s)"),
            ("deprecated", "LOSS-ATTACK-DEPRECATED", "deprecated technique(s)"),
            ("subtechniques", "LOSS-ATTACK-SUBTECHNIQUES", "sub-technique(s) excluded"),
            ("outside", "LOSS-ATTACK-OUTSIDE", "technique(s) with no tactic of the matrix"),
        ):
            if counted[key]:
                loss.add(LossItem(code, LossSeverity.INFO, f"{counted[key]} {what}"))
        others = Counter(
            o["type"]
            for o in bundle.objects.values()
            if o["type"]
            not in (
                "attack-pattern",
                "x-mitre-tactic",
                "x-mitre-matrix",
                "x-mitre-collection",
                "marking-definition",
                "identity",
            )
        )
        if others:
            loss.add(
                LossItem(
                    "LOSS-ATTACK-OBJECTS",
                    LossSeverity.INFO,
                    "not in the taxonomy: "
                    + ", ".join(f"{n} {t}" for t, n in sorted(others.items())),
                )
            )
        loss.add(
            LossItem(
                "LOSS-ATTACK-TEXT",
                LossSeverity.INFO,
                "descriptions, detection notes, platforms and references are not carried",
            )
        )
        return loss
