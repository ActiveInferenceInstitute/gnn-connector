"""Operation results shared by every connector method and interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from gnn_connector.core.diagnostics import Diagnostic, has_errors, has_warnings
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome

if TYPE_CHECKING:
    from gnn_connector.cir.graph import CIRGraph


@dataclass(frozen=True)
class Artifact:
    """A produced file: content is text (UTF-8) or bytes."""

    name: str
    media_type: str
    content: str | bytes

    @property
    def data(self) -> bytes:
        return self.content.encode("utf-8") if isinstance(self.content, str) else self.content

    @property
    def hash(self) -> str:
        return sha256_bytes(self.data)

    def ref(self) -> dict[str, str]:
        return {"name": self.name, "hash": self.hash, "media_type": self.media_type}


@dataclass
class OperationResult:
    operation: str
    connector: str
    outcome: Outcome
    diagnostics: list[Diagnostic] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    cir: CIRGraph | None = None
    loss: LossReport | None = None
    reasons: list[str] = field(default_factory=list)
    inputs: list[dict[str, str]] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    tools: list[dict[str, Any]] = field(default_factory=list)
    timing_ms: int = 0

    @classmethod
    def unsupported(cls, operation: str, connector: str, reason: str) -> OperationResult:
        return cls(operation, connector, Outcome.UNSUPPORTED, reasons=[reason])

    @classmethod
    def unavailable(cls, operation: str, connector: str, reason: str) -> OperationResult:
        return cls(operation, connector, Outcome.UNAVAILABLE, reasons=[reason])

    @classmethod
    def refused(cls, operation: str, connector: str, reasons: list[str]) -> OperationResult:
        return cls(operation, connector, Outcome.REFUSED, reasons=list(reasons))

    @classmethod
    def failed(
        cls,
        operation: str,
        connector: str,
        reason: str,
        diagnostics: list[Diagnostic] | None = None,
    ) -> OperationResult:
        return cls(
            operation, connector, Outcome.FAILED, reasons=[reason], diagnostics=diagnostics or []
        )

    def settle(self) -> OperationResult:
        """Derive ok/ok_with_warnings/failed from diagnostics and loss (GC-FID-020)."""
        if not self.outcome.succeeded:
            return self
        if has_errors(self.diagnostics) or (self.loss is not None and self.loss.has_errors):
            self.outcome = Outcome.FAILED
            if not self.reasons:
                self.reasons.append("error-severity diagnostics or loss invalidate the result")
        elif has_warnings(self.diagnostics) or (self.loss is not None and self.loss.has_warnings):
            self.outcome = Outcome.OK_WITH_WARNINGS
        return self

    def artifact(self, name: str) -> Artifact:
        for item in self.artifacts:
            if item.name == name:
                return item
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "operation": self.operation,
            "connector": self.connector,
            "outcome": self.outcome.value,
            "reasons": list(self.reasons),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "artifacts": [a.ref() for a in self.artifacts],
            "inputs": list(self.inputs),
        }
        if self.loss is not None:
            out["loss"] = self.loss.to_dict()
        if self.cir is not None:
            out["cir_graph_id"] = self.cir.graph_id
        if self.data:
            out["data"] = self.data
        if self.tools:
            out["tools"] = self.tools
        return out
