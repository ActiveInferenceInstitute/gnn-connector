"""Typed diagnostics (SPEC 16.2, 16.3)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

CODE_PATTERN = re.compile(r"^GC-[A-Z0-9]+-[0-9]{3,4}$")


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class Span:
    file: str | None = None
    line: int | None = None
    col: int | None = None
    path: str | None = None  # structural path, e.g. "process_1/task_3"

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Severity
    message: str
    span: Span | None = None
    repair_hint: str | None = None
    origin: str = "core"
    upstream: dict[str, Any] | None = field(default=None)  # verbatim upstream diagnostic

    def __post_init__(self) -> None:
        if not CODE_PATTERN.match(self.code):
            raise ValueError(f"diagnostic code {self.code!r} does not match GC-<NS>-<nnn>")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "origin": self.origin,
        }
        if self.span is not None:
            out["span"] = self.span.to_dict()
        if self.repair_hint:
            out["repair_hint"] = self.repair_hint
        if self.upstream is not None:
            out["upstream"] = self.upstream
        return out


def error(code: str, message: str, **kwargs: Any) -> Diagnostic:
    return Diagnostic(code, Severity.ERROR, message, **kwargs)


def warning(code: str, message: str, **kwargs: Any) -> Diagnostic:
    return Diagnostic(code, Severity.WARNING, message, **kwargs)


def info(code: str, message: str, **kwargs: Any) -> Diagnostic:
    return Diagnostic(code, Severity.INFO, message, **kwargs)


def has_errors(diagnostics: list[Diagnostic]) -> bool:
    return any(d.severity is Severity.ERROR for d in diagnostics)


def has_warnings(diagnostics: list[Diagnostic]) -> bool:
    return any(d.severity is Severity.WARNING for d in diagnostics)
