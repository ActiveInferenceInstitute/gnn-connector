"""The six distinct operation outcomes (GC-ARCH-005, SPEC 16.1)."""

from __future__ import annotations

from enum import StrEnum


class Outcome(StrEnum):
    """Result of any connector or framework operation. Never collapse these."""

    OK = "ok"
    OK_WITH_WARNINGS = "ok_with_warnings"
    UNSUPPORTED = "unsupported"  # not implemented by design
    UNAVAILABLE = "unavailable"  # a dependency or tool is missing or incompatible
    REFUSED = "refused"  # policy, safety, or resource bounds disallow it
    FAILED = "failed"  # unexpected error or invalid input

    @property
    def succeeded(self) -> bool:
        return self in (Outcome.OK, Outcome.OK_WITH_WARNINGS)


# GNN exit-code convention: 0 success, 1 error, 2 success with warnings/skipped.
EXIT_CODES: dict[Outcome, int] = {
    Outcome.OK: 0,
    Outcome.OK_WITH_WARNINGS: 2,
    Outcome.UNSUPPORTED: 2,
    Outcome.UNAVAILABLE: 2,
    Outcome.REFUSED: 1,
    Outcome.FAILED: 1,
}

_SEVERITY_ORDER = [
    Outcome.OK,
    Outcome.OK_WITH_WARNINGS,
    Outcome.UNSUPPORTED,
    Outcome.UNAVAILABLE,
    Outcome.REFUSED,
    Outcome.FAILED,
]


def exit_code(outcome: Outcome) -> int:
    return EXIT_CODES[outcome]


def worst(outcomes: list[Outcome]) -> Outcome:
    """The most severe outcome in ``outcomes`` (``ok`` for an empty list)."""
    if not outcomes:
        return Outcome.OK
    return max(outcomes, key=_SEVERITY_ORDER.index)
