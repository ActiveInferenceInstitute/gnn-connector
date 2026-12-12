"""PRISM 4.11 output: explicit model exports and model-checking results.

Formats (PRISM manual, "Explicit Model Files" and "Exporting The Model", and
PRISM 4.11's own output, captured in ``tests/fixtures/prism/runs.json``):

* ``.sta``: a ``(x,y,...)`` header naming the variables, then ``i:(v,w,...)``;
* ``.tra``: an optional ``# Transitions (TYPE)`` comment, a counts line, then
  ``src dst p [a]`` (DTMC), ``src c dst p [a]`` (MDP) or
  ``src c dst p obs [a]`` (POMDP; a line starting ``-`` gives the initial
  observation). Probabilities are decimals, or exact rationals ``p/q`` with
  ``-exact``;
* results: ``Model checking: <property>`` blocks with ``Result: <value> ...``,
  ``Result bounds: [lo,hi]`` (POMDPs) and, for ``filter(printall, ...)``,
  ``i:(v,w,...)=<value>`` lines; ``Error: ...`` lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

_STATE = re.compile(r"^(\d+):\(([^)]*)\)(?:=(\S+))?$")
_RESULT = re.compile(r"^Result: (\S+)")
_BOUNDS = re.compile(r"^Result bounds: \[([^,\]]+),([^\]]+)\]")
_ERROR = re.compile(r"^Error: (.*)$")
_TYPE = re.compile(r"^#\s*Transitions\s*\((\w+)\)")
MAX_LINES = 2_000_000


class PrismOutputError(ValueError):
    """Output that does not have the documented shape."""


def _value(text: str) -> int:
    if text == "true":
        return 1
    if text == "false":
        return 0
    return int(text)


def parse_states(text: str) -> tuple[list[str], dict[int, tuple[int, ...]]]:
    """``.sta``: variable names and ``index -> values``."""
    names: list[str] = []
    states: dict[int, tuple[int, ...]] = {}
    for line in text.splitlines()[:MAX_LINES]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("(") and not names:
            names = [n.strip() for n in line.strip("()").split(",")]
            continue
        found = _STATE.match(line)
        if found is None:
            raise PrismOutputError(f"unexpected .sta line {line[:80]!r}")
        try:
            states[int(found[1])] = tuple(_value(v.strip()) for v in found[2].split(","))
        except ValueError as exc:
            raise PrismOutputError(f"non-integer state value in {line[:80]!r}") from exc
    if not names:
        raise PrismOutputError(".sta has no variable header")
    return names, states


@dataclass
class Transitions:
    model_type: str
    rows: dict[tuple[int, str | None], dict[int, Fraction]] = field(default_factory=dict)


def parse_transitions(text: str) -> Transitions:
    """``.tra``: rows keyed by (source, action label or None for a DTMC)."""
    model_type = ""
    body: list[str] = []
    for line in text.splitlines()[:MAX_LINES]:
        stripped = line.strip()
        found = _TYPE.match(stripped)
        if found:
            model_type = found[1].lower()
            continue
        if stripped and not stripped.startswith("#"):
            body.append(stripped)
    if not body:
        raise PrismOutputError(".tra is empty")
    out = Transitions(model_type)
    columns = len(body[0].split())
    if not model_type:
        model_type = {2: "dtmc", 3: "mdp", 4: "pomdp"}.get(columns, "")
        out.model_type = model_type
    for line in body[1:]:
        parts = line.split()
        if parts[0] == "-":
            continue  # a POMDP's initial observation
        try:
            if model_type == "dtmc":
                src, dst, prob = int(parts[0]), int(parts[1]), parts[2]
                label = None
            elif model_type in ("mdp", "pomdp"):
                src, dst, prob = int(parts[0]), int(parts[2]), parts[3]
                extra = 5 if model_type == "pomdp" else 4
                label = parts[extra] if len(parts) > extra else f"#{parts[1]}"
            else:
                raise PrismOutputError(f"unsupported model type {model_type!r}")
            value = Fraction(prob)
        except (IndexError, ValueError, ZeroDivisionError) as exc:
            raise PrismOutputError(f"unexpected .tra line {line[:80]!r}") from exc
        row = out.rows.setdefault((src, label), {})
        row[dst] = row.get(dst, Fraction(0)) + value
    return out


@dataclass
class Result:
    property: str
    value: float | None = None
    bounds: tuple[float, float] | None = None
    states: dict[tuple[int, ...], float] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"property": self.property, "value": self.value}
        if self.bounds is not None:
            out["bounds"] = list(self.bounds)
        if self.states:
            out["states"] = len(self.states)
        if self.error is not None:
            out["error"] = self.error
        return out


def _float(text: str) -> float | None:
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return None


def parse_results(text: str) -> tuple[list[Result], list[str]]:
    """Per-property results and errors outside any property (a model that does not parse)."""
    results: list[Result] = []
    errors: list[str] = []
    current: Result | None = None
    for raw in text.splitlines()[:MAX_LINES]:
        line = raw.strip()
        if line.startswith("Model checking: "):
            current = Result(line[len("Model checking: ") :])
            results.append(current)
            continue
        error = _ERROR.match(line)
        if error:
            if current is not None and current.value is None:
                current.error = error[1]
            else:
                errors.append(error[1])
            continue
        if current is None:
            continue
        found = _RESULT.match(line)
        if found:
            current.value = _float(found[1])
            continue
        bounds = _BOUNDS.match(line)
        if bounds:
            lo, hi = _float(bounds[1]), _float(bounds[2])
            if lo is not None and hi is not None:
                current.bounds = (lo, hi)
            continue
        state = _STATE.match(line)
        if state and state[3] is not None:
            value = _float(state[3])
            try:
                values = tuple(_value(v.strip()) for v in state[2].split(","))
            except ValueError:
                continue
            if value is not None:
                current.states[values] = value
    return results, errors
