"""Storm 2.0 command-line output and scheduler files.

The optional live controls in ``tests/contract/test_storm.py`` exercise both
executables. Storm prints the scheduler export and its result on the same line.

* ``storm``: ``Model checking property "<name>": <formula> ...`` then
  ``Result (for initial states): <value>`` where the value may be followed by
  `` (approx. <double>)`` and ``. Exact solution.`` or
  ``. Solution bounds: [<lo>, <hi>]``; ``inf`` for infinity.
* ``storm-pomdp --belief-exploration``: ``Result: <value>`` or
  ``Result: [<lo>, <hi>] (width=<w>)``, optionally `` (approx. ...)``, or
  ``≥ <lo>`` / ``≤ <hi>``; ``Result till abort:`` when interrupted.
* ``--exportscheduler f.json``: a JSON list of ``{"s": <state valuation object
  or index>, "m"?: <memory>, "c": [{"labels"?: [...], "index": n,
  "prob": <number>}]}``.
* errors: lines starting ``ERROR`` (Storm's logger).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

_PROPERTY = re.compile(r'^Model checking property "(?P<name>[^"]*)": (?P<formula>.*) \.\.\.$')
_RESULT = re.compile(r"^Result(?: till abort)?(?: \(for [^)]*\))?: (?P<rest>.*)$")
_NUMBER = r"(?:-?\d+/\d+|-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?|-?inf|\?)"
_INTERVAL = rf"\[({_NUMBER}),\s*({_NUMBER})\]"
_BOUNDS = re.compile(rf"{_INTERVAL}(?: \(width=({_NUMBER})\))?")
_SCALAR = re.compile(rf"({_NUMBER})(?: \(approx\. {_NUMBER}\))?(?:\. Exact solution\.)?")
_SOLUTION = re.compile(rf"{_INTERVAL}(?: \(approx\. {_INTERVAL}\))?\.?")
_ERROR = re.compile(r"^(?:ERROR|.*\bERROR\b)[^:]*: ?(?P<message>.*)$")
MAX_LINES = 1_000_000


class StormOutputError(ValueError):
    """Output that does not have the documented shape."""


def number(text: str) -> float | None:
    text = text.strip()
    if text in ("?", ""):
        return None
    if text in ("inf", "-inf"):
        return float(text)
    try:
        return float(Fraction(text)) if "/" in text else float(text)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


@dataclass
class StormResult:
    property: str
    formula: str | None = None
    value: float | None = None
    bounds: tuple[float | None, float | None] | None = None
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"property": self.property, "value": self.value, "raw": self.raw}
        if self.bounds is not None:
            out["bounds"] = list(self.bounds)
        return out


def parse_value(rest: str) -> tuple[float | None, tuple[float | None, float | None] | None]:
    """A result line's value and bounds (lower, upper)."""
    rest = rest.strip()
    if rest.startswith(("[", "≥", "≤")):
        head, approx, tail = rest.partition(" (approx. ")
        if approx:
            approximation = tail.removesuffix(")")
            if not tail.endswith(")") or not (
                _BOUNDS.fullmatch(approximation)
                or re.fullmatch(rf"[≥≤]?\s*{_NUMBER}", approximation)
            ):
                raise StormOutputError("invalid approximation")
        if head.startswith(("≥", "≤")):
            bound = number(head[1:].strip())
            return None, (bound, None) if head.startswith("≥") else (None, bound)
        found = _BOUNDS.fullmatch(head)
        if found is None:
            raise StormOutputError(f"unreadable bounds {rest[:80]!r}")
        if found[3] is not None:
            width = number(found[3])
            if width is None or not math.isfinite(width) or width < 0:
                raise StormOutputError("invalid interval width")
        low, high = _bounds(found)
        mid = (low + high) / 2 if low is not None and high is not None else None
        return mid, (low, high)
    head, marker, tail = rest.partition(". Solution bounds: ")
    scalar = _SCALAR.fullmatch(head)
    if scalar is None or (value := number(scalar[1])) is None:
        raise StormOutputError(f"unreadable result {rest[:80]!r}")
    if not marker:
        return value, None
    found = _SOLUTION.fullmatch(tail)
    if found is None:
        raise StormOutputError(f"unreadable bounds {rest[:80]!r}")
    low, high = _bounds(found)
    if (low is not None and value < low) or (high is not None and value > high):
        raise StormOutputError("result outside solution bounds")
    return value, (low, high)


def _bounds(found: re.Match[str]) -> tuple[float | None, float | None]:
    low, high = number(found[1]), number(found[2])
    if (low is None and found[1] != "?") or (high is None and found[2] != "?"):
        raise StormOutputError("invalid numeric bounds")
    return low, high


def parse_output(stdout: str) -> tuple[list[StormResult], list[str]]:
    """Results in order, and error messages."""
    results: list[StormResult] = []
    errors: list[str] = []
    pending: StormResult | None = None
    for index, raw in enumerate(stdout.splitlines()):
        if index >= MAX_LINES:
            raise StormOutputError("too many output lines")
        line = raw.strip().removeprefix("Exporting scheduler ... ")
        prop = _PROPERTY.match(line)
        if prop:
            if pending is not None:
                raise StormOutputError(f"missing result for {pending.property}")
            pending = StormResult(prop["name"], prop["formula"])
            continue
        if line.startswith("Model checking property"):
            raise StormOutputError("unreadable property heading")
        result = _RESULT.match(line)
        if result:
            if line.startswith("Result till abort"):
                raise StormOutputError("Storm was interrupted before completing the check")
            target = pending or StormResult(f"property {len(results) + 1}")
            target.value, target.bounds = parse_value(result["rest"])
            target.raw = result["rest"]
            low, high = target.bounds or (None, None)
            values = [v for v in (target.value, low, high) if v is not None]
            if not values or not all(math.isfinite(v) for v in values):
                raise StormOutputError(f"no usable finite result: {target.raw[:80]!r}")
            if low is not None and high is not None and low > high:
                raise StormOutputError(f"reversed result bounds: {target.raw[:80]!r}")
            results.append(target)
            pending = None
            continue
        if line.startswith("ERROR") or " ERROR " in f" {line} ":
            found = _ERROR.match(line)
            errors.append(found["message"] if found else line)
    if pending is not None and not errors:
        raise StormOutputError(f"missing result for {pending.property}")
    return results, errors


@dataclass
class Choice:
    labels: tuple[str, ...]
    probability: float


@dataclass
class SchedulerEntry:
    state: dict[str, int] | int
    choices: list[Choice] = field(default_factory=list)
    memory: int | None = None


def parse_scheduler(text: str) -> list[SchedulerEntry]:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise StormOutputError(f"scheduler is not JSON: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise StormOutputError("expected a nonempty scheduler list")
    out = []
    for item in data:
        if not isinstance(item, dict) or "s" not in item or not isinstance(item.get("c"), list):
            raise StormOutputError("a scheduler entry needs s and c")
        if not item["c"] or "m" in item:
            raise StormOutputError("expected a memoryless choice at each state")
        state = item["s"]
        if isinstance(state, dict):
            if any(type(v) is not int for v in state.values()):
                raise StormOutputError("scheduler valuations must be integers")
        elif not isinstance(state, int):
            raise StormOutputError("a scheduler state is an index or a valuation")
        choices = []
        for choice in item["c"]:
            if not isinstance(choice, dict) or not isinstance(choice.get("labels"), list):
                raise StormOutputError("expected a labelled choice")
            if not all(isinstance(label, str) for label in choice["labels"]):
                raise StormOutputError("choice labels must be strings")
            prob = choice.get("prob", 1)
            value = number(str(prob))
            if value is None or not 0 <= value <= 1:
                raise StormOutputError(f"unreadable choice probability {prob!r}")
            choices.append(Choice(tuple(choice["labels"]), value))
        if not math.isclose(sum(c.probability for c in choices), 1.0):
            raise StormOutputError("scheduler probabilities must sum to one")
        if len({c.labels for c in choices}) != len(choices):
            raise StormOutputError("duplicate scheduler action")
        out.append(SchedulerEntry(state, choices))
    return out
