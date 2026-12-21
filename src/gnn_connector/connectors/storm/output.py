"""Storm 2.0 command-line output and scheduler files.

The shapes below were read from Storm's sources (``moves-rwth/storm`` at
``b1cf237``, after release 2.0.0; ``src/storm-cli/model-handling-main-cli.h``,
``src/storm-pomdp-cli/storm-pomdp.cpp``, ``src/storm/storage/scheduler/
Scheduler.cpp``), not from runs: no Storm binary was available here.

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
_NUMBER = r"(-?inf|-?[0-9][0-9./eE+-]*|\?)"
_BOUNDS = re.compile(r"\[" + _NUMBER + r", " + _NUMBER + r"\]")
_ERROR = re.compile(r"^(?:ERROR|.*\bERROR\b)[^:]*: ?(?P<message>.*)$")
MAX_LINES = 1_000_000


class StormOutputError(ValueError):
    """Output that does not have the documented shape."""


def number(text: str) -> float | None:
    text = text.strip().rstrip(".")
    if text in ("?", ""):
        return None
    if text in ("inf", "-inf"):
        return float(text)
    try:
        return float(Fraction(text))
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
    head = rest.split(" (approx.", 1)[0].split(". Exact solution", 1)[0]
    if head.startswith(("≥", "≤")):
        bound = number(head[1:].strip())
        return None, (bound, None) if head.startswith("≥") else (None, bound)
    bounds = None
    if head.startswith("[") or "Solution bounds" in rest:
        found = _BOUNDS.search(rest)
        if found is None:
            raise StormOutputError(f"unreadable bounds {rest[:80]!r}")
        low, high = number(found.group(1)), number(found.group(2))
        if (low is None and found[1] != "?") or (high is None and found[2] != "?"):
            raise StormOutputError(f"invalid numeric bounds {rest[:80]!r}")
        bounds = (low, high)
        if head.startswith("["):
            mid = (low + high) / 2 if low is not None and high is not None else None
            return mid, bounds
    value = number(head.partition(". Solution bounds")[0])
    if value is None:
        raise StormOutputError(f"unreadable result {rest[:80]!r}")
    return value, bounds


def parse_output(stdout: str) -> tuple[list[StormResult], list[str]]:
    """Results in order, and error messages."""
    results: list[StormResult] = []
    errors: list[str] = []
    pending: StormResult | None = None
    for raw in stdout.splitlines()[:MAX_LINES]:
        line = raw.strip()
        prop = _PROPERTY.match(line)
        if prop:
            pending = StormResult(prop["name"], prop["formula"])
            continue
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
    if not isinstance(data, list):
        raise StormOutputError("a scheduler is a JSON list")
    out = []
    for item in data:
        if not isinstance(item, dict) or "s" not in item or not isinstance(item.get("c"), list):
            raise StormOutputError("a scheduler entry needs s and c")
        state = item["s"]
        if isinstance(state, dict):
            if any(type(v) is not int for v in state.values()):
                raise StormOutputError("scheduler valuations must be integers")
        elif not isinstance(state, int):
            raise StormOutputError("a scheduler state is an index or a valuation")
        choices = []
        for choice in item["c"]:
            if not isinstance(choice, dict) or not isinstance(choice.get("labels", []), list):
                raise StormOutputError("expected an object with optional choice labels")
            prob = choice.get("prob", 1)
            value = number(str(prob))
            if value is None or not 0 <= value <= 1:
                raise StormOutputError(f"unreadable choice probability {prob!r}")
            choices.append(Choice(tuple(str(x) for x in choice.get("labels") or []), value))
        if choices and not math.isclose(sum(c.probability for c in choices), 1.0):
            raise StormOutputError("scheduler probabilities must sum to one")
        memory = item.get("m")
        out.append(SchedulerEntry(state, choices, int(memory) if isinstance(memory, int) else None))
    return out
