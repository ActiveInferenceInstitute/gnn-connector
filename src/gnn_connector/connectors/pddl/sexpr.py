"""S-expressions for PDDL, PPDDL and HDDL: a bounded reader and a printer.

``;`` starts a comment; names are case-insensitive in PDDL and are lowered
here. The reader is iterative (deep nesting cannot overflow the stack) and
capped in tokens and depth; nothing is evaluated.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

MAX_TOKENS = 2_000_000
MAX_DEPTH = 64
_TOKEN = re.compile(r"\(|\)|[^\s()]+")
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")

SExpr = str | list["SExpr"]


class SExprError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def strip_comments(text: str) -> str:
    return "\n".join(line.split(";", 1)[0] for line in text.splitlines())


def read_all(text: str, *, max_tokens: int = MAX_TOKENS, max_depth: int = MAX_DEPTH) -> list[SExpr]:
    """Every top-level expression of ``text``."""
    out: list[SExpr] = []
    stack: list[list[SExpr]] = []
    for count, match in enumerate(_TOKEN.finditer(strip_comments(text)), start=1):
        if count > max_tokens:
            raise SExprError("GC-PDDL-003", f"more than {max_tokens} tokens")
        word = match.group()
        if word == "(":
            if len(stack) >= max_depth:
                raise SExprError("GC-PDDL-003", f"nesting deeper than {max_depth}")
            stack.append([])
        elif word == ")":
            if not stack:
                raise SExprError("GC-PDDL-001", "unbalanced ')'")
            done = stack.pop()
            (stack[-1] if stack else out).append(done)
        elif stack:
            stack[-1].append(word.lower())
        else:
            raise SExprError("GC-PDDL-001", f"{word!r} outside parentheses")
    if stack:
        raise SExprError("GC-PDDL-001", "unbalanced '(': the document ends inside an expression")
    return out


def name(text: str, prefix: str = "x") -> str:
    """A PDDL name for ``text``: letters, digits, ``_`` and ``-``, starting with a letter."""
    out = re.sub(r"[^A-Za-z0-9_\-]", "_", str(text)).lower()
    if not out or not out[0].isalpha() or not out.isascii():
        out = f"{prefix}{out}"
    return out


def unique(names: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in names:
        candidate, k = item, 1
        while candidate in seen:
            candidate, k = f"{item}-{k}", k + 1
        seen.add(candidate)
        out.append(candidate)
    return out


def show(expr: SExpr) -> str:
    if isinstance(expr, str):
        return expr
    return "(" + " ".join(show(x) for x in expr) + ")"


def conjunction(literals: Sequence[SExpr]) -> SExpr:
    return ["and", *literals]
