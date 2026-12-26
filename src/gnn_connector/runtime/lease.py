"""Leased child processes (SPEC 3.4, GC-ARCH-002, GC-PRF-005, GC-SAF-011).

Every external tool, and GNN itself, runs in a child process with:

* an argv list (never a shell),
* CPU-seconds and address-space limits (POSIX ``setrlimit``); JVM tools skip the
  address-space limit (``rlimit_as=False``: the JVM reserves far more virtual
  memory than it uses) and bound the heap with ``-Xmx`` instead,
* a wall-clock timeout,
* an environment allowlist: ambient credentials are not inherited,
* a dedicated scratch working directory,
* capped captured output.

The returned :class:`LeaseRecord` is attested (command, resolved executable,
exit code, measured resource usage).

Network operations are leased too (SPEC 13.1): :func:`lease_network` draws each
admitted operation that contacts hosts from the connector's rate-limit budgets
(:class:`RateLimit`, :class:`RateLimiter`). This module is the one place they
are enforced; connectors never enforce them.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SYSTEMROOT", "TMPDIR")
DEFAULT_OUTPUT_CAP = 32 * 1024 * 1024


@dataclass(frozen=True)
class LeaseLimits:
    cpu_seconds: int = 120
    memory_mb: int = 2048
    wall_seconds: int = 300
    output_bytes: int = DEFAULT_OUTPUT_CAP
    rlimit_as: bool = True  # False for JVM tools: memory is bounded by -Xmx instead

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> LeaseLimits:
        data = data or {}
        return cls(
            cpu_seconds=int(data.get("cpu_seconds", cls.cpu_seconds)),
            memory_mb=int(data.get("memory_mb", cls.memory_mb)),
            wall_seconds=int(data.get("wall_seconds", cls.wall_seconds)),
            rlimit_as=bool(data.get("rlimit_as", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "cpu_seconds": self.cpu_seconds,
            "memory_mb": self.memory_mb,
            "wall_seconds": self.wall_seconds,
        }
        if not self.rlimit_as:
            out["rlimit_as"] = False
        return out


@dataclass
class LeaseRecord:
    command: list[str]
    executable: str | None
    exit_code: int | None
    wall_ms: int
    cpu_seconds: float | None
    max_rss_kb: int | None
    timed_out: bool
    stdout: bytes = field(repr=False, default=b"")
    stderr: bytes = field(repr=False, default=b"")
    truncated: bool = False
    limits: LeaseLimits = field(default_factory=LeaseLimits)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "executable": self.executable,
            "exit_code": self.exit_code,
            "wall_ms": self.wall_ms,
            "cpu_seconds": self.cpu_seconds,
            "max_rss_kb": self.max_rss_kb,
            "timed_out": self.timed_out,
            "truncated": self.truncated,
            "limits": self.limits.to_dict(),
            "error": self.error,
        }


def resolve_executable(name: str) -> str | None:
    """Absolute path for ``name`` (absolute paths are checked as given)."""
    if os.path.isabs(name):
        return name if os.access(name, os.X_OK) else None
    return shutil.which(name)


def _limiter(limits: LeaseLimits) -> Any:
    if sys.platform == "win32":  # pragma: no cover - POSIX only
        return None

    def apply() -> None:  # runs in the child between fork and exec
        import resource

        cpu = limits.cpu_seconds
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
        # Darwin refuses an address-space cap below the process's current virtual
        # size (CPython reserves hundreds of GB), and `setrlimit` raises there.
        # Keep CPU, wall and RSS enforcement; skip the AS cap on that platform.
        if limits.rlimit_as and sys.platform != "darwin":
            mem = limits.memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))

    return apply


def _spawn(
    argv: list[str],
    env: dict[str, str],
    cwd: Path,
    limits: LeaseLimits,
    stdin: bytes | None,
) -> tuple[int | None, bytes, bytes, bool, float | None, int | None]:
    """Run one child and measure *its own* resource usage (``wait4``), so concurrent
    leases (pipeline workers) never see each other's CPU time (GC-PRF-005)."""
    if sys.platform == "win32" or not hasattr(os, "wait4"):  # pragma: no cover
        done = subprocess.run(
            argv,
            input=stdin,
            capture_output=True,
            env=env,
            cwd=str(cwd),
            timeout=limits.wall_seconds,
            check=False,
        )
        return done.returncode, done.stdout, done.stderr, False, None, None
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(cwd),
        preexec_fn=_limiter(limits),
    )
    buffers: dict[str, bytearray] = {"out": bytearray(), "err": bytearray()}
    lock = threading.Lock()

    def drain(name: str, stream: Any) -> None:
        # Keep draining so a verbose child never blocks on a full pipe, but retain
        # only one byte past the cap: ``truncated`` is decided from that byte.
        # Publish the buffer as it grows so a bounded join still returns output.
        kept = buffers[name]
        limit = limits.output_bytes + 1
        try:
            while chunk := stream.read1(65536):
                with lock:
                    if len(kept) < limit:
                        kept.extend(chunk[: limit - len(kept)])
        finally:
            with contextlib.suppress(OSError):
                stream.close()

    readers = [
        threading.Thread(target=drain, args=(n, s), daemon=True)
        for n, s in (("out", proc.stdout), ("err", proc.stderr))
    ]
    for reader in readers:
        reader.start()
    writer: threading.Thread | None = None
    if stdin is not None and proc.stdin is not None:
        stdin_data = stdin
        stdin_stream = proc.stdin

        def feed() -> None:
            try:
                stdin_stream.write(stdin_data)
                stdin_stream.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                with contextlib.suppress(OSError):
                    stdin_stream.close()

        # Write stdin off the wait loop: a child that exits while a descendant
        # keeps the pipe open must not block the deadline check.
        writer = threading.Thread(target=feed, daemon=True)
        writer.start()
    deadline = time.monotonic() + limits.wall_seconds
    timed_out = False
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() > deadline:
            timed_out = True
            proc.kill()
            pid, status, usage = os.wait4(proc.pid, 0)
            break
        time.sleep(0.005)
    proc.returncode = os.waitstatus_to_exitcode(status)
    # Bound the joins: a descendant can hold a pipe open after the child exits,
    # so do not wait out the whole wall budget once the child is gone. A small
    # post-exit grace still drains buffered output (and output from a killed child).
    grace = min(0.25, max(0.05, limits.wall_seconds * 0.1))
    now = time.monotonic()
    join_until = now + grace if timed_out else min(deadline, now + grace)
    for reader in readers:
        reader.join(max(0.0, join_until - time.monotonic()))
    if writer is not None:
        writer.join(max(0.0, join_until - time.monotonic()))
    cpu = round(usage.ru_utime + usage.ru_stime, 3)
    exit_code = None if timed_out else proc.returncode
    with lock:
        stdout, stderr = bytes(buffers["out"]), bytes(buffers["err"])
    return (
        exit_code,
        stdout,
        stderr,
        timed_out,
        cpu,
        usage.ru_maxrss,
    )


def run_lease(
    argv: Sequence[str],
    *,
    limits: LeaseLimits | None = None,
    env: Mapping[str, str] | None = None,
    env_allow: Sequence[str] = DEFAULT_ENV_ALLOW,
    stdin: bytes | None = None,
    cwd: Path | None = None,
) -> LeaseRecord:
    """Run ``argv`` under a lease. Never raises for tool failures; inspect the record."""
    limits = limits or LeaseLimits()
    command = [str(a) for a in argv]
    executable = resolve_executable(command[0]) if command else None
    if executable is None:
        return LeaseRecord(
            command,
            None,
            None,
            0,
            None,
            None,
            False,
            limits=limits,
            error=f"executable not found: {command[0] if command else '<empty>'}",
        )
    child_env = {k: os.environ[k] for k in env_allow if k in os.environ}
    child_env.update({"PYTHONNOUSERSITE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    if env:
        child_env.update(env)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="gnn-connector-lease-") as scratch:
        try:
            exit_code, stdout, stderr, timed_out, cpu, max_rss = _spawn(
                [executable, *command[1:]],
                child_env,
                Path(cwd) if cwd else Path(scratch),
                limits,
                stdin,
            )
        except OSError as exc:
            return LeaseRecord(
                command,
                executable,
                None,
                0,
                None,
                None,
                False,
                limits=limits,
                error=f"could not start: {exc}",
            )
    wall_ms = int((time.monotonic() - started) * 1000)
    truncated = len(stdout) > limits.output_bytes or len(stderr) > limits.output_bytes
    return LeaseRecord(
        command=command,
        executable=executable,
        exit_code=exit_code,
        wall_ms=wall_ms,
        cpu_seconds=cpu,
        max_rss_kb=max_rss,
        timed_out=timed_out,
        stdout=stdout[: limits.output_bytes],
        stderr=stderr[: limits.output_bytes],
        truncated=truncated,
        limits=limits,
    )


# -- S1 network rate limits (SPEC 13.1) ---------------------------------------

RATE_SCOPES = ("host", "connector")


@dataclass(frozen=True)
class RateLimit:
    """A request budget: at most ``requests`` per ``window_seconds``, counted per host
    or across all hosts of one connector (``scope``). ``source`` names who set it:
    the connector's ``manifest`` or the ``operator``'s policy."""

    requests: int
    window_seconds: int
    scope: str = "connector"
    source: str = "manifest"

    def __post_init__(self) -> None:
        for name in ("requests", "window_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"rate limit {name} must be an integer >= 1, not {value!r}")
        if self.scope not in RATE_SCOPES:
            raise ValueError(f"rate limit scope must be one of {RATE_SCOPES}, not {self.scope!r}")

    @classmethod
    def from_dict(cls, data: Any, *, source: str) -> RateLimit:
        """From a manifest's ``runtime.rate_limit`` or an operator's limit (``scope``
        defaults to ``connector``; ``basis`` documents the figure and is not read)."""
        if not isinstance(data, Mapping):
            raise ValueError(f"rate limit must be a mapping, not {data!r}")
        unknown = set(data) - {"requests", "window_seconds", "scope", "basis"}
        if unknown:
            raise ValueError(f"rate limit has unknown keys {sorted(unknown)}")
        missing = {"requests", "window_seconds"} - set(data)
        if missing:
            raise ValueError(f"rate limit misses {sorted(missing)}")
        return cls(
            requests=data["requests"],
            window_seconds=data["window_seconds"],
            scope=str(data.get("scope", "connector")),
            source=source,
        )

    def describe(self) -> str:
        per = "per host" if self.scope == "host" else "per connector"
        return f"{self.requests} requests per {self.window_seconds} s {per} ({self.source})"


def effective_rate_limits(
    declared: RateLimit, operator: Sequence[RateLimit] = ()
) -> tuple[RateLimit, ...]:
    """The budgets one connector's network operations draw from.

    The operator only tightens: every operator limit is enforced beside the
    manifest's, so the effective limit is the minimum of the two. One with the
    same window and scope as a budget already present keeps the smaller request
    count; any other is added as a further budget (a request must fit all)."""
    budgets: list[RateLimit] = [declared]
    for limit in operator:
        for index, budget in enumerate(budgets):
            if (budget.window_seconds, budget.scope) == (limit.window_seconds, limit.scope):
                if limit.requests < budget.requests:
                    budgets[index] = limit
                break
        else:
            budgets.append(limit)
    return tuple(budgets)


class RateLimiter:
    """Sliding-window request budgets for network operations (SPEC 13.1).

    Refuse, never wait: :meth:`acquire` either draws one request per host from
    every budget, or draws nothing and returns why, with the time until enough
    requests free. A request at time ``t`` counts until ``t + window_seconds``.
    The clock is injectable (``time.monotonic`` by default), so the budget is
    deterministic under test. One limiter serves the whole process
    (:data:`RATE_LIMITER`); separate processes do not share it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._log: dict[tuple[str, str, int, str], deque[float]] = {}

    def acquire(
        self, connector_id: str, hosts: Sequence[str], budgets: Sequence[RateLimit]
    ) -> list[str]:
        """Draw for one operation that contacts ``hosts``; ``[]`` when granted."""
        names = sorted({host.lower().rstrip(".") for host in hosts})
        if not names:
            return []
        with self._lock:
            now = self._clock()
            reasons: list[str] = []
            draws: list[tuple[deque[float], int]] = []
            for budget in budgets:
                if budget.scope == "host":
                    wanted = [(name, f"host {name}", 1) for name in names]
                else:
                    wanted = [("*", "all hosts", len(names))]
                for key, where, count in wanted:
                    log = self._log.setdefault(
                        (connector_id, budget.scope, budget.window_seconds, key), deque()
                    )
                    while log and log[0] + budget.window_seconds <= now:
                        log.popleft()
                    if count > budget.requests:
                        reasons.append(
                            f"rate limit: {connector_id} would contact {count} hosts in one "
                            f"operation, more than {budget.describe()} allows"
                        )
                    elif len(log) + count > budget.requests:
                        frees = log[len(log) + count - budget.requests - 1]
                        retry = frees + budget.window_seconds - now
                        reasons.append(
                            f"rate limit exhausted for {connector_id} ({where}): "
                            f"{budget.describe()}; retry after {retry:.3f} s"
                        )
                    else:
                        draws.append((log, count))
            if reasons:
                return reasons
            for log, count in draws:
                log.extend([now] * count)
            return []


RATE_LIMITER = RateLimiter()


def lease_network(
    connector_id: str, hosts: Sequence[str], budgets: Sequence[RateLimit]
) -> list[str]:
    """Lease one admitted network operation: draw it from ``budgets`` on the
    process-wide :data:`RATE_LIMITER`. ``[]`` grants it; otherwise the reasons it
    is refused (an exhausted budget is never waited for)."""
    return RATE_LIMITER.acquire(connector_id, hosts, budgets)
