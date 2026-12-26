"""Tool-in-the-loop framework: pinned third-party tools, run only in leases.

``bpl.protocol`` established the pattern (a pinned tool in an isolated
environment, run only through leases, live tests under a marker, hermetic tests
that replay captured runs). This module generalizes it so a connector or
service only declares its tool:

* :class:`ToolSpec`, the registry entry: name, pin file
  ``.github/<name>-pin.json``, environment kind (:class:`EnvKind`: a uv venv with
  pinned packages, a Java jar with a sha256, a native binary with a sha256, a
  binary built from pinned sources by the pin's recipe, an unpacked archive with
  a sha256, or a container image digest), allowed subcommands and flags, a
  version probe and a :class:`LeaseProfile` (CPU, memory, wall time, network);
* :func:`locate`: ``GNN_CONNECTOR_<NAME>`` (an explicit path; ``none``, ``off``
  or empty disables the tool), then the project environment ``.tools/<name>/``
  built by ``./run.sh tool-env <name>`` (jars there are checked against the
  pinned sha256; source builds and unpacked archives against the build stamp
  ``build.json`` written from the pin), then ``PATH`` for executables;
* :func:`run`: inputs are written into a fresh scratch directory (the working
  directory), the argv is checked against the allowlist, the tool runs in a
  lease (:mod:`runtime.lease`) and named outputs are read back. A missing tool
  gives a :class:`ToolRun` whose outcome is ``unavailable``, never an exception;
* :func:`identity` and :func:`tool_record`: the version probe and whether the
  tool found is the pinned one;
* :class:`RunStore`: captured runs (``tests/fixtures/<name>/runs.json``) keyed by
  the argv with placeholders (``{tool}``, ``{input0}``, ``{output0}``) and the
  input hashes. The hermetic suite replays them: every call goes through
  :func:`execute`, the one seam the ``replay`` fixture replaces;
* :func:`build`: the environment builder behind ``./run.sh tool-env <name>``.

JVM tools run without an address-space limit (the JVM reserves far more virtual
memory than it uses); their memory is bounded by ``-Xmx`` and the wall-clock
and CPU limits still apply. Network access defaults to ``none``. The API admits
and rate-limits declared reads. Leases never inherit proxy variables or
credentials, and containers run with
``--network=none``. Stronger isolation (namespaces, cgroups) is the host's job.
"""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import functools
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, BinaryIO

from gnn_connector.core.hashing import canonical_json, file_hash, sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime.lease import LeaseLimits, LeaseRecord, run_lease

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = ".tools"
RUNS_SCHEMA = "gnn-connector/tool-runs/v1"
STAMP = "build.json"  # source builds and archives: what was built from which pin
STAMP_SCHEMA = "gnn-connector/tool-build/v1"
REPORT_SCHEMA = "gnn-connector/tool-env-report/v1"
JAVA_ENV_VAR = "GNN_CONNECTOR_JAVA"
DISABLED = ("", "none", "off")
IDENTITY_LIMITS = LeaseLimits(cpu_seconds=30, memory_mb=1024, wall_seconds=60)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_HEX = re.compile(r"^[0-9a-f]{7,64}$")

# Run by the interpreter of a uv-venv tool: the distribution's version and,
# for VCS installs, the commit recorded in ``direct_url.json``.
DISTRIBUTION_PROBE = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "dist = metadata.distribution(sys.argv[1])\n"
    "raw = dist.read_text('direct_url.json')\n"
    "info = json.loads(raw) if raw else {}\n"
    "print(json.dumps({'version': dist.version,"
    " 'commit': (info.get('vcs_info') or {}).get('commit_id')}))\n"
)


class EnvKind(StrEnum):
    UV_VENV = "uv-venv"  # pinned Python packages in .tools/<name>/ (executable in bin/)
    JAR = "jar"  # a Java archive with a pinned sha256, run by `java`
    NATIVE = "native"  # a single binary with a pinned sha256
    SOURCE = "source"  # a binary built from pinned sources (git commits, sha256 archives)
    ARCHIVE = "archive"  # an archive (tar, zip, deb) with a pinned sha256, unpacked
    CONTAINER = "container"  # an image digest, run by docker or podman (declared only here)


BUILT = (EnvKind.SOURCE, EnvKind.ARCHIVE)  # verified against the build stamp, not a download


@dataclass(frozen=True)
class LeaseProfile:
    """Per-tool lease limits. ``jvm`` drops RLIMIT_AS and passes ``-Xmx<memory_mb>m``."""

    cpu_seconds: int = 120
    memory_mb: int = 2048
    wall_seconds: int = 300
    jvm: bool = False
    network: str = "none"

    def limits(self) -> LeaseLimits:
        return LeaseLimits(
            cpu_seconds=self.cpu_seconds,
            memory_mb=self.memory_mb,
            wall_seconds=self.wall_seconds,
            rlimit_as=not self.jvm,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_seconds": self.cpu_seconds,
            "memory_mb": self.memory_mb,
            "wall_seconds": self.wall_seconds,
            "address_space_limit": not self.jvm,
            "network": self.network,
        }


@dataclass(frozen=True)
class ToolSpec:
    """One registry entry. Everything a connector needs to run a pinned tool."""

    name: str
    kind: EnvKind
    executable: str  # venv bin entry, jar or binary file name, path in an archive, or image
    env_var: str
    display: str = ""
    env_dir: str = ""  # default .tools/<name>
    marker: str = ""  # pytest marker of the live tests; default: name
    distribution: str | None = None  # uv-venv: identity from this distribution's metadata
    identity_args: tuple[str, ...] = ("--version",)
    version_pattern: str = r"(?P<version>\d+(?:\.\d+)+)"
    pin_keys: tuple[str, ...] = ("version",)
    subcommands: frozenset[str] | None = None  # allowed first argument
    # allowed options after it; "-T:" matches "-T:5" and "--in=" matches "--in=a.aut"
    flags: tuple[str, ...] | None = None
    profile: LeaseProfile = field(default_factory=LeaseProfile)
    lease_env: Mapping[str, str] = field(default_factory=dict)
    path_lookup: bool = True
    builder: str | None = None  # an external builder script (BPL predates this module)
    license: str = ""
    # A toolset of several programs (mCRL2): the first argument, a subcommand,
    # names a program beside ``executable``; ``executable`` is the presence probe.
    multi_program: bool = False
    # Archives only: a one-time adjustment of the unpacked directory before it is
    # stamped (PRISM: what its own install.sh does).
    post_install: Callable[[Path], None] | None = None

    @property
    def label(self) -> str:
        return self.display or self.name

    @property
    def directory(self) -> str:
        return self.env_dir or f"{TOOLS_DIR}/{self.name}"

    @property
    def pin_file(self) -> str:
        return f".github/{self.name}-pin.json"

    @property
    def test_marker(self) -> str:
        return self.marker or self.name

    @property
    def build_hint(self) -> str:
        if self.builder:
            return f"set {self.env_var} to a provisioned {self.executable}"
        return f"./run.sh tool-env {self.name}"

    def missing_reason(self) -> str:
        return f"{self.label} not found: set {self.env_var}"


@dataclass(frozen=True)
class Location:
    path: str
    origin: str  # env | project-venv | project-env | path
    runtime: str | None = None  # java for jars, docker/podman for containers


# --------------------------------------------------------------- registry
_REGISTRY: dict[str, ToolSpec] = {}


def register(spec: ToolSpec) -> ToolSpec:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", spec.name):
        raise ValueError(f"tool name {spec.name!r} must be lower-case letters, digits, '_'")
    _REGISTRY[spec.name] = spec
    return spec


def get(name: str | ToolSpec) -> ToolSpec:
    if isinstance(name, ToolSpec):
        return name
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown tool {name!r}; registered: {', '.join(names())}") from None


def names() -> list[str]:
    return sorted(_REGISTRY)


def specs() -> list[ToolSpec]:
    return [_REGISTRY[n] for n in names()]


def for_requirement(requirement: Mapping[str, Any]) -> ToolSpec | None:
    """The registered tool a manifest ``tool_requirements`` entry names, if any."""
    wanted = {str(requirement.get("name")), *map(str, requirement.get("executables") or [])}
    for spec in specs():
        if spec.name in wanted or spec.label in wanted:
            return spec
    return None


def read_pin(spec: ToolSpec | str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """The tool's pin (``.github/<name>-pin.json``); empty when absent or unreadable."""
    path = root / get(spec).pin_file
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------- locating
def _bin(directory: Path, name: str) -> Path:
    if sys.platform == "win32":  # pragma: no cover - POSIX CI
        return directory / "Scripts" / f"{name}.exe"
    return directory / "bin" / name


def installed_path(spec: ToolSpec, root: Path) -> Path:
    directory = root / spec.directory
    if spec.kind is EnvKind.UV_VENV:
        return _bin(directory, spec.executable)
    if spec.kind is EnvKind.CONTAINER:
        return directory / "image.json"
    return directory / spec.executable


def locate_java() -> str | None:
    explicit = os.environ.get(JAVA_ENV_VAR)
    if explicit:
        return explicit if os.access(explicit, os.X_OK) else None
    return shutil.which("java")


def locate_container_runtime() -> str | None:
    return shutil.which("docker") or shutil.which("podman")


@functools.cache
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    stat = path.stat()
    return _file_sha256(str(path), stat.st_size, stat.st_mtime_ns)


def _usable(
    spec: ToolSpec, path: str, origin: str, *, pin: dict[str, Any] | None
) -> Location | None:
    """``pin`` is given for project environments: downloaded files must match it."""
    if spec.kind in (EnvKind.UV_VENV, EnvKind.NATIVE, EnvKind.SOURCE, EnvKind.ARCHIVE):
        if not os.access(path, os.X_OK):
            return None
        if spec.kind is EnvKind.NATIVE and pin is not None and not _hash_ok(Path(path), pin):
            return None
        if spec.kind in BUILT and pin is not None and not _stamp_ok(spec, Path(path), pin):
            return None
        return Location(path, origin)
    if spec.kind is EnvKind.JAR:
        if not os.path.isfile(path) or (pin is not None and not _hash_ok(Path(path), pin)):
            return None
        java = locate_java()
        return Location(path, origin, java) if java else None
    runtime = locate_container_runtime()
    if runtime is None:
        return None
    if pin is not None:
        if not os.path.isfile(path):
            return None
        image = f"{pin.get('image')}@{pin.get('digest')}"
        return Location(image, origin, runtime)
    return Location(path, origin, runtime)


def _hash_ok(path: Path, pin: dict[str, Any]) -> bool:
    expected = str(pin.get("sha256") or "")
    return bool(expected) and path.is_file() and file_sha256(path) == expected


PIN_BUILD_KEYS = ("kind", "sources", "build", "artifact", "url", "sha256", "format")
# Archive member selection; part of the digest only when the pin uses it, so the
# stamps of archives unpacked whole keep their digest.
PIN_SELECT_KEYS = ("strip", "members")


def pin_digest(pin: Mapping[str, Any]) -> str:
    """The hash of what a source build or archive is made from (sources, recipe, archive)."""
    made_of = {k: pin.get(k) for k in PIN_BUILD_KEYS}
    made_of.update({k: pin[k] for k in PIN_SELECT_KEYS if pin.get(k)})
    return sha256_bytes(canonical_json(made_of))


def read_stamp(spec: ToolSpec, root: Path) -> dict[str, Any]:
    """``.tools/<name>/build.json``; empty when absent or unreadable."""
    try:
        data = json.loads((root / spec.directory / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _env_root(spec: ToolSpec, executable: Path) -> Path:
    """The project root of an environment, from the path of its executable."""
    depth = len(Path(spec.directory).parts) + len(Path(spec.executable).parts)
    return executable.parents[depth - 1]


def _stamp_ok(spec: ToolSpec, path: Path, pin: Mapping[str, Any]) -> bool:
    """The executable is the one the build stamp records, built from this pin."""
    stamp = read_stamp(spec, _env_root(spec, path))
    files = stamp.get("files") or {}
    return (
        stamp.get("pin") == pin_digest(pin)
        and path.is_file()
        and files.get(spec.executable) == file_sha256(path)
    )


def program_path(spec: ToolSpec, location: Location, program: str) -> Path:
    """A multi-program toolset's program: beside the located executable."""
    return Path(location.path).parent / check_name(program)


def program_problem(spec: ToolSpec, location: Location, program: str) -> str | None:
    """Why a multi-program toolset cannot run ``program`` (None when it can)."""
    path = program_path(spec, location, program)
    if not os.access(path, os.X_OK):
        return f"{spec.label}: program {program!r} not found beside {location.path}"
    if location.origin == "project-env":
        stamp = read_stamp(spec, _env_root(spec, Path(location.path)))
        relative = str(Path(spec.executable).parent / program)
        if (stamp.get("files") or {}).get(relative) != file_sha256(path):
            return f"{spec.label}: {relative} does not match the build stamp"
    return None


def locate(spec: ToolSpec | str, project_root: Path | None = None) -> Location | None:
    """Where the tool is, in the documented order; None when it is missing or disabled."""
    spec = get(spec)
    explicit = os.environ.get(spec.env_var)
    if explicit is not None and explicit.strip().lower() in DISABLED:
        return None  # explicitly disabled (hermetic tests, air-gapped use)
    if explicit:
        return _usable(spec, explicit, "env", pin=None)
    origin = "project-venv" if spec.kind is EnvKind.UV_VENV else "project-env"
    for root in (project_root, Path.cwd(), PROJECT_ROOT):
        if root is None:
            continue
        pin = None if spec.kind is EnvKind.UV_VENV else read_pin(spec, root)
        found = _usable(spec, str(installed_path(spec, root)), origin, pin=pin)
        if found is not None:
            return found
    if spec.path_lookup and spec.kind not in (EnvKind.JAR, EnvKind.CONTAINER):
        on_path = shutil.which(Path(spec.executable).name)
        return Location(on_path, "path") if on_path else None
    return None


def launcher(spec: ToolSpec, location: Location, limits: LeaseLimits, cwd: Path) -> list[str]:
    """The argv prefix that starts the tool; the call's own arguments follow it."""
    if spec.kind is EnvKind.JAR:
        return [
            str(location.runtime),
            f"-Xmx{limits.memory_mb}m",
            "-XX:+UseSerialGC",
            "-XX:-UsePerfData",
            "-Djava.awt.headless=true",
            "-Dfile.encoding=UTF-8",
            "-cp",
            location.path,
        ]
    if spec.kind is EnvKind.CONTAINER:
        return [
            str(location.runtime),
            "run",
            "--rm",
            "-i",
            "--network=none",
            f"--memory={limits.memory_mb}m",
            "--cpus=1",
            "-v",
            f"{cwd}:/work",
            "-w",
            "/work",
            location.path,
        ]
    return [location.path]


def command(
    spec: ToolSpec, location: Location, limits: LeaseLimits, cwd: Path, args: Sequence[str]
) -> list[str]:
    """The full argv: the launcher and the arguments, or a toolset's program and the rest."""
    if spec.multi_program and args:
        return [str(program_path(spec, location, args[0])), *args[1:]]
    return [*launcher(spec, location, limits, cwd), *args]


# ------------------------------------------------------------- arguments
def check_args(spec: ToolSpec, args: Sequence[str]) -> str | None:
    """Why ``args`` are not allowed for ``spec`` (None when they are)."""
    rest = list(args)
    if spec.subcommands is not None:
        if not rest or rest[0] not in spec.subcommands:
            first = rest[0] if rest else ""
            return f"{spec.label} {first!r} is not an allowed subcommand"
        rest = rest[1:]
    for arg in rest:
        if arg.startswith("-"):
            if spec.flags is not None and not any(
                arg == flag or (flag.endswith((":", "=")) and arg.startswith(flag))
                for flag in spec.flags
            ):
                return f"{spec.label} option {arg!r} is not allowed"
        elif os.path.isabs(arg) or ".." in Path(arg).parts:
            return f"{spec.label} argument {arg!r} leaves the scratch directory"
    return None


def check_name(name: str) -> str:
    """A file name inside the scratch directory (no separators, no leading dash or dot)."""
    if not _SAFE_NAME.match(name):
        raise ValueError(f"unsafe tool file name {name!r}")
    return name


def template(
    args: Sequence[str], inputs: Iterable[str] = (), outputs: Iterable[str] = ()
) -> tuple[str, ...]:
    """The argv with placeholders: ``{tool}`` (the launcher), ``{input<i>}``, ``{output<i>}``."""
    names = {name: f"{{input{i}}}" for i, name in enumerate(inputs)}
    names.update({name: f"{{output{i}}}" for i, name in enumerate(outputs)})
    return ("{tool}", *(names.get(a, a) for a in args))


def run_key(argv: Sequence[str], input_hashes: Sequence[str], stdin_hash: str | None) -> str:
    return canonical_json([list(argv), list(input_hashes), stdin_hash]).decode("utf-8")


# ------------------------------------------------------------ execution
@dataclass(frozen=True)
class ToolCall:
    """One leased invocation, as the replay seam sees it."""

    tool: str
    argv: tuple[str, ...]  # concrete
    template: tuple[str, ...]  # with placeholders
    inputs: tuple[tuple[str, str], ...]  # (name, sha256) in order
    stdin: bytes | None
    cwd: Path
    limits: LeaseLimits
    env: Mapping[str, str]
    purpose: str = "run"  # run | identity
    outputs: tuple[str, ...] = ()  # files read back from cwd after the run

    def key(self) -> str:
        stdin = sha256_bytes(self.stdin) if self.stdin is not None else None
        return run_key(self.template, [h for _, h in self.inputs], stdin)


def execute(call: ToolCall) -> LeaseRecord:
    """Run one call in a lease. The ``replay`` test fixture replaces this function."""
    return run_lease(
        list(call.argv), limits=call.limits, env=dict(call.env), stdin=call.stdin, cwd=call.cwd
    )


@dataclass
class ToolRun:
    """The result of :func:`run`: the lease, the files read back, or why it did not run."""

    tool: str
    args: tuple[str, ...]
    location: Location | None
    lease: LeaseRecord | None
    files: dict[str, bytes] = field(default_factory=dict)
    reason: str | None = None

    @property
    def available(self) -> bool:
        return self.lease is not None

    @property
    def ran(self) -> bool:
        return self.lease is not None and self.lease.error is None and not self.lease.timed_out

    @property
    def exit_code(self) -> int | None:
        return self.lease.exit_code if self.lease is not None else None

    @property
    def outcome(self) -> Outcome:
        """``unavailable`` (no tool), ``failed`` (did not start or timed out), else ``ok``.

        Exit codes are the caller's to interpret: they are tool-specific.
        """
        if not self.available:
            return Outcome.UNAVAILABLE
        return Outcome.OK if self.ran else Outcome.FAILED

    @property
    def stdout(self) -> str:
        return self.lease.stdout.decode("utf-8", "replace") if self.lease else ""

    @property
    def stderr(self) -> str:
        return self.lease.stderr.decode("utf-8", "replace") if self.lease else ""

    def problem(self) -> str | None:
        if self.lease is None:
            return self.reason
        if self.lease.error:
            return self.lease.error
        if self.lease.timed_out:
            return f"{self.tool} timed out after {self.lease.limits.wall_seconds}s"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "args": list(self.args),
            "origin": self.location.origin if self.location else None,
            "lease": self.lease.to_dict() if self.lease else None,
            "reason": self.problem(),
        }


def run(
    spec: ToolSpec | str,
    args: Sequence[str],
    *,
    inputs: Mapping[str, bytes] | None = None,
    outputs: Sequence[str] = (),
    stdin: bytes | None = None,
    limits: LeaseLimits | None = None,
    env: Mapping[str, str] | None = None,
    location: Location | None = None,
    project_root: Path | None = None,
) -> ToolRun:
    """Run ``spec`` with ``args`` in a scratch directory holding ``inputs``.

    Raises ValueError only for a programming error (an argument outside the
    allowlist, an unsafe file name); a missing tool is an ``unavailable`` run.
    """
    spec = get(spec)
    argv = [str(a) for a in args]
    problem = check_args(spec, argv)
    if problem:
        raise ValueError(problem)
    files_in = {check_name(name): data for name, data in (inputs or {}).items()}
    for name in outputs:
        check_name(name)
    found = location or locate(spec, project_root)
    if found is None:
        return ToolRun(spec.name, tuple(argv), None, None, reason=spec.missing_reason())
    if spec.multi_program and (problem := program_problem(spec, found, argv[0])):
        return ToolRun(spec.name, tuple(argv), None, None, reason=problem)
    limits = limits or spec.profile.limits()
    with tempfile.TemporaryDirectory(prefix=f"gnn-connector-{spec.name}-") as tmp:
        work = Path(tmp)
        for name, data in files_in.items():
            (work / name).write_bytes(data)
        call = ToolCall(
            tool=spec.name,
            argv=tuple(command(spec, found, limits, work, argv)),
            template=template(argv, files_in, outputs),
            inputs=tuple((name, sha256_bytes(data)) for name, data in files_in.items()),
            stdin=stdin,
            cwd=work,
            limits=limits,
            env={**spec.lease_env, **(env or {})},
            outputs=tuple(outputs),
        )
        lease = execute(call)
        files = {name: (work / name).read_bytes() for name in outputs if (work / name).is_file()}
    return ToolRun(spec.name, tuple(argv), found, lease, files)


# -------------------------------------------------------------- identity
def identity_argv(spec: ToolSpec, location: Location, cwd: Path) -> list[str] | None:
    """The version probe's argv; None when it cannot be asked."""
    if spec.kind is EnvKind.UV_VENV and spec.distribution:
        # The interpreter beside the executable (bin/python of the same venv).
        python = Path(location.path).parent / (
            "python.exe" if sys.platform == "win32" else "python"
        )
        if not os.access(python, os.X_OK):
            return None
        return [str(python), "-I", "-c", DISTRIBUTION_PROBE, spec.distribution]
    return command(spec, location, _identity_limits(spec), cwd, spec.identity_args)


def _identity_limits(spec: ToolSpec) -> LeaseLimits:
    # A native tool may reserve more address space than the default (Lean's threads).
    memory = max(IDENTITY_LIMITS.memory_mb, spec.profile.memory_mb)
    return LeaseLimits(
        cpu_seconds=IDENTITY_LIMITS.cpu_seconds,
        memory_mb=memory if not spec.profile.jvm else 256,
        wall_seconds=IDENTITY_LIMITS.wall_seconds,
        rlimit_as=not spec.profile.jvm,
    )


def parse_identity(spec: ToolSpec, lease: LeaseRecord) -> dict[str, Any]:
    if lease.error or lease.timed_out:
        return {}
    if spec.kind is EnvKind.UV_VENV and spec.distribution:
        if not lease.ok:
            return {}
        try:
            data = json.loads(lease.stdout)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}
    text = (lease.stdout + b"\n" + lease.stderr).decode("utf-8", "replace")
    match = re.search(spec.version_pattern, text)
    return {k: v for k, v in match.groupdict().items() if v is not None} if match else {}


def probe_identity(spec: ToolSpec | str, location: Location) -> dict[str, Any]:
    """Run the version probe (uncached); empty when the tool cannot be asked."""
    spec = get(spec)
    with tempfile.TemporaryDirectory(prefix=f"gnn-connector-{spec.name}-id-") as tmp:
        argv = identity_argv(spec, location, Path(tmp))
        if argv is None:
            return {}
        call = ToolCall(
            tool=spec.name,
            argv=tuple(argv),
            template=("{identity}",),
            inputs=(),
            stdin=None,
            cwd=Path(tmp),
            limits=_identity_limits(spec),
            env={},
            purpose="identity",
        )
        lease = execute(call)
        found = parse_identity(spec, lease)
        if "sha256" in spec.pin_keys:
            if not lease.ok:
                return {}
            try:
                # Replacement binaries can have the same size and modification time.
                found["sha256"] = file_hash(Path(location.path)).removeprefix("sha256:")
            except OSError:
                return {}
        return found


@functools.cache
def _cached_identity(name: str, location: Location) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(probe_identity(name, location).items()))


def identity(spec: ToolSpec | str, location: Location) -> dict[str, Any]:
    """Probe hash-bound executables again in case the file at this location changed."""
    spec = get(spec)
    if "sha256" in spec.pin_keys:
        return probe_identity(spec, location)
    return dict(_cached_identity(spec.name, location))


def clear_caches() -> None:
    _cached_identity.cache_clear()
    _file_sha256.cache_clear()


def _same(found: Any, pinned: Any) -> bool:
    if found in (None, "") or pinned in (None, ""):
        return False
    a, b = str(found), str(pinned)
    if a == b:
        return True
    return bool(_HEX.match(a) and _HEX.match(b)) and (a.startswith(b) or b.startswith(a))


def matches_pin(spec: ToolSpec | str, found: Mapping[str, Any], root: Path = PROJECT_ROOT) -> bool:
    spec = get(spec)
    pin = read_pin(spec, root)
    if "sha256" in spec.pin_keys:
        # Short commit prefixes are accepted by _same. File digests must be complete.
        digest = pin.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            return False
        if found.get("sha256") != digest:
            return False
    return bool(pin) and all(_same(found.get(key), pin.get(key)) for key in spec.pin_keys)


def tool_record(spec: ToolSpec | str, location: Location) -> dict[str, Any]:
    """Attested tool identity: name, probed fields, whether it is the pinned one, origin."""
    spec = get(spec)
    found = identity(spec, location)
    extra = {k: v for k, v in sorted(found.items()) if v is not None and k != "version"}
    return {
        "name": spec.label,
        "version": found.get("version"),
        **extra,
        "matches_pin": matches_pin(spec, found),
        "origin": location.origin,
    }


def status(spec: ToolSpec | str, project_root: Path | None = None) -> dict[str, Any]:
    """Presence only (no probe): what ``describe`` and ``missing_tools`` report."""
    spec = get(spec)
    found = locate(spec, project_root)
    out: dict[str, Any] = {
        "name": spec.label,
        "found": found is not None,
        "path": found.path if found else None,
        "origin": found.origin if found else None,
    }
    if found is None:
        out["hint"] = spec.missing_reason()
    return out


def describe(spec: ToolSpec | str) -> dict[str, Any]:
    """Registry entry, pin and presence, with the probed identity when present."""
    spec = get(spec)
    found = locate(spec)
    out = {
        "name": spec.name,
        "kind": spec.kind.value,
        "pin_file": spec.pin_file,
        "env_var": spec.env_var,
        "environment": spec.directory,
        "lease": spec.profile.to_dict(),
        "subcommands": sorted(spec.subcommands) if spec.subcommands is not None else None,
        "status": status(spec),
    }
    if found is not None:
        out["identity"] = tool_record(spec, found)
    return out


# ------------------------------------------------------- captured runs
@dataclass(frozen=True)
class CapturedRun:
    argv: tuple[str, ...]  # template
    inputs: tuple[tuple[str, str], ...]  # (name, sha256)
    stdin: str | None  # sha256 of stdin
    exit_code: int | None
    stdout: str
    stderr: str
    files: Mapping[str, str] = field(default_factory=dict)
    # Output files that are not UTF-8 (mCRL2's .lps, .pbes), base64-encoded.
    binary_files: Mapping[str, str] = field(default_factory=dict)

    def key(self) -> str:
        return run_key(self.argv, [h for _, h in self.inputs], self.stdin)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "argv": list(self.argv),
            "inputs": [{"name": n, "sha256": h} for n, h in self.inputs],
            "stdin": self.stdin,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "files": dict(sorted(self.files.items())),
        }
        if self.binary_files:
            out["binary_files"] = dict(sorted(self.binary_files.items()))
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapturedRun:
        return cls(
            argv=tuple(data["argv"]),
            inputs=tuple((i["name"], i["sha256"]) for i in data.get("inputs") or []),
            stdin=data.get("stdin"),
            exit_code=data.get("exit_code"),
            stdout=data.get("stdout", ""),
            stderr=data.get("stderr", ""),
            files=dict(data.get("files") or {}),
            binary_files=dict(data.get("binary_files") or {}),
        )

    @classmethod
    def capture(cls, call: ToolCall, lease: LeaseRecord, files: Mapping[str, bytes]) -> CapturedRun:
        stdin = sha256_bytes(call.stdin) if call.stdin is not None else None
        text: dict[str, str] = {}
        binary: dict[str, str] = {}
        for name, data in sorted(files.items()):
            try:
                text[name] = data.decode("utf-8")
            except UnicodeDecodeError:
                binary[name] = base64.b64encode(data).decode("ascii")
        return cls(
            argv=call.template,
            inputs=call.inputs,
            stdin=stdin,
            exit_code=lease.exit_code,
            stdout=lease.stdout.decode("utf-8"),
            stderr=lease.stderr.decode("utf-8"),
            files=text,
            binary_files=binary,
        )

    def lease(self, call: ToolCall) -> LeaseRecord:
        """The recorded run as a lease record for ``call`` (files written into its cwd)."""
        for name, text in self.files.items():
            (call.cwd / check_name(name)).write_text(text, encoding="utf-8")
        for name, encoded in self.binary_files.items():
            (call.cwd / check_name(name)).write_bytes(base64.b64decode(encoded))
        return LeaseRecord(
            list(call.argv),
            call.argv[0],
            self.exit_code,
            1,
            0.0,
            0,
            False,
            stdout=self.stdout.encode("utf-8"),
            stderr=self.stderr.encode("utf-8"),
            limits=call.limits,
        )


@dataclass
class RunStore:
    """``tests/fixtures/<tool>/runs.json``: the identity probe and captured runs of one tool."""

    tool: str
    runs: list[CapturedRun] = field(default_factory=list)
    identity: dict[str, Any] | None = None  # {exit_code, stdout, stderr} of the probe
    extra: dict[str, Any] = field(default_factory=dict)  # tool-specific notes, kept as is

    @classmethod
    def load(cls, path: Path, tool: str) -> RunStore:
        if not path.is_file():
            return cls(tool)
        data = json.loads(path.read_text("utf-8"))
        if data.get("schema") != RUNS_SCHEMA or data.get("tool") != tool:
            raise ValueError(f"{path}: not a {RUNS_SCHEMA} store for {tool!r}")
        known = {"schema", "tool", "identity", "runs"}
        return cls(
            tool,
            [CapturedRun.from_dict(r) for r in data.get("runs") or []],
            data.get("identity"),
            {k: v for k, v in data.items() if k not in known},
        )

    def find(self, call: ToolCall) -> CapturedRun | None:
        key = call.key()
        return next((r for r in self.runs if r.key() == key), None)

    def add(self, run: CapturedRun) -> None:
        self.runs = [r for r in self.runs if r.key() != run.key()] + [run]

    def serve(self, call: ToolCall) -> LeaseRecord | None:
        """The recorded lease for ``call``; None when it was never recorded."""
        if call.purpose == "identity":
            if self.identity is None:
                return None
            return CapturedRun(
                ("{identity}",),
                (),
                None,
                self.identity.get("exit_code"),
                self.identity.get("stdout", ""),
                self.identity.get("stderr", ""),
            ).lease(call)
        found = self.find(call)
        return found.lease(call) if found is not None else None

    def to_dict(self) -> dict[str, Any]:
        runs = sorted(self.runs, key=lambda r: r.key())
        return {
            **self.extra,
            "schema": RUNS_SCHEMA,
            "tool": self.tool,
            "identity": self.identity,
            "runs": [r.to_dict() for r in runs],
        }

    def dump(self) -> str:
        return json.dumps(self.to_dict(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.dump(), encoding="utf-8")


# --------------------------------------------------------------- builders
class BuildError(RuntimeError):
    """The environment could not be built as pinned."""


def _log(message: str) -> None:
    print(f"tool-env: {message}", file=sys.stderr)


BUILD_TIMEOUT_ENV = "GNN_CONNECTOR_BUILD_TIMEOUT"
DEFAULT_BUILD_TIMEOUT = 600.0
MAX_BUILD_DIAGNOSTIC = 400


def resolve_build_timeout(timeout: float | None = None) -> float:
    """Resolve an explicit, pin-step, or environment-configured build timeout."""
    if timeout is None:
        raw = os.environ.get(BUILD_TIMEOUT_ENV)
        if raw is None or not raw.strip():
            return DEFAULT_BUILD_TIMEOUT
        try:
            timeout = float(raw)
        except ValueError as exc:
            raise BuildError(f"{BUILD_TIMEOUT_ENV} must be a positive number") from exc
    try:
        value = float(timeout)
    except (TypeError, ValueError) as exc:
        raise BuildError("build step timeout must be a positive number") from exc
    if value <= 0:
        raise BuildError("build step timeout must be a positive number")
    return value


def _terminate(process: subprocess.Popen[bytes]) -> None:
    """Terminate a subprocess and its process group, then reap it."""
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except (ProcessLookupError, OSError):
        pass
    try:
        process.wait(timeout=2)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, OSError):
        pass
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=2)


def _bounded_diagnostic(file: BinaryIO, limit: int = MAX_BUILD_DIAGNOSTIC) -> str:
    file.seek(0)
    data: bytes = file.read(limit)
    return data.decode("utf-8", errors="replace").strip()


def _run(
    argv: Sequence[str],
    cwd: Path,
    log: Path | None = None,
    timeout: float | None = None,
    capture: bool = False,
) -> bytes:
    duration = resolve_build_timeout(timeout)
    with tempfile.TemporaryFile() as error_file:
        output_target: Any
        out_handle: Any = None
        try:
            if log is not None:
                log.parent.mkdir(parents=True, exist_ok=True)
                out_handle = log.open("ab")
                output_target = out_handle
            else:
                output_target = subprocess.PIPE if capture else subprocess.DEVNULL
            try:
                process = subprocess.Popen(
                    list(argv),
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=output_target,
                    stderr=out_handle if out_handle is not None else error_file,
                    start_new_session=os.name == "posix",
                )
            except FileNotFoundError:
                raise BuildError(f"{argv[0]} is not on PATH") from None
            except OSError as exc:
                raise BuildError(f"{argv[0]} could not start: {exc}") from exc
            try:
                stdout, _ = process.communicate(timeout=duration)
            except subprocess.TimeoutExpired as exc:
                _terminate(process)
                with contextlib.suppress(subprocess.TimeoutExpired, ValueError, OSError):
                    process.communicate(timeout=2)
                diagnostic = "" if log is not None else _bounded_diagnostic(error_file)
                where = f"; see {log}" if log is not None and log.exists() else ""
                label = " ".join(str(a) for a in argv[:3])
                message = f"{label} timed out after {duration:g}s (timeout){where}"
                if diagnostic:
                    message = f"{message}: {diagnostic}"
                raise BuildError(message) from exc
            diagnostic = "" if log is not None else _bounded_diagnostic(error_file)
            if process.returncode:
                where = f"; see {log}" if log is not None else ""
                label = " ".join(str(a) for a in argv[:3])
                message = f"{label} failed (exit {process.returncode}){where}"
                if diagnostic:
                    message = f"{message}: {diagnostic}"
                raise BuildError(message)
            return stdout or b""
        finally:
            if out_handle is not None:
                out_handle.close()


def _uv(args: Sequence[str], root: Path, timeout: float | None = None) -> None:
    try:
        _run(["uv", *args], root, timeout=timeout)
    except BuildError as exc:
        message = str(exc)
        if message.endswith("is not on PATH") and "uv" in message.split():
            raise BuildError("uv is not on PATH") from None
        if message.startswith("uv "):
            prefix = f"uv {' '.join(str(a) for a in args[:2])}"
            if not message.startswith(prefix):
                message = f"{prefix} {message}"
            raise BuildError(message) from exc
        raise BuildError(f"uv {' '.join(str(a) for a in args[:2])}: {message}") from exc


def requirements(pin: Mapping[str, Any]) -> str:
    """A hash-pinned requirements file from a uv-venv pin's ``packages``."""
    lines = []
    for package in pin.get("packages") or []:
        hashes = " ".join(f"--hash=sha256:{h}" for h in package.get("sha256") or [])
        if not hashes:
            raise BuildError(f"package {package.get('name')!r} has no sha256 hashes in the pin")
        lines.append(f"{package['name']}=={package['version']} {hashes}")
    if not lines:
        raise BuildError("the pin lists no packages")
    return "\n".join(lines) + "\n"


def download(url: str, target: Path, sha256: str) -> None:
    """Fetch ``url`` (https or file) to ``target`` only if its sha256 matches."""
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ("https", "file"):
        raise BuildError(f"refusing to download from a {scheme or 'relative'} URL: {url}")
    partial = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as out:  # noqa: S310
            for chunk in iter(lambda: response.read(1 << 16), b""):
                digest.update(chunk)
                out.write(chunk)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise BuildError(f"download failed: {url}: {exc}") from exc
    if digest.hexdigest() != sha256:
        partial.unlink(missing_ok=True)
        raise BuildError(f"sha256 mismatch for {url}: got {digest.hexdigest()}, pinned {sha256}")
    partial.replace(target)


def fetch_member(archive: Mapping[str, Any], target: Path, sha256: str) -> None:
    """Extract one pinned file from a pinned tar archive (``archive``: url, sha256, member).

    The archive must match its sha256 and the extracted member the pin's own
    ``sha256``; only that member's bytes are written, to ``target``.
    """
    url, digest, member = archive.get("url"), archive.get("sha256"), archive.get("member")
    if not (url and digest and member):
        raise BuildError("an archive pin needs url, sha256 and member")
    with tempfile.TemporaryDirectory(prefix="gnn-connector-archive-") as tmp:
        bundle = Path(tmp) / "archive"
        download(str(url), bundle, str(digest))
        try:
            with tarfile.open(bundle, "r:*") as tar:
                info = tar.getmember(str(member))
                handle = tar.extractfile(info) if info.isfile() else None
                if handle is None:
                    raise BuildError(f"{member} is not a regular file in {url}")
                data = handle.read()
        except (tarfile.TarError, KeyError) as exc:
            raise BuildError(f"cannot read {member} from {url}: {exc}") from exc
    if hashlib.sha256(data).hexdigest() != sha256:
        raise BuildError(f"sha256 mismatch for {member} in {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)
    partial.replace(target)


def build(spec: ToolSpec | str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Create or reuse ``.tools/<name>/`` exactly as pinned; returns a summary."""
    spec = get(spec)
    if spec.builder:
        raise BuildError(f"{spec.name} is built by {spec.builder} ({spec.build_hint})")
    pin = read_pin(spec, root)
    if not pin:
        raise BuildError(f"cannot read {spec.pin_file}")
    if pin.get("kind") != spec.kind.value:
        raise BuildError(f"{spec.pin_file} declares kind {pin.get('kind')!r}, not {spec.kind}")
    target = installed_path(spec, root)
    downloads = spec.kind in (EnvKind.NATIVE, EnvKind.JAR, EnvKind.ARCHIVE)
    if downloads and not pin.get("url") and not isinstance(pin.get("archive"), Mapping):
        hint = str(pin.get("obtain") or f"put {spec.executable} on PATH or set {spec.env_var}")
        raise BuildError(f"{spec.pin_file} pins no download for {spec.name}: {hint}")
    declared_prereqs = [str(p) for p in pin.get("prereqs") or []]
    missing_prereqs = [p for p in declared_prereqs if shutil.which(p) is None]
    if missing_prereqs:
        raise BuildError(
            f"{spec.name} requires host prerequisites not on PATH: {', '.join(missing_prereqs)}"
        )
    if spec.kind is EnvKind.UV_VENV:
        _build_venv(spec, pin, root, target)
    elif spec.kind is EnvKind.CONTAINER:
        _build_container(spec, pin, target)
    elif spec.kind in BUILT:
        if _stamp_ok(spec, target, pin):
            _log(f"reusing {spec.directory}: the build stamp matches the pin")
        elif spec.kind is EnvKind.SOURCE:
            _build_source(spec, pin, root, target)
        else:
            _build_archive(spec, pin, root, target)
    else:
        if not _hash_ok(target, pin):
            archive = pin.get("archive")
            if isinstance(archive, Mapping):
                _log(f"downloading {archive.get('url')} for {archive.get('member')}")
                fetch_member(archive, target, str(pin.get("sha256")))
            else:
                _log(f"downloading {pin.get('url')}")
                download(str(pin.get("url")), target, str(pin.get("sha256")))
        else:
            _log(f"reusing {target.relative_to(root)}: sha256 matches the pin")
        if spec.kind is EnvKind.NATIVE:
            target.chmod(0o755)
        elif locate_java() is None:
            raise BuildError(f"{target.name} is in place but no java runtime is on PATH")
    origin = "project-venv" if spec.kind is EnvKind.UV_VENV else "project-env"
    location = _usable(spec, str(target), origin, pin=None if spec.kind is EnvKind.UV_VENV else pin)
    if location is None:
        raise BuildError(f"{target} is not usable after the build")
    found = probe_identity(spec, location)
    if not matches_pin(spec, found, root):
        raise BuildError(f"{spec.name} does not match its pin: {found!r}")
    return {"tool": spec.name, "kind": spec.kind.value, "path": location.path, **found}


def _shebang_ok(script: Path) -> bool:
    """A console script whose ``#!`` interpreter no longer exists cannot start (the
    identity of a uv venv comes from package metadata, so the probe would not see it)."""
    try:
        with script.open("rb") as handle:
            first = handle.readline(4096)
    except OSError:
        return False
    if not first.startswith(b"#!"):
        return True
    interpreter = first[2:].strip().split(b" ", 1)[0].decode("utf-8", "replace")
    return Path(interpreter).exists()


def _build_venv(spec: ToolSpec, pin: Mapping[str, Any], root: Path, target: Path) -> None:
    # Resolve symlinks first: console scripts record the interpreter's absolute path
    # in their shebang, and a worktree's `.tools` is often a symlink to a shared
    # directory that outlives the worktree.
    directory = (root / spec.directory).resolve()
    python = _bin(directory, "python")
    if not python.exists():
        _log(f"creating {spec.directory} (python {pin.get('python')})")
        _uv(["venv", "--python", str(pin.get("python")), str(directory)], root)
    stale = False
    if target.exists():
        if _shebang_ok(target) and matches_pin(
            spec, probe_identity(spec, Location(str(target), "")), root
        ):
            _log(f"reusing {spec.directory}: {spec.name} matches the pin")
            return
        stale = True  # installed but unusable (for example a broken script shebang)
    req = directory / "requirements.txt"
    req.write_text(requirements(pin), encoding="utf-8")
    _log(f"installing {', '.join(p['name'] for p in pin.get('packages') or [])}")
    # ``no_deps``: install exactly the pinned packages, not their declared dependencies
    # (pyRDDLGym declares gymnasium, matplotlib and pygame for its environments and
    # renderers; the parser, grounder and simulator need only ply and numpy).
    no_deps = ["--no-deps"] if pin.get("no_deps") is True else []
    _uv(
        [
            "pip",
            "install",
            "--python",
            str(python),
            "--require-hashes",
            "--only-binary",
            ":all:",
            *(["--reinstall"] if stale else []),
            *no_deps,
            "-r",
            str(req),
        ],
        root,
    )


def _inside(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise BuildError(f"{relative!r} leaves the build directory")
    return path


def git_checkout(url: str, commit: str, dest: Path, timeout: float | None = None) -> None:
    """Fetch exactly ``commit`` of ``url`` (https or file) into ``dest`` and verify it."""
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ("https", "file"):
        raise BuildError(f"refusing to fetch from a {scheme or 'relative'} URL: {url}")
    if not _HEX.match(commit) or len(commit) != 40:
        raise BuildError(f"pin a full 40-hex commit, not {commit!r}")
    dest.mkdir(parents=True, exist_ok=True)
    for args in (
        ["init", "-q"],
        ["fetch", "-q", "--depth", "1", url, commit],
        ["checkout", "-q", "FETCH_HEAD"],
    ):
        _run(["git", *args], dest, timeout=timeout)
    head = _run(["git", "rev-parse", "HEAD"], dest, timeout=timeout, capture=True).decode().strip()
    if head != commit:
        raise BuildError(f"{url}: checked out {head or 'nothing'}, pinned {commit}")


def _selected(name: str, strip: str, members: Sequence[str]) -> str | None:
    """A member's path below ``strip`` if it matches ``members`` (fnmatch); None to skip it."""
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    if strip:
        if not parts or parts[0] != strip:
            return None
        parts = parts[1:]
    rel = "/".join(parts)
    if not rel or (members and not any(fnmatch.fnmatchcase(rel, m) for m in members)):
        return None
    return rel


def unpack(
    archive: Path, dest: Path, fmt: str, *, strip: str = "", members: Sequence[str] = ()
) -> None:
    """Unpack a tar (gz, xz, bz2), zip or Debian package into ``dest`` (members stay inside).

    ``strip`` drops a top directory (members outside it are skipped) and
    ``members`` keeps only paths matching one of its fnmatch patterns.
    """
    dest.mkdir(parents=True, exist_ok=True)
    selecting = bool(strip or members)
    if fmt == "zip":
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                name = member.filename
                if selecting:
                    if member.is_dir():
                        continue
                    chosen = _selected(name, strip, members)
                    if chosen is None:
                        continue
                    name = chosen
                path = _inside(dest, name)
                if member.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bundle.read(member))
                if (member.external_attr >> 16) & 0o111:
                    path.chmod(0o755)
        return
    if fmt == "deb":
        data = _deb_data(archive.read_bytes())
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as bundle:
            bundle.extractall(dest, filter="data")
        return
    if fmt not in ("tar", "tar.gz", "tgz", "tar.xz", "tar.bz2"):
        raise BuildError(f"unknown archive format {fmt!r}")
    with tarfile.open(archive, mode="r:*") as bundle:
        if not selecting:
            bundle.extractall(dest, filter="data")
            return
        picked: list[tarfile.TarInfo] = []
        for info in bundle.getmembers():
            if info.isdir():
                continue
            rel = _selected(info.name, strip, members)
            if rel is not None:
                picked.append(info.replace(name=rel, deep=False))
        bundle.extractall(dest, members=picked, filter="data")


def _deb_data(raw: bytes) -> bytes:
    """The ``data.tar.*`` member of a Debian package (an ``ar`` archive)."""
    if not raw.startswith(b"!<arch>\n"):
        raise BuildError("not a Debian package (no ar header)")
    offset = 8
    while offset + 60 <= len(raw):
        header = raw[offset : offset + 60]
        name = header[:16].decode("ascii", "replace").strip().rstrip("/")
        try:
            size = int(header[48:58].decode("ascii").strip())
        except ValueError:
            raise BuildError("malformed ar member header") from None
        start = offset + 60
        if name.startswith("data.tar"):
            return raw[start : start + size]
        offset = start + size + (size % 2)
    raise BuildError("the Debian package has no data.tar member")


def _stamp(spec: ToolSpec, root: Path, pin: Mapping[str, Any], target: Path) -> None:
    files = {spec.executable: file_sha256(target)}
    if spec.multi_program and spec.subcommands:
        bindir = Path(spec.executable).parent
        for program in sorted(spec.subcommands):
            path = target.parent / program
            if path.is_file():
                files[str(bindir / program)] = file_sha256(path)
    stamp = {"schema": STAMP_SCHEMA, "tool": spec.name, "pin": pin_digest(pin), "files": files}
    (root / spec.directory / STAMP).write_text(json.dumps(stamp, indent=1, sort_keys=True) + "\n")


def _build_source(spec: ToolSpec, pin: Mapping[str, Any], root: Path, target: Path) -> None:
    """Fetch the pinned sources, run the pin's recipe, keep the artifact, stamp it."""
    directory = root / spec.directory
    work = directory / "build"
    log = directory / "build.log"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    log.write_bytes(b"")
    for source in pin.get("sources") or []:
        dest = _inside(work, check_name(str(source.get("name"))))
        if source.get("git"):
            _log(f"fetching {source['git']} at {source.get('commit')}")
            git_checkout(str(source["git"]), str(source.get("commit")), dest)
        else:
            _log(f"downloading {source.get('url')}")
            archive = work / f"{dest.name}.archive"
            download(str(source.get("url")), archive, str(source.get("sha256")))
            unpack(archive, dest, str(source.get("format") or "tar.gz"))
            archive.unlink()
    if not pin.get("sources") or not pin.get("build") or not pin.get("artifact"):
        raise BuildError(f"{spec.pin_file} needs sources, build steps and an artifact")
    for step in pin["build"]:
        argv = [str(a) for a in step["run"]]
        _log(f"running {' '.join(argv)} in {step.get('cwd', '.')}")
        _run(
            argv,
            _inside(work, str(step.get("cwd", "."))),
            log,
            timeout=step.get("timeout"),
        )
    built = _inside(work, str(pin["artifact"]))
    if not built.is_file():
        raise BuildError(f"the recipe did not produce {pin['artifact']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, target)
    target.chmod(0o755)
    shutil.rmtree(work)
    _stamp(spec, root, pin, target)


def _build_archive(spec: ToolSpec, pin: Mapping[str, Any], root: Path, target: Path) -> None:
    directory = root / spec.directory
    archive = directory / f"{spec.name}.archive"
    _log(f"downloading {pin.get('url')}")
    download(str(pin.get("url")), archive, str(pin.get("sha256")))
    unpack(
        archive,
        directory,
        str(pin.get("format") or "tar.gz"),
        strip=str(pin.get("strip") or ""),
        members=[str(m) for m in pin.get("members") or []],
    )
    archive.unlink()
    if not target.is_file():
        raise BuildError(f"the archive has no {spec.executable}")
    if spec.post_install is not None:
        spec.post_install(directory)
    _stamp(spec, root, pin, target)


def _build_container(spec: ToolSpec, pin: Mapping[str, Any], target: Path) -> None:
    runtime = locate_container_runtime()
    if runtime is None:
        raise BuildError(
            f"{spec.name} runs in a container image, but neither docker nor podman is on PATH"
        )
    image = f"{pin.get('image')}@{pin.get('digest')}"  # pragma: no cover - no container runtime
    _run([runtime, "pull", image], target.parent, timeout=pin.get("timeout"))  # pragma: no cover
    target.parent.mkdir(parents=True, exist_ok=True)  # pragma: no cover
    target.write_text(json.dumps({"image": image}) + "\n")  # pragma: no cover


# --------------------------------------------------------------- built-ins
BPL = register(
    ToolSpec(
        name="bpl",
        display="bplc",
        kind=EnvKind.UV_VENV,
        executable="bplc",
        env_var="GNN_CONNECTOR_BPL",
        env_dir=".bpl-venv",
        distribution="bpl",
        pin_keys=("commit",),
        # sop-generate (BPL's LLM workflow) never runs.
        subcommands=frozenset({"check", "parse", "lower", "validate", "simulate", "capabilities"}),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=300),
        # bplc simulate stamps traces with naive local time: pin the zone.
        lease_env={"TZ": "UTC"},
        builder="scripts/bpl_env.py",
        license="MIT",
    )
)

TLA = register(
    ToolSpec(
        name="tla",
        display="tla2tools",
        kind=EnvKind.JAR,
        executable="tla2tools.jar",
        env_var="GNN_CONNECTOR_TLA",
        # TLC prints its version and git revision first, even when asked for nothing.
        identity_args=("tlc2.TLC",),
        version_pattern=r"TLC2 Version (?P<version>[0-9.]+) .*\(rev: (?P<revision>[0-9a-f]+)\)",
        pin_keys=("revision",),
        subcommands=frozenset({"tlc2.TLC", "tla2sany.SANY", "pcal.trans"}),
        flags=(
            "-workers",
            "-config",
            "-deadlock",
            "-metadir",
            "-cleanup",
            "-fp",
            "-seed",
            "-depth",
            "-nowarning",
            "-tool",
            "-terse",
            "-continue",
            "-maxSetSize",
        ),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=1024, wall_seconds=300, jvm=True),
        license="MIT",
    )
)

Z3 = register(
    ToolSpec(
        name="z3",
        kind=EnvKind.UV_VENV,
        executable="z3",
        env_var="GNN_CONNECTOR_Z3",
        distribution="z3-solver",
        pin_keys=("version",),
        flags=("-smt2", "-in", "-model", "-st", "-T:", "-t:", "-memory:"),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=2048, wall_seconds=120),
        license="MIT",
    )
)

SARSOP = register(
    ToolSpec(
        name="sarsop",
        display="pomdpsol",
        kind=EnvKind.NATIVE,
        executable="pomdpsol",
        env_var="GNN_CONNECTOR_SARSOP",
        identity_args=("--version",),
        # "Approximate POMDP Planning (APPL) Toolkit Version 0.9" (SARSOP 0.96.1 sources).
        version_pattern=r"APPL\) Toolkit Version (?P<version>[0-9.]+)",
        pin_keys=("version",),
        # The solver only: pomdpsim, pomdpeval and polgraph are not exposed.
        flags=("--precision", "--timeout", "--memory", "--output", "--fast", "--randomization"),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        license="GPL-2.0 (APPL; parts Apache-2.0 and zlib)",
    )
)

PDDL = register(
    ToolSpec(
        name="pddl",
        display="unified-planning",
        kind=EnvKind.UV_VENV,
        # The environment's interpreter runs the connector's own driver script
        # (an input file); unified-planning reads PDDL and HDDL, validates plans
        # and runs the pyperplan engine.
        executable="python",
        env_var="GNN_CONNECTOR_PDDL",
        distribution="unified-planning",
        pin_keys=("version",),
        flags=("-I",),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        path_lookup=False,  # never a system python
        license="Apache-2.0 (unified-planning, up-pyperplan); GPL-3.0-or-later (pyperplan)",
    )
)

ALLOY = register(
    ToolSpec(
        name="alloy",
        display="alloy",
        kind=EnvKind.JAR,
        executable="org.alloytools.alloy.dist.jar",
        env_var="GNN_CONNECTOR_ALLOY",
        identity_args=("org.alloytools.alloy.core.infra.Alloy", "version"),
        version_pattern=r"(?m)^(?P<version>\d+\.\d+\.\d+)\s*$",
        pin_keys=("version",),
        # The dispatcher's headless `exec`; never `gui`, `ls`/`lsp` or `prefs`.
        subcommands=frozenset({"org.alloytools.alloy.core.infra.Alloy"}),
        flags=("-q", "-t", "-o", "-c", "-f", "-r", "-s", "-y", "-"),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=1024, wall_seconds=300, jvm=True),
        license="MIT",
    )
)

# Python libraries without a command line run as `python -I <script> <request>` inside
# their pinned venv: the script is an input file written into the scratch directory,
# so it is part of every captured run's key. No PATH fallback: any python would do.
SBML = register(
    ToolSpec(
        name="sbml",
        display="libSBML + libRoadRunner",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_SBML",
        distribution="python-libsbml",
        pin_keys=("version",),
        flags=("-I",),
        path_lookup=False,
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=300),
        license="LGPL-2.1-or-later (libSBML); Apache-2.0 (libRoadRunner)",
    )
)

SBOL = register(
    ToolSpec(
        name="sbol",
        display="pySBOL3",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_SBOL",
        distribution="sbol3",
        pin_keys=("version",),
        flags=("-I",),
        path_lookup=False,
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=300),
        license="MIT",
    )
)

NUSMV = register(
    ToolSpec(
        name="nusmv",
        display="NuSMV",
        kind=EnvKind.SOURCE,
        executable="NuSMV",
        env_var="GNN_CONNECTOR_NUSMV",
        marker="smv",
        identity_args=("-h",),
        version_pattern=r"This is NuSMV (?P<version>[0-9.]+)",
        pin_keys=("version",),
        # Batch mode only: no -int, no -source (a command file), no -o (writes files).
        flags=("-dcx", "-df", "-dynamic", "-coi", "-n", "-is", "-ic", "-ils", "-ii", "-ctt", "-v"),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=1024, wall_seconds=180),
        license="LGPL-2.1",
    )
)

SPIN = register(
    ToolSpec(
        name="spin",
        display="spin",
        kind=EnvKind.SOURCE,
        executable="spin",
        env_var="GNN_CONNECTOR_SPIN",
        marker="promela",
        identity_args=("-V",),
        version_pattern=r"Spin Version (?P<version>[0-9.]+)",
        pin_keys=("version",),
        # -run compiles the generated verifier with the host C compiler inside the lease.
        flags=(
            "-a",
            "-run",
            "-search",
            "-safety",
            "-noclaim",
            "-ltl",
            "-t",
            "-p",
            "-g",
            "-l",
            "-k",
            "-B",
            "-n",
            "-m",
            "-E",
            "-bfs",
        ),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        license="BSD-3-Clause",
    )
)

# Python tool environments that run a connector's reader script (an input file
# in the scratch directory) with the venv's own interpreter in isolated mode:
# the first argument must be ``-I`` and no other option is allowed. They are
# never looked up on PATH (that would find an unpinned interpreter).
_PY_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"}

SPM = register(
    ToolSpec(
        name="spm",
        display="scipy.io/h5py (MAT files)",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_SPM",
        distribution="scipy",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=2048, wall_seconds=120),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="BSD-3-Clause",
    )
)

MCRL2 = register(
    ToolSpec(
        name="mcrl2",
        display="mCRL2",
        kind=EnvKind.ARCHIVE,
        executable="usr/bin/mcrl22lps",
        env_var="GNN_CONNECTOR_MCRL2",
        identity_args=("mcrl22lps", "--version"),
        version_pattern=r"mCRL2 toolset (?P<version>[0-9.]+)",
        pin_keys=("version",),
        multi_program=True,
        subcommands=frozenset(
            {
                "mcrl22lps",
                "lps2lts",
                "lps2pbes",
                "pbes2bool",
                "pbessolve",
                "ltscompare",
                "ltsconvert",
                "ltsinfo",
                "lpsinfo",
                "tracepp",
            }
        ),
        flags=(
            "-q",
            "-v",
            "-D",
            "-t",
            "-e",
            "-f",
            "-i",
            "-o",
            "-l",
            "-n",
            "--deadlock",
            "--trace=",
            "--equivalence=",
            "--formula=",
            "--in=",
            "--out=",
            "--counter-example",
            "--timings",
        ),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        license="BSL-1.0",
    )
)

MAUDE = register(
    ToolSpec(
        name="maude",
        display="maude",
        kind=EnvKind.ARCHIVE,
        executable="maude",
        env_var="GNN_CONNECTOR_MAUDE",
        identity_args=("--version",),
        pin_keys=("version",),
        # Never -allow-processes, -allow-files, -allow-dir or -trust: no external objects.
        flags=("-no-banner", "-no-advise", "-batch", "-no-ansi-color", "-no-wrap", "-no-tecla"),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        license="GPL-2.0-or-later",
    )
)

CELLML = register(
    ToolSpec(
        name="cellml",
        display="libCellML",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_CELLML",
        distribution="libcellml",
        pin_keys=("version",),
        flags=("-I",),
        path_lookup=False,
        profile=LeaseProfile(cpu_seconds=120, memory_mb=1024, wall_seconds=300),
        license="Apache-2.0",
    )
)

SEDML = register(
    ToolSpec(
        name="sedml",
        display="libSEDML",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_SEDML",
        distribution="python-libsedml",
        pin_keys=("version",),
        flags=("-I",),
        path_lookup=False,
        profile=LeaseProfile(cpu_seconds=60, memory_mb=1024, wall_seconds=120),
        license="BSD-2-Clause",
    )
)

PGMPY = register(
    ToolSpec(
        name="pgmpy",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_PGMPY",
        distribution="pgmpy",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=4096, wall_seconds=180),
        lease_env={**_PY_ENV, "HF_HUB_OFFLINE": "1"},
        path_lookup=False,
        license="MIT",
    )
)

ARVIZ = register(
    ToolSpec(
        name="arviz",
        display="netCDF4 (InferenceData)",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_ARVIZ",
        distribution="netCDF4",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=2048, wall_seconds=120),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="MIT",
    )
)

# pyRDDLGym is installed with ``no_deps``: its parser, grounder and simulator need ply
# and numpy only (gymnasium, matplotlib and pygame serve its environments and
# renderers). The connector's script imports those modules without running the
# package's ``__init__`` (which imports the gymnasium environment).
RDDL = register(
    ToolSpec(
        name="rddl",
        display="pyRDDLGym",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_RDDL",
        distribution="pyrddlgym",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="MIT",
    )
)


def _install_prism(directory: Path) -> None:
    """PRISM's own install step (``install.sh``): point ``bin/prism`` at its directory."""
    script = directory / "bin" / "prism"
    text = script.read_text(encoding="utf-8")
    fixed = re.sub(r"(?m)^PRISM_DIR=.*$", lambda _: f'PRISM_DIR="{directory.resolve()}"', text)
    script.write_text(fixed, encoding="utf-8")
    script.chmod(0o755)


PRISM = register(
    ToolSpec(
        name="prism",
        display="PRISM",
        kind=EnvKind.ARCHIVE,
        executable="bin/prism",
        env_var="GNN_CONNECTOR_PRISM",
        identity_args=("-version",),
        version_pattern=r"PRISM version (?P<version>[0-9][0-9.]*)",
        pin_keys=("version",),
        flags=("-exportmodel", "-exact", "-explicit", "-ex", "-maxiters", "-epsilon", "-version"),
        # bin/prism execs java with -Xmx from PRISM_JAVAMAXMEM: a JVM profile.
        profile=LeaseProfile(cpu_seconds=300, memory_mb=1024, wall_seconds=300, jvm=True),
        lease_env={"PRISM_JAVAMAXMEM": "1g"},
        post_install=_install_prism,
        license="GPL-2.0-only",
    )
)

# PRISM-games (stochastic multi-player games, rPATL) ships the same launcher as PRISM.
PRISMGAMES = register(
    ToolSpec(
        name="prismgames",
        display="PRISM-games",
        kind=EnvKind.ARCHIVE,
        executable="bin/prism",
        env_var="GNN_CONNECTOR_PRISMGAMES",
        identity_args=("-version",),
        version_pattern=r"PRISM-games version (?P<version>[0-9][0-9.]*)",
        pin_keys=("version",),
        flags=(
            "-exportmodel",
            "-exportstrat",
            "-prop",
            "-explicit",
            "-ex",
            "-maxiters",
            "-epsilon",
            "-version",
        ),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=1024, wall_seconds=300, jvm=True),
        lease_env={"PRISM_JAVAMAXMEM": "1g"},
        post_install=_install_prism,
        license="GPL-2.0-only",
    )
)


def _install_bng(directory: Path) -> None:
    """BNG2.pl from a zip keeps no executable bit: set it (its shebang runs perl)."""
    (directory / "bng-linux" / "BNG2.pl").chmod(0o755)


# BioNetGen's network generator, the Perl script BNG2.pl with its Perl2 modules, taken
# from the bionetgen wheel (a zip archive: no Python, no pip). Only the model file is
# accepted: never --console, --outdir or --log. The connector writes the actions block
# itself (BNG2.pl evaluates actions as Perl).
BNGL = register(
    ToolSpec(
        name="bngl",
        display="BioNetGen BNG2.pl",
        kind=EnvKind.ARCHIVE,
        executable="bng-linux/BNG2.pl",
        env_var="GNN_CONNECTOR_BNGL",
        identity_args=("-v",),
        version_pattern=r"BioNetGen version (?P<version>[0-9][0-9.]*)",
        pin_keys=("version",),
        flags=("-v",),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        post_install=_install_bng,
        license="MIT",
    )
)

CVC5 = register(
    ToolSpec(
        name="cvc5",
        kind=EnvKind.ARCHIVE,
        executable="bin/cvc5",
        env_var="GNN_CONNECTOR_CVC5",
        identity_args=("--version",),
        version_pattern=r"cvc5 (?P<version>[0-9][0-9.]*) \[git (?P<commit>[0-9a-f]+)",
        pin_keys=("version", "commit"),
        flags=("--lang=smt2", "--produce-models", "--dump-models", "--strict-parsing", "--version"),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=2048, wall_seconds=120),
        license="BSD-3-Clause",
    )
)

LEAN = register(
    ToolSpec(
        name="lean",
        display="Lean 4",
        kind=EnvKind.ARCHIVE,
        executable="bin/lean",
        env_var="GNN_CONNECTOR_LEAN",
        identity_args=("--version",),
        version_pattern=(
            r"Lean \(version (?P<version>[0-9][0-9.]*), [^,]*, commit (?P<commit>[0-9a-f]+)"
        ),
        pin_keys=("version", "commit"),
        # One worker thread with 8 MiB stacks: Lean's default stacks do not fit an
        # address-space limit (thread creation fails with EAGAIN).
        flags=("--version", "--json", "-j1", "-s8192"),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=8192, wall_seconds=300),
        license="Apache-2.0",
    )
)

# Storm is a separately installed executable. Record its probed version without
# treating a version string as a pinned binary.
STORM_FLAGS = ("--prism", "--jani", "--prop", "--janiproperty", "--version")
STORM = register(
    ToolSpec(
        name="storm",
        display="Storm",
        kind=EnvKind.NATIVE,
        executable="storm",
        env_var="GNN_CONNECTOR_STORM",
        version_pattern=r"Storm(?:-pomdp)? (?P<version>[0-9][0-9.]*)",
        pin_keys=("version",),
        flags=(
            *STORM_FLAGS,
            "--exact",
            "--exportscheduler",
            "--buildstateval",
            "--buildchoicelab",
            "--buildfull",
        ),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=4096, wall_seconds=300),
        license="GPL-3.0-only",
    )
)

STORM_POMDP = register(
    ToolSpec(
        name="storm_pomdp",
        display="storm-pomdp",
        kind=EnvKind.NATIVE,
        executable="storm-pomdp",
        env_var="GNN_CONNECTOR_STORM_POMDP",
        marker="storm",
        version_pattern=r"Storm-(?:POMDP|pomdp) (?P<version>[0-9][0-9.]*)",
        pin_keys=("version",),
        flags=(*STORM_FLAGS, "--belief-exploration"),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=4096, wall_seconds=300),
        license="GPL-3.0-only",
    )
)

# Coq comes from the distribution (Ubuntu 24.04: coq 8.18.0+dfsg-1build2); the pin
# names the version and no download, like Storm's.
COQ = register(
    ToolSpec(
        name="coq",
        display="coqc",
        kind=EnvKind.NATIVE,
        executable="coqc",
        env_var="GNN_CONNECTOR_COQ",
        version_pattern=r"version (?P<version>[0-9][0-9.]*)",
        pin_keys=("version",),
        flags=("-q", "--version"),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=4096, wall_seconds=300),
        license="LGPL-2.1-only",
    )
)

NWB = register(
    ToolSpec(
        name="nwb",
        display="PyNWB",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_NWB",
        distribution="pynwb",
        pin_keys=("version",),
        flags=("-I",),
        path_lookup=False,
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=300),
        license="BSD-3-Clause",
    )
)

# FMPy has a command line, but the connector needs FMI calls it does not expose
# (finite-difference Jacobians in model exchange, one co-simulation step at a time):
# `python -I <script> <request>` inside the pinned venv, with the script and the FMU as
# input files, so both are part of every captured run's key. No PATH fallback.
FMI = register(
    ToolSpec(
        name="fmi",
        display="FMPy",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_FMI",
        distribution="fmpy",
        pin_keys=("version",),
        flags=("-I",),
        path_lookup=False,
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=300),
        license="BSD-2-Clause",
    )
)

# The checkout pins the Noble ARM64 executable. The operator supplies the installation.
MODELICA = register(
    ToolSpec(
        name="modelica",
        display="OpenModelica (omc)",
        kind=EnvKind.NATIVE,
        executable="omc",
        env_var="GNN_CONNECTOR_MODELICA",
        identity_args=("--version",),
        version_pattern=r"OpenModelica v?(?P<version>\d+(?:\.\d+)+)",
        pin_keys=("version", "sha256"),
        lease_env={"OPENMODELICALIBRARY": ".", "MODELICAPATH": ".", "HOME": "."},
        flags=(),
        profile=LeaseProfile(cpu_seconds=300, memory_mb=4096, wall_seconds=600),
        license="OSMC-PL-1.8 or AGPL-3.0",
    )
)

RDF = register(
    ToolSpec(
        name="rdf",
        display="rdflib/pySHACL",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_RDF",
        distribution="rdflib",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="BSD-3-Clause",
    )
)

CWL = register(
    ToolSpec(
        name="cwl",
        display="cwltool",
        kind=EnvKind.UV_VENV,
        executable="cwltool",
        env_var="GNN_CONNECTOR_CWL",
        distribution="cwltool",
        pin_keys=("version",),
        # Validation only: cwltool never runs a workflow here.
        flags=("--validate", "--quiet", "--skip-schemas", "--strict", "--non-strict"),
        profile=LeaseProfile(cpu_seconds=120, memory_mb=2048, wall_seconds=180),
        path_lookup=False,
        license="Apache-2.0",
    )
)

GYMNASIUM = register(
    ToolSpec(
        name="gymnasium",
        display="Gymnasium (toy-text environments)",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_GYMNASIUM",
        distribution="gymnasium",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=1024, wall_seconds=120),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="MIT",
    )
)

PETTINGZOO = register(
    ToolSpec(
        name="pettingzoo",
        display="PettingZoo with MPE2 (multi-agent environments)",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_PETTINGZOO",
        distribution="pettingzoo",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=1024, wall_seconds=120),
        # pygame (imported by the environments, never initialized) prints a banner unless hidden
        lease_env={**_PY_ENV, "PYGAME_HIDE_SUPPORT_PROMPT": "1"},
        path_lookup=False,
        license="MIT",
    )
)

# The Opentrons simulator (``opentrons.simulate``) runs a protocol against simulated
# hardware; ``data/tools/opentrons_simulate.py`` points its configuration directory into
# the lease's scratch directory before importing it, so nothing is written elsewhere.
OPENTRONS = register(
    ToolSpec(
        name="opentrons",
        display="Opentrons Python Protocol API simulator",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_OPENTRONS",
        distribution="opentrons",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=1024, wall_seconds=120),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="Apache-2.0",
    )
)

# PyLabRobot's LiquidHandler over its Chatterbox backend (a simulation backend that logs
# each command instead of driving a robot); ``data/tools/pylabrobot_simulate.py`` runs the
# canonical protocol text the connector re-emits, whose grammar admits no hardware backend.
PYLABROBOT = register(
    ToolSpec(
        name="pylabrobot",
        display="PyLabRobot LiquidHandler with the Chatterbox simulation backend",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_PYLABROBOT",
        distribution="pylabrobot",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=1024, wall_seconds=120),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="MIT",
    )
)

# asyncua, an OPC UA client and server; ``data/tools/opcua_read.py`` starts a local test
# server loaded from a NodeSet on the loopback interface inside the lease and reads it
# through the client. It never connects anywhere else.
OPCUA = register(
    ToolSpec(
        name="opcua",
        display="asyncua OPC UA client and local test server",
        kind=EnvKind.UV_VENV,
        executable="python",
        env_var="GNN_CONNECTOR_OPCUA",
        distribution="asyncua",
        pin_keys=("version",),
        subcommands=frozenset({"-I"}),
        flags=(),
        profile=LeaseProfile(cpu_seconds=60, memory_mb=1024, wall_seconds=120),
        lease_env=_PY_ENV,
        path_lookup=False,
        license="LGPL-3.0-or-later",
    )
)

# The simulation client uses a separate read profile in the same interpreter.
OPCUA_OBSERVE = register(
    replace(
        OPCUA,
        name="opcua_observe",
        display="asyncua OPC UA simulation reader",
        env_dir=OPCUA.directory,
        marker=OPCUA.test_marker,
        profile=LeaseProfile(cpu_seconds=10, memory_mb=512, wall_seconds=20, network="read"),
    )
)

__all__ = [
    "ALLOY",
    "ARVIZ",
    "BNGL",
    "BPL",
    "CELLML",
    "COQ",
    "CVC5",
    "CWL",
    "FMI",
    "GYMNASIUM",
    "LEAN",
    "MAUDE",
    "MCRL2",
    "MODELICA",
    "NUSMV",
    "NWB",
    "OPCUA",
    "OPCUA_OBSERVE",
    "OPENTRONS",
    "PDDL",
    "PETTINGZOO",
    "PGMPY",
    "PRISM",
    "PRISMGAMES",
    "PYLABROBOT",
    "RDDL",
    "RDF",
    "SARSOP",
    "SBML",
    "SBOL",
    "SEDML",
    "SPIN",
    "SPM",
    "STORM",
    "STORM_POMDP",
    "TLA",
    "Z3",
    "BuildError",
    "CapturedRun",
    "EnvKind",
    "LeaseProfile",
    "Location",
    "RunStore",
    "ToolCall",
    "ToolRun",
    "ToolSpec",
    "build",
    "check_args",
    "describe",
    "execute",
    "fetch_member",
    "get",
    "identity",
    "locate",
    "names",
    "probe_identity",
    "register",
    "run",
    "specs",
    "status",
    "tool_record",
]


# ------------------------------------------------------- environment report (#153)
def host_prerequisites(spec: ToolSpec | str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Host binaries and download availability required to build ``spec``."""
    spec = get(spec)
    pin = read_pin(spec, root)
    required: list[str] = []
    if spec.kind is EnvKind.UV_VENV:
        required.append("uv")
    elif spec.kind is EnvKind.JAR:
        required.append("java")
    elif spec.kind is EnvKind.CONTAINER:
        required.append("docker|podman")
    elif spec.kind is EnvKind.SOURCE:
        if any(isinstance(s, Mapping) and s.get("git") for s in pin.get("sources") or []):
            required.append("git")
        for step in pin.get("build") or []:
            run_cmd = step.get("run") if isinstance(step, Mapping) else None
            if isinstance(run_cmd, list) and run_cmd:
                exe = str(run_cmd[0])
                if not exe.startswith(".") and "/" not in exe and exe not in required:
                    required.append(exe)
    for item in pin.get("prereqs") or []:
        name = str(item)
        if name not in required:
            required.append(name)

    missing: list[str] = []
    for req in required:
        if req == "java":
            if locate_java() is None:
                missing.append("java")
        elif req == "docker|podman":
            if locate_container_runtime() is None:
                missing.append("docker|podman")
        elif shutil.which(req) is None:
            missing.append(req)

    downloads = spec.kind in (EnvKind.NATIVE, EnvKind.JAR, EnvKind.ARCHIVE)
    download_pinned = (
        not downloads or bool(pin.get("url")) or isinstance(pin.get("archive"), Mapping)
    )
    return {
        "required": required,
        "missing": missing,
        "download_pinned": download_pinned,
        "ready": not missing and download_pinned and bool(pin),
    }


def _frozen_env_status(root: Path) -> dict[str, Any]:
    """Status of the repository's frozen environments (.venv, .gnn-venv, .bpl-venv)."""
    envs: dict[str, Any] = {}
    venv_py = _bin(root / ".venv", "python")
    envs["project_venv"] = {
        "path": ".venv",
        "present": venv_py.is_file(),
        "shebang_ok": _shebang_ok(_bin(root / ".venv", "gnn-connector"))
        if _bin(root / ".venv", "gnn-connector").is_file()
        else None,
    }
    gnn_pin: dict[str, Any] = {}
    try:
        gnn_pin = json.loads((root / ".github" / "gnn-pin.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        gnn_pin = {}
    gnn_py = _bin(root / ".gnn-venv", "python")
    envs["gnn_venv"] = {
        "path": ".gnn-venv",
        "present": gnn_py.is_file(),
        "pinned_tag": gnn_pin.get("tag"),
        "pinned_commit": gnn_pin.get("commit"),
    }
    bpl_pin = read_pin(BPL, root)
    bpl_exe = _bin(root / ".bpl-venv", "bplc")
    envs["bpl_venv"] = {
        "path": ".bpl-venv",
        "present": bpl_exe.is_file(),
        "shebang_ok": _shebang_ok(bpl_exe) if bpl_exe.is_file() else None,
        "pinned_version": bpl_pin.get("version"),
        "pinned_commit": bpl_pin.get("commit"),
    }
    return envs


def environment_report(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Versioned report separating host prerequisites, frozen environments,
    record/replay evidence, real-tool conformance, and unavailable tools (#153)."""
    import platform

    host_tools = {}
    for cmd in ("uv", "git", "java", "cc", "gcc", "make", "cmake", "perl", "docker", "podman"):
        host_tools[cmd] = shutil.which(cmd) if cmd != "java" else locate_java()

    record_replay: dict[str, Any] = {}
    real_tool: dict[str, Any] = {}
    unavailable: dict[str, Any] = {}
    fixtures_dir = root / "tests" / "fixtures"

    for spec in specs():
        runs_path = fixtures_dir / spec.name / "runs.json"
        if runs_path.is_file():
            try:
                store = RunStore.load(runs_path, spec.name)
                record_replay[spec.name] = {
                    "path": str(runs_path.relative_to(root)),
                    "runs": len(store.runs),
                    "has_identity": store.identity is not None,
                    "sha256": file_sha256(runs_path),
                }
            except ValueError as exc:
                record_replay[spec.name] = {
                    "path": str(runs_path.relative_to(root)),
                    "error": str(exc),
                }
        prereq = host_prerequisites(spec, root)
        found = locate(spec, root)
        if found is not None:
            rec = tool_record(spec, found)
            entry: dict[str, Any] = {
                "kind": spec.kind.value,
                "marker": spec.test_marker,
                "origin": found.origin,
                "path": found.path,
                "identity": rec,
                "matches_pin": bool(rec.get("matches_pin")),
            }
            if spec.kind is EnvKind.UV_VENV:
                entry["shebang_ok"] = _shebang_ok(Path(found.path))
            real_tool[spec.name] = entry
        else:
            pin = read_pin(spec, root)
            reason = (
                f"missing host prerequisites: {', '.join(prereq['missing'])}"
                if prereq["missing"]
                else (
                    str(pin.get("obtain") or "no download pinned")
                    if not prereq["download_pinned"]
                    else spec.missing_reason()
                )
            )
            unavailable[spec.name] = {
                "kind": spec.kind.value,
                "marker": spec.test_marker,
                "reason": reason,
                "missing_prerequisites": prereq["missing"],
                "download_pinned": prereq["download_pinned"],
                "has_replay": spec.name in record_replay,
            }

    return {
        "schema": REPORT_SCHEMA,
        "host_prerequisites": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "tools": host_tools,
        },
        "frozen_environments": _frozen_env_status(root),
        "record_replay_evidence": record_replay,
        "real_tool_conformance": real_tool,
        "unavailable_tools": unavailable,
        "counts": {
            "registered": len(specs()),
            "with_replay": len(record_replay),
            "available": len(real_tool),
            "unavailable": len(unavailable),
        },
    }


def build_all(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Attempt to build every buildable pinned tool, summarizing built/unavailable/failed (#153)."""
    built: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    failed: dict[str, str] = {}
    for spec in specs():
        if spec.builder:
            continue
        prereq = host_prerequisites(spec, root)
        if not prereq["download_pinned"]:
            pin = read_pin(spec, root)
            unavailable[spec.name] = str(pin.get("obtain") or "no download pinned")
            continue
        if prereq["missing"]:
            unavailable[spec.name] = f"missing host prerequisites: {', '.join(prereq['missing'])}"
            continue
        try:
            built[spec.name] = build(spec, root)
        except BuildError as exc:
            failed[spec.name] = str(exc)
    return {
        "schema": REPORT_SCHEMA,
        "built": built,
        "unavailable": unavailable,
        "failed": failed,
        "counts": {
            "built": len(built),
            "unavailable": len(unavailable),
            "failed": len(failed),
        },
    }
