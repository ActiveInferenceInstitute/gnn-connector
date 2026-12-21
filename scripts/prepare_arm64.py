# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Opt-in pytest setup for one native group on Ubuntu 24.04 ARM64."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
from scripts import check_modelica, check_storm
from scripts.check_linux import NATIVE_MARKERS

from gnn_connector.runtime import tools

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads(Path(__file__).with_name("linux_arm64.json").read_bytes())
OMC = json.loads((ROOT / ".github/modelica-pin.json").read_bytes())
TRIPLE = "aarch64-linux-gnu"
RECORD = pytest.StashKey[dict]()
ORIGINS = (
    "https://ports.ubuntu.com/ubuntu-ports/pool/",
    OMC["vendor"]["repository"] + "pool/",
    check_storm.DEBIAN.url.rsplit("/", 1)[0] + "/",
    "https://github.com/prismmodelchecker/prism/releases/download/v4.12/",
    "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/",
)


@dataclass(frozen=True)
class Archive:
    url: str
    size: int
    sha256: str

    @property
    def filename(self):
        return self.url.rsplit("/", 1)[-1]


def packages(group: str) -> dict[str, Archive]:
    """Use the existing release pins for both compiler and model checker."""
    sizes = LOCK["sizes"]
    if group == "modelica":
        selected = {name: Archive(**info) for name, info in LOCK[group].items()}
        for name, item in OMC["packages"].items():
            url = OMC["vendor"]["repository"] + item["filename"]
            selected[name] = Archive(url, sizes[name], item["sha256"])
        return selected
    if group not in {"storm", "prism"}:
        raise ValueError("unknown ARM64 group")
    storm = check_storm.DEBIAN
    selected = {name: Archive(**info) for name, info in LOCK["storm"].items()}
    selected["storm"] = Archive(storm.url, sizes["storm"], storm.archive_sha256)
    if group == "prism":
        selected.update({name: Archive(**info) for name, info in LOCK["prism"].items()})
    return selected


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(item: Archive, target: Path, archives: Path | None) -> None:
    """Copy into a new private directory. Accept only the exact bounded release."""
    url = urlsplit(item.url)
    if (
        not item.url.startswith(ORIGINS)
        or ".." in url.path.split("/")
        or not re.fullmatch("[a-f0-9]{64}", item.sha256)
        or url.query
        or url.fragment
        or not re.fullmatch(r"[A-Za-z0-9_+.~-]+\.(deb|tar\.gz)", item.filename)
        or not 0 < item.size <= 54_000_000
    ):
        raise ValueError("unexpected ARM64 archive origin, name or size")
    with target.open("xb") as output:
        if archives is not None:
            file = archives / item.filename
            if file.is_symlink() or not file.is_file() or file.stat().st_size != item.size:
                raise ValueError(f"missing file or incorrect size for {item.filename}")
            with file.open("rb") as src:
                output.write(src.read(item.size + 1))
    if archives is None:
        subprocess.run(
            [
                "curl",
                "--disable",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-redirs",
                "4",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "15",
                "--max-time",
                "90",
                "--max-filesize",
                str(item.size),
                "--output",
                str(target),
                "--",
                item.url,
            ],
            check=True,
            timeout=100,
        )
    if target.stat().st_size != item.size or digest(target) != item.sha256:
        raise ValueError(f"unexpected SHA-256 or size for {item.filename}")


def require_host() -> None:
    if (platform.system(), platform.machine()) != ("Linux", "aarch64") or os.geteuid() == 0:
        raise ValueError("run as an unprivileged user on Ubuntu 24.04 ARM64")
    if any(key.startswith("LD_") and value for key, value in os.environ.items()):
        raise ValueError("unset ambient loader overrides before ARM64 verification")
    for spec in (tools.MODELICA, tools.STORM, tools.STORM_POMDP, tools.PRISM):
        if os.environ.get(spec.env_var):
            raise ValueError(f"unset {spec.env_var} before preparing a native group")
    release = platform.freedesktop_os_release()
    if (release["ID"], release["VERSION_ID"]) != ("ubuntu", "24.04"):
        raise ValueError("expected Ubuntu 24.04 ARM64")


def fingerprint(root: Path) -> str:
    """Hash the relative names, file contents and link targets of a fresh installation."""
    if root.resolve() != root or not root.is_dir():
        raise ValueError("invalid runtime directory")
    files = {}
    for file in sorted(root.rglob("*")):
        name = file.relative_to(root).as_posix()
        if file.is_symlink():
            if not file.resolve().is_relative_to(root):
                raise ValueError(f"external runtime link: {name}")
            files[name] = "link:" + str(file.readlink())
        elif file.is_file():
            files[name] = digest(file)
        elif not file.is_dir():
            raise ValueError(f"unexpected runtime file: {name}")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def check_tree(root: Path, expected: str) -> None:
    if fingerprint(root) != expected:
        raise ValueError("staged runtime changed")


def library_path(prefix: Path) -> str:
    """The two library directories are derived from the installation, never from the shell."""
    lib = prefix / "lib"
    dirs = (lib, lib / TRIPLE)
    if any(d.resolve() != d or not d.is_dir() or set(str(d)) & set("$:;") for d in dirs):
        raise ValueError("unexpected Storm library path")
    return os.pathsep.join(map(str, dirs))


@contextmanager
def storm_paths(prefix: Path):
    """Supply only the two real Storm programs with their verified shared libraries."""
    runtime = library_path(prefix)
    expected = fingerprint(prefix / "lib")
    execute = tools.execute

    def with_libraries(call):
        if call.tool not in check_storm.DEBIAN.digests:
            return execute(call)
        if (
            not call.argv
            or call.argv[0] != str(prefix / "bin" / tools.get(call.tool).executable)
            or (library_path(prefix) != runtime or any(key.startswith("LD_") for key in call.env))
        ):
            raise ValueError("unexpected Storm program path")
        check_tree(prefix / "lib", expected)
        return execute(replace(call, env={**call.env, "LD_LIBRARY_PATH": runtime}))

    with patch.object(tools, "execute", with_libraries):
        yield
    check_tree(prefix / "lib", expected)


def unpack(archives: Path, root: Path) -> None:
    """No package manager transactions or installation scripts."""
    for file in sorted(archives.iterdir()):
        if file.suffix == ".deb":
            subprocess.run(
                ["dpkg-deb", "--extract", str(file), str(root)],
                env={**os.environ, "DPKG_DEB_THREADS_MAX": "1"},
                check=True,
                timeout=60,
            )
        else:
            with tarfile.open(file, "r:gz") as bundle:
                bundle.extractall(root, filter="data")


def prepare_modelica(prefix: Path, stack: ExitStack) -> dict:
    libs = prefix / "lib" / TRIPLE
    for soname in (
        "libomniORB4.so.3",
        "libomnithread.so.4",
        "libgfortran.so.5",
        "blas/libblas.so.3",
        "lapack/liblapack.so.3",
    ):
        if not (libs / soname).is_file():
            raise ValueError(f"missing OpenModelica library: {soname}")
        (libs / "omc" / Path(soname).name).symlink_to(Path("..") / soname)
    for name in ("blas", "lapack"):
        (libs / "omc" / f"lib{name}.so").symlink_to(f"lib{name}.so.3")
    stack.enter_context(patch.dict(os.environ, {"GNN_CONNECTOR_MODELICA": str(prefix / "bin/omc")}))
    check_modelica.check_installation(OMC)
    return {"omc": {"version": OMC["version"], "sha256": OMC["sha256"]}}


def prepare_prism(root: Path, stack: ExitStack) -> dict:
    prism = root / "prism-4.12-linux64-arm"
    jre = root / "jdk-21.0.13.1+2-jre"
    for name, expected in LOCK["members"].items():
        if digest(root / name) != expected:
            raise ValueError(f"unexpected ARM64 member: {name}")
    launcher = prism / "bin/prism"
    relocated, count = re.subn(
        rb"(?m)^PRISM_DIR=.*$", f'PRISM_DIR="{prism}"'.encode(), launcher.read_bytes()
    )
    if count != 1 or not shutil.which("awk"):
        raise ValueError("expected PRISM launcher and awk")
    tools.PRISM.post_install(prism)
    if launcher.read_bytes() != relocated:
        raise ValueError("unexpected PRISM launcher relocation")
    env = {
        "GNN_CONNECTOR_PRISM": str(launcher),
        "JAVA_HOME": str(jre),
        "PATH": str(jre / "bin") + os.pathsep + os.environ["PATH"],
    }
    stack.enter_context(patch.dict(os.environ, env))
    java = subprocess.check_output(
        [str(jre / "bin/java"), "--version"], env={"PATH": env["PATH"]}, text=True, timeout=15
    )
    if not java.startswith("openjdk 21.0.13.1 ") or "Temurin-21.0.13.1+2" not in java:
        raise ValueError("unexpected Temurin version")
    location = tools.locate("prism")
    if not location or tools.probe_identity("prism", location) != {"version": "4.12"}:
        raise ValueError("expected PRISM 4.12")
    return {
        "prism": {"version": "4.12", "sha256": digest(launcher)},
        "java": {"version": java.strip(), "sha256": digest(jre / "bin/java")},
    }


def prepare(group: str, archives: Path | None, stack: ExitStack) -> dict:
    require_host()
    work = Path(stack.enter_context(TemporaryDirectory(prefix="native-"))).resolve()
    if work.is_relative_to(ROOT) or not re.fullmatch(r"/[a-zA-Z0-9_+./-]+", str(work)):
        raise ValueError("use a simple temporary path outside the checkout")
    inputs, root = work / "inputs", work / "runtime"
    inputs.mkdir()
    root.mkdir()
    selected = packages(group)
    for item in selected.values():
        acquire(item, inputs / item.filename, archives)
    if group == "modelica":
        check_modelica.check_packages(inputs, OMC)
    unpack(inputs, root)
    prefix = root / "usr"
    if group == "modelica":
        programs = prepare_modelica(prefix, stack)
    else:
        programs = {}
        overrides = {}
        for name in check_storm.DEBIAN.digests:
            spec = tools.get(name)
            path = prefix / "bin" / spec.executable
            check_storm.check_binary(check_storm.DEBIAN, name, path)
            overrides[spec.env_var] = str(path)
        stack.enter_context(patch.dict(os.environ, overrides))
        stack.enter_context(storm_paths(prefix))
        if group == "prism":
            programs.update(prepare_prism(root, stack))
    checksum = fingerprint(root)
    stack.callback(check_tree, root, checksum)
    return {
        "group": group,
        "source": "download" if archives is None else "archives",
        "runtime_sha256": checksum,
        "programs": programs,
        "inputs": {k: asdict(v) for k, v in selected.items()},
    }


def pytest_addoption(parser):
    parser.addoption("--arm64-group", choices=("modelica", "storm", "prism"))
    parser.addoption("--arm64-download", action="store_true")
    parser.addoption("--arm64-archives", type=Path)


def pytest_sessionstart(session):
    """Prepare before collection so import-time skip conditions see verified executables."""
    cfg = session.config
    group = cfg.getoption("arm64_group")
    archives = cfg.getoption("arm64_archives")
    if (
        not group
        or cfg.rootpath != ROOT
        or cfg.inipath != ROOT / "pyproject.toml"
        or cfg.option.collectonly
        or cfg.option.markexpr != NATIVE_MARKERS[group]
        or cfg.getoption("arm64_download") == (archives is not None)
    ):
        raise pytest.UsageError("select one ARM64 test group and one package source")
    stack = ExitStack()
    cfg.add_cleanup(stack.close)
    try:
        cfg.stash[RECORD] = prepare(group, archives, stack)
    except (ValueError, OSError, subprocess.SubprocessError, tarfile.TarError) as exc:
        raise pytest.UsageError(f"ARM64 preparation failed: {exc}") from exc


@pytest.fixture(scope="session", autouse=True)
def arm64_record(request, record_testsuite_property):
    record_testsuite_property("arm64", json.dumps(request.config.stash[RECORD], sort_keys=True))
