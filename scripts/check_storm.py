# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check the two command-line programs for an optional Storm release qualification."""

import json
import os
import platform
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from gnn_connector.core.hashing import file_hash
from gnn_connector.runtime import tools

VERSION = "2.0.0"
BANNERS = {"storm": "Storm", "storm_pomdp": "Storm-POMDP"}


@dataclass(frozen=True)
class Release:
    host: str
    url: str
    archive_sha256: str
    directory: str
    digests: dict[str, str]

    def evidence(self, name):
        spec = tools.get(name)
        return {
            "platform": self.host,
            "archive_url": self.url,
            "archive_sha256": self.archive_sha256,
            "member": f"{self.directory}/{spec.executable}-{VERSION}",
            "executable_sha256": self.digests[name],
            "version": VERSION,
            "tool_license": spec.license,
        }


# Hash the regular files in the upstream packages before relocation. Neither a
# symlink name nor a wrapper that prints the right version identifies the tool.
BOTTLE = Release(
    "Darwin-arm64",
    "https://github.com/stormchecker/homebrew-stormchecker/releases/download/"
    "stormchecker-2.0.0_1/stormchecker-2.0.0_1.arm64_golden_gate.bottle.tar.gz",
    "6ce5ce98f19dbb67e2f2c50c2a67a2611d08bb317d414b7fd9c6ef4faec75ca6",
    "stormchecker/2.0.0_1/bin",
    {
        "storm": "118c07ffb6414f78252a93ec7d8659a47983daf7352db166d770e6e46a7fa74b",
        "storm_pomdp": "bfc7a0424eff5b89b30893d5b55b39af8549d35060b256f07b252c82c7237dfa",
    },
)
DEBIAN = Release(
    "Linux-aarch64",
    "https://github.com/stormchecker/storm/releases/download/2.0.0/storm-2.0.0-debian12-arm64.deb",
    "eccee84f5c69140dc36dd01b5bba09f6ed58368e3ba8bb469dd0e6833fda1d3d",
    "./usr/bin",
    {
        "storm": "b963093f99f9777a7e16818c8f6f99c7cddf92ee79d68c47a19904c1f2d0998f",
        "storm_pomdp": "e0dd6877bb621a75d0bddb8413925a8ce793adc8a5148c9e838359c163f0dcbe",
    },
)


def host_release():
    host = f"{platform.system()}-{platform.machine()}"
    for release in (BOTTLE, DEBIAN):
        if release.host == host:
            return release
    raise ValueError(f"no Storm qualification pin for {host}")


def check_binary(release, name, path):
    if file_hash(Path(path)) != "sha256:" + release.digests[name]:
        raise ValueError(f"{name}: executable SHA-256 differs from {release.host} release")


@contextmanager
def qualified(*, library_path=None, observe=None, include_pomdp=True):
    """Verify selected overrides before any model checks. Keep normal discovery unchanged."""
    release = host_release()
    extra = {}
    if library_path is not None:
        dirs = library_path.split(os.pathsep)
        if release != BOTTLE or not all(Path(d).is_absolute() and Path(d).is_dir() for d in dirs):
            raise ValueError("use absolute library directories for the unrelocated bottle")
        extra["DYLD_LIBRARY_PATH"] = library_path
    locations = {}
    for name in BANNERS:
        if name == "storm_pomdp" and not include_pomdp:
            continue
        location = tools.locate(name)
        if not location or location.origin != "env" or not Path(location.path).is_absolute():
            raise ValueError(f"set {tools.get(name).env_var} to the absolute executable path")
        check_binary(release, name, location.path)
        locations[name] = location
    execute = tools.execute

    def checked(call):
        name = call.tool
        if name == "prism":
            return execute(call)  # independent comparison, outside the Storm pin
        if name not in locations:
            raise ValueError(f"{name}: no qualified executable")
        path = locations[name].path
        if call.argv[0] != path:
            raise ValueError(f"{name}: executable changed")
        check_binary(release, name, path)
        lease = execute(replace(call, env={**call.env, **extra}))
        check_binary(release, name, path)
        if (
            lease.executable != path
            or lease.command != list(call.argv)
            or lease.exit_code is None
            or lease.error
            or lease.timed_out
            or lease.truncated
        ):
            raise ValueError(f"{name}: incomplete or mismatched lease")
        if call.purpose == "identity":
            banner = f"{BANNERS[name]} {VERSION}".encode()
            if (
                call.argv[1:] != ("--version",)
                or not lease.ok
                or lease.stdout.splitlines()[:1] != [banner]
            ):
                raise ValueError(f"{name}: unexpected version probe")
        if observe:
            observe(release, call, lease)
        return lease

    tools.clear_caches()
    try:
        with patch.object(tools, "execute", checked):
            for name, location in locations.items():
                if tools.identity(name, location).get("version") != VERSION:
                    raise ValueError(f"{name}: version differs from release")
            yield release
    finally:
        tools.clear_caches()


# Only loaded as a pytest plugin by explicit -p selection for the release tests.
def pytest_addoption(parser):
    parser.addoption("--storm-library-path", help="library directories for the raw Storm bottle")


@pytest.fixture(scope="session", autouse=True)
def storm_release(request, record_testsuite_property):
    """Write evidence for the selected live tests to their existing JUnit report."""
    pomdp = os.getenv(tools.STORM_POMDP.env_var, "").strip().lower() not in tools.DISABLED
    path = request.config.getoption("storm_library_path")
    with qualified(library_path=path, include_pomdp=pomdp) as release:
        for name in BANNERS:
            if name == "storm" or pomdp:
                record_testsuite_property(name, json.dumps(release.evidence(name), sort_keys=True))
        yield
