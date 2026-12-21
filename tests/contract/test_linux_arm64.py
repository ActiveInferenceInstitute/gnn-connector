# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Offline controls for the explicit Ubuntu ARM64 verification mode."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from scripts import check_linux

ROOT = Path(__file__).resolve().parents[2]


def test_manual_arm64_job_reuses_public_pins_without_changing_other_jobs():
    text = (ROOT / ".github/workflows/linux-arm64.yml").read_text()
    workflow = yaml.safe_load(text)
    assert list(workflow["on"]) == ["workflow_dispatch"]
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert list(inputs) == ["group"]
    assert inputs["group"]["type"] == "choice"
    assert inputs["group"]["default"] == "none"
    assert inputs["group"]["options"] == ["none", "modelica", "storm", "prism"]
    assert workflow["permissions"] == {"contents": "read"}
    assert all(x not in text.lower() for x in ("secrets", "sudo", "upload-artifact", "docker"))
    (job,) = workflow["jobs"].values()
    assert job["runs-on"] == "ubuntu-24.04-arm"
    assert job["if"] == "github.ref == 'refs/heads/main' && inputs.group != 'none'"
    assert not ({"permissions", "environment", "strategy", "container"} & job.keys())
    assert 1 <= job["timeout-minutes"] <= 30
    baseline = yaml.safe_load((ROOT / ".github/workflows/linux.yml").read_text())
    assert [s for s in job["steps"] if "uses" in s] == [
        s for s in baseline["jobs"]["verify"]["steps"] if "uses" in s
    ]
    assert job["env"]["UV_PYTHON"] == "3.14.11"
    assert job["env"]["GNN_CONNECTOR_GNN_PYTHON"] == "none"
    commands = "\n".join(s.get("run", "") for s in job["steps"])
    assert 'scripts/check_linux.py --native "$GROUP" --download' in commands
    assert "sha256sum --strict --check SHA256SUMS" in commands
    assert "${{" not in commands and "./run.sh all" not in commands


@pytest.mark.parametrize("group,count", [("modelica", 9), ("storm", 11), ("prism", 13)])
def test_prepare_is_explicit_and_preserves_release_selection(group, count, tmp_path):
    from scripts import prepare_arm64 as arm

    plain = check_linux.native_test_args(group)
    staged = check_linux.native_test_args(group, archives=tmp_path)
    assert plain[-2:] == staged[-2:] == ("-m", check_linux.NATIVE_MARKERS[group])
    assert "scripts.prepare_arm64" not in plain
    assert "scripts.prepare_arm64" in staged
    assert ("scripts.check_storm" in staged) == (group != "modelica")
    assert "--arm64-download" not in staged and str(tmp_path) in staged
    assert "--arm64-download" in check_linux.native_test_args(group, download=True)
    packages = arm.packages(group)
    assert len(packages) == count
    assert set(arm.packages("storm")) < set(arm.packages("prism"))
    assert set(arm.packages("modelica")).isdisjoint(arm.packages("prism"))
    for archive in packages.values():
        assert 0 < archive.size <= 54_000_000
        assert len(bytes.fromhex(archive.sha256)) == 32 and archive.url.startswith("https://")


@pytest.mark.parametrize("group", [None, "tapaal"])
def test_do_not_extend_default_or_tapaal(group):
    with pytest.raises(ValueError, match="ARM64"):
        check_linux.native_test_args(group, download=True)


def test_verify_all_archives_before_extraction(tmp_path, monkeypatch):
    from scripts import prepare_arm64 as arm

    data = b"content"
    item = arm.Archive(
        "https://ports.ubuntu.com/ubuntu-ports/pool/example.deb",
        len(data),
        hashlib.sha256(data).hexdigest(),
    )
    folder = tmp_path / "archives"
    folder.mkdir()
    file = folder / "example.deb"
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected subprocess"))
    with pytest.raises((FileNotFoundError, ValueError)):
        arm.acquire(item, tmp_path / "missing", folder)
    for index, wrong in enumerate((b"corrupt", data + b"x")):
        file.write_bytes(wrong)
        with pytest.raises(ValueError, match=r"SHA-256|size"):
            arm.acquire(item, tmp_path / f"bad-{index}", folder)
    file.write_bytes(data)
    dest = tmp_path / "ok"
    arm.acquire(item, dest, folder)
    assert dest.read_bytes() == data
    with pytest.raises(FileExistsError):
        arm.acquire(item, dest, folder)
    assert file.read_bytes() == data


def test_download_has_strict_limits_and_checks_bytes(tmp_path, monkeypatch):
    from scripts import prepare_arm64 as arm

    def transport(argv, **kwargs):
        assert argv[:2] == ["curl", "--disable"]
        assert argv[argv.index("--max-filesize") + 1] == "7"
        assert argv[argv.index("--proto-redir") + 1] == "=https"
        assert kwargs["check"] and kwargs["timeout"] <= 150
        Path(argv[argv.index("--output") + 1]).write_bytes(b"corrupt")

    monkeypatch.setattr(subprocess, "run", transport)
    item = arm.Archive("https://ports.ubuntu.com/ubuntu-ports/pool/example.deb", 7, "a" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        arm.acquire(item, tmp_path / "bad", None)


def test_reject_loader_overrides_and_unsafe_paths(monkeypatch, tmp_path):
    from scripts import prepare_arm64 as arm

    monkeypatch.setattr(arm.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(arm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(arm.os, "geteuid", lambda: 1000)
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"):
        with monkeypatch.context() as m:
            m.setenv(key, str(tmp_path))
            with pytest.raises(ValueError, match="loader"):
                arm.require_host()
    for char in (":", ";", "$"):
        invalid = tmp_path / ("bad" + char + "name")
        (invalid / "lib" / arm.TRIPLE).mkdir(parents=True)
        with pytest.raises(ValueError, match="Storm library path"):
            arm.library_path(invalid)
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"):
        monkeypatch.delenv(key, raising=False)
    with monkeypatch.context() as m:
        m.setenv("GNN_CONNECTOR_STORM", "/unexpected")
        with pytest.raises(ValueError, match="unset GNN_CONNECTOR"):
            arm.require_host()
    with monkeypatch.context() as m:
        m.setattr(arm.platform, "machine", lambda: "x86_64")
        with pytest.raises(ValueError, match="ARM64"):
            arm.require_host()


def test_missing_mismatched_and_escaping_libraries_are_refused(tmp_path):
    from scripts import prepare_arm64 as arm

    root = tmp_path / "stage"
    root.mkdir()
    file = root / "control.so.1"
    file.write_bytes(b"approved")
    expected = arm.fingerprint(root)
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="runtime"):
        arm.check_tree(root, expected)
    file.unlink()
    with pytest.raises(ValueError, match="runtime"):
        arm.check_tree(root, expected)
    file.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="link"):
        arm.fingerprint(root)


def test_program_specific_library_path(tmp_path, monkeypatch):
    from scripts import prepare_arm64 as arm

    from gnn_connector.runtime import tools

    prefix = tmp_path / "storm" / "usr"
    libs = prefix / "lib"
    (libs / "aarch64-linux-gnu").mkdir(parents=True)
    (prefix / "bin").mkdir()
    library = libs / "probe.so"
    library.write_bytes(b"original")
    observed = []
    monkeypatch.setattr(tools, "execute", observed.append)
    call = tools.ToolCall(
        "storm",
        (str(prefix / "bin/storm"), "--version"),
        (),
        (),
        None,
        tmp_path,
        None,
        {},
        purpose="identity",
    )
    with arm.storm_paths(prefix):
        tools.execute(call)
        assert observed[-1].env == {
            "LD_LIBRARY_PATH": os.pathsep.join(map(str, (libs, libs / "aarch64-linux-gnu")))
        }
        assert observed[-1].argv == call.argv and not call.env
        prism = SimpleNamespace(tool="prism", env={})
        tools.execute(prism)
        assert observed[-1] is prism
        with pytest.raises(ValueError, match="path"):
            tools.execute(arm.replace(call, argv=("elsewhere",)))
        with pytest.raises(ValueError, match="path"):
            tools.execute(arm.replace(call, env={"LD_PRELOAD": "ignored"}))
        with pytest.raises(ValueError, match="path"):
            tools.execute(arm.replace(call, argv=()))
        library.write_bytes(b"different")
        with pytest.raises(ValueError, match="runtime"):
            tools.execute(call)
        library.write_bytes(b"original")
    assert len(observed) == 2


def test_prepared_report_does_not_accept_partial_skips_or_missing_identity(tmp_path):
    out = tmp_path / "tests.xml"
    record = json.dumps({"group": "prism"})
    out.write_text(f"""<testsuite><properties>
      <property name="arm64" value='{record}'/>
    </properties><testcase/><testcase><skipped/></testcase></testsuite>""")
    with pytest.raises(ValueError, match="skip"):
        check_linux.prepared_results(out, "prism")
    out.write_text("<testsuite><testcase/></testsuite>")
    with pytest.raises(ValueError, match="identity"):
        check_linux.prepared_results(out, "prism")


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/unknown/releases/example.deb",
        "http://ports.ubuntu.com/ubuntu-ports/pool/example.deb",
        "https://ports.ubuntu.com/ubuntu-ports/pool/../example.deb",
        "https://ports.ubuntu.com/ubuntu-ports/pool/example.deb?different",
    ],
)
def test_wrong_origin_never_starts_a_download(url, tmp_path, monkeypatch):
    from scripts import prepare_arm64 as arm

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="origin"):
        arm.acquire(arm.Archive(url, 1, "0" * 64), tmp_path / "out", None)
    assert not (tmp_path / "out").exists()


def test_reject_archives_before_unpacking_any_package(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from scripts import prepare_arm64 as arm

    monkeypatch.setattr(arm, "require_host", lambda: None)
    monkeypatch.setattr(arm, "unpack", lambda *_: pytest.fail("must check every input first"))
    file = tmp_path / "first.deb"
    file.write_bytes(b"verified")
    one = arm.Archive("https://ports.ubuntu.com/ubuntu-ports/pool/first.deb", 8, arm.digest(file))
    two = arm.replace(one, url=one.url.replace("first", "second"))
    monkeypatch.setattr(arm, "packages", lambda group: {"first": one, "second": two})
    with ExitStack() as stack, pytest.raises(ValueError, match=r"second\.deb"):
        arm.prepare("storm", tmp_path, stack)


def test_refuse_storm_path_via_directory_symlink(tmp_path):
    from scripts import prepare_arm64 as arm

    outside = tmp_path / "extra"
    outside.mkdir()
    prefix = tmp_path / "stage"
    (prefix / "lib").mkdir(parents=True)
    (prefix / "lib" / arm.TRIPLE).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Storm library path"):
        arm.library_path(prefix)


def test_reject_unexpected_prism_member_before_install(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from scripts import prepare_arm64 as arm

    first = tmp_path / next(iter(arm.LOCK["members"]))
    first.parent.mkdir(parents=True)
    first.write_bytes(b"different")
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("unexpected program"))
    with ExitStack() as stack, pytest.raises(ValueError, match="unexpected ARM64 member"):
        arm.prepare_prism(tmp_path, stack)


@pytest.mark.parametrize(
    "group,expected", [("modelica", {"omc"}), ("storm", set()), ("prism", {"java", "prism"})]
)
def test_prepared_report_requires_each_program_once(group, expected, tmp_path):
    from scripts import check_storm

    out = tmp_path / "tests.xml"
    record = {
        "group": group,
        "source": "archives",
        "runtime_sha256": "b" * 64,
        "inputs": {
            "package": {"size": 1, "sha256": "a" * 64, "url": "https://example.org/test.deb"}
        },
        "programs": {name: {"version": "1", "sha256": "a" * 64} for name in expected},
    }
    identities = {"arm64": record}
    if group != "modelica":
        identities.update({k: check_storm.DEBIAN.evidence(k) for k in check_storm.BANNERS})

    def write_report(pairs):
        contents = "".join(
            f"<property name='{key}' value='{json.dumps(value)}'/>" for key, value in pairs
        )
        out.write_text(f"<testsuite><properties>{contents}</properties><testcase/></testsuite>")

    write_report(identities.items())
    assert check_linux.prepared_results(out, group) == identities
    write_report([*identities.items(), ("arm64", record)])
    with pytest.raises(ValueError, match="identity"):
        check_linux.prepared_results(out, group)
    write_report(identities.items())
    with pytest.raises(ValueError, match="identity"):
        check_linux.prepared_results(out, group, download=True)
    for key in identities:
        write_report({**identities, key: {}}.items())
        with pytest.raises(ValueError, match="identity"):
            check_linux.prepared_results(out, group)
    for name in expected:
        without = {key: value for key, value in record["programs"].items() if key != name}
        write_report({**identities, "arm64": {**record, "programs": without}}.items())
        with pytest.raises(ValueError, match="identity"):
            check_linux.prepared_results(out, group)


def test_reject_an_unrelated_loader_variable(monkeypatch):
    from scripts import prepare_arm64 as arm

    monkeypatch.setattr(arm.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(arm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(arm.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(
        arm.platform, "freedesktop_os_release", lambda: {"ID": "ubuntu", "VERSION_ID": "24.04"}
    )
    monkeypatch.setenv("LD_DEBUG", "libs")
    with pytest.raises(ValueError, match="loader"):
        arm.require_host()


@pytest.mark.parametrize(
    "group,prepare", [("storm", False), ("prism", False), ("modelica", True), ("tapaal", False)]
)
def test_pytest_console_can_import_explicit_plugins_before_collection(
    group, prepare, tmp_path, monkeypatch
):
    monkeypatch.setattr(check_linux.sys, "platform", "linux")
    monkeypatch.setattr(check_linux, "clean_head", lambda: "a" * 40)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    observed = {}

    def capture(out, name, *argv, **env):
        if name == group:
            assert argv[:2] == ("./run.sh", "test")
            assert ("-p" in argv) == (group != "tapaal")
            observed.update(env)
            (out / "tests.xml").write_text("<testsuite/>")
        return ""

    monkeypatch.setattr(check_linux, "run", capture)
    with pytest.raises(ValueError, match="no passing test"):
        check_linux.verify(tmp_path / "run", group, download=prepare)
    expected = {"PYTEST_ADDOPTS": ""}
    if group != "tapaal":
        expected["PYTHONPATH"] = str(ROOT)
    assert observed == expected
    assert "PYTHONPATH" not in os.environ
