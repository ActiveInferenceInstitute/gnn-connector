# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Build a fresh Connector example in a separate Rodin installation and replay its proofs."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile

from gnn_connector import export, import_, validate_target
from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import Origin
from gnn_connector.connectors.eventb_machine import project_file
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact
from gnn_connector.runtime.lease import LeaseLimits, run_lease

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "scripts/rodin" / name for name in ("RodinCheck.java", "SupportTactics.java")]
PROJECTS = {"toggle": "Toggle", "vehicle": "VehicleExample"}
RODIN_BUILD = "3.10.0.202607010932-881664d81"
CORE_BUILD = "3.8.0.202607010932-881664d81"
BUNDLES = "org.eclipse.equinox.simpleconfigurator/bundles.info"
MANIFEST = """Manifest-Version: 1.0
Bundle-ManifestVersion: 2
Bundle-SymbolicName: connector;singleton:=true
Bundle-Version: 1.0.0
Require-Bundle: org.eclipse.core.resources,org.eclipse.core.runtime,
 org.eclipse.equinox.app,org.eventb.core,org.eventb.core.seqprover,
 org.rodinp.core,org.eclipse.osgi,org.eventb.core.ast

"""
PLUGIN = """<plugin>
  <extension point="org.eclipse.core.runtime.applications" id="check">
    <application><run class="connector.RodinCheck"/></application>
  </extension>
</plugin>"""


def example(case: str) -> tuple[Artifact, dict[str, set[str]]]:
    """Generate a project and enumerate the feasibility obligations expected from it."""
    if case == "toggle":
        spec = DiscreteModelSpec(
            states=["idle", "busy"],
            b=[[[0], [1]], [[1], [0]]],
            d=[0.5, 0.5],
            controllable=False,
        )
        graph = build_discrete_model(spec, Origin("eventb.machine"))
        expected = {"C0": set(), "M0": {"INITIALISATION/act1/FIS", "step/act1/FIS"}}
    else:
        model = import_("sysml.v2.text", ROOT / "examples/sysml/vehicle.sysml")
        if not model.outcome.succeeded or model.cir is None:
            raise ValueError("could not load the vehicle model")
        graph = model.cir
        events = ["Start", "Stop", "Accelerate", "Brake", "Release", "Fault_2", "Reset"]
        expected = {
            "C0": set(),
            "M0": {f"{event}/act1/FIS" for event in events},
            "M1": {f"{event}/act2/FIS" for event in events},
        }
    name = PROJECTS[case]
    result = export("eventb.machine", graph, params={"project": name})
    if not result.outcome.succeeded:
        raise ValueError("could not export the Event-B project")
    return result.artifact(name + ".zip"), expected


def _run(work: Path, executable: str, *args: str | Path) -> None:
    home = os.environ.get("JAVA_HOME")
    program = str(Path(home) / "bin" / executable) if home else shutil.which(executable)
    if not program:
        raise ValueError(f"missing {executable}, set JAVA_HOME to a JDK")
    lease = run_lease(
        [program, *map(str, args)],
        cwd=work,
        env={"HOME": str(work), "TMPDIR": str(work)},
        limits=LeaseLimits(cpu_seconds=120, memory_mb=768, wall_seconds=180, rlimit_as=False),
    )
    if not lease.ok or lease.truncated:
        raise ValueError(
            f"{executable} failed, timed out or truncated its output (exit {lease.exit_code})"
        )


def _build(work: Path, rodin: Path, project: Path, auto_only: bool) -> str:
    plugins = rodin / "plugins"
    launchers = list(plugins.glob("org.eclipse.equinox.launcher_*.jar"))
    if len(launchers) != 1 or not (rodin / "configuration" / BUNDLES).is_file():
        raise ValueError("expected a Rodin installation with plugins and configuration")
    classes = work / "classes"
    classes.mkdir()
    _run(
        work,
        "javac",
        "-J-XX:ActiveProcessorCount=1",
        "-J-Xmx384m",
        "-proc:none",
        "--release",
        "21",
        "-encoding",
        "UTF-8",
        "-classpath",
        plugins / "*",
        "-d",
        classes,
        *SOURCES,
    )
    # Register only in this run's temporary configuration. Do not install a plug-in.
    jar = work / "connector.jar"
    with ZipFile(jar, "w") as bundle:
        bundle.writestr("META-INF/MANIFEST.MF", MANIFEST)
        bundle.writestr("plugin.xml", PLUGIN)
        for path in classes.rglob("*.class"):
            bundle.write(path, path.relative_to(classes))
    config = work / "config"
    (config / BUNDLES).parent.mkdir(parents=True)
    shutil.copyfile(rodin / "configuration/config.ini", config / "config.ini")
    original = (rodin / "configuration" / BUNDLES).read_text(encoding="utf-8")
    (config / BUNDLES).write_text(
        original + f"\nconnector,1.0.0,{jar.as_uri()},4,false\n", encoding="utf-8"
    )
    _run(
        work,
        "java",
        "-XX:ActiveProcessorCount=1",
        "-XX:+UseSerialGC",
        "-XX:-UsePerfData",
        "-Xmx768m",
        "-Djava.awt.headless=true",
        f"-Duser.home={work}",
        f"-Djava.io.tmpdir={work}",
        f"-Dinput={project}",
        f"-DautoOnly={str(auto_only).lower()}",
        "-jar",
        launchers[0],
        "-nosplash",
        "-consoleLog",
        "-install",
        rodin,
        "-configuration",
        config,
        "-data",
        work / "workspace",
        "-application",
        "connector.check",
    )
    report = work / "rodin.tsv"
    if not report.is_file():
        raise ValueError("Rodin produced no obligation report")
    return report.read_text(encoding="utf-8")


def parse_report(text: str, expected: dict[str, set[str]]) -> dict[str, Any]:
    """Require the expected components, unique named obligations and complete proof records."""
    lines = text.splitlines()
    if not lines or lines[-1] != "end":
        raise ValueError("missing or incomplete Rodin report")
    tag, rodin, eventb, java = lines[0].split("\t")
    if tag != "runtime" or rodin != RODIN_BUILD or eventb != CORE_BUILD or not java:
        raise ValueError("expected Rodin 3.10.0 with Event-B core 3.8.0")
    components: dict[str, int] = {}
    problems = []
    proofs = {}
    for line in lines[1:-1]:
        match line.split("\t"):
            case ["problem", code] if code:
                problems.append(code)
            case ["component", source, generated, statuses] if source not in components:
                if generated != statuses:
                    raise ValueError(f"status count mismatch in {source}")
                components[source] = int(generated)
            case ["po", source, name, result, before, saved, replayed]:
                key = f"{source}/{name}"
                if (
                    source not in components
                    or name not in expected.get(source, set())
                    or key in proofs
                ):
                    raise ValueError(f"unexpected or repeated obligation {key}")
                if result == "discharged":
                    if saved != "1000" or replayed != saved or before not in {"0", "1000"}:
                        raise ValueError(f"unconfirmed proof for {key}")
                elif result == "open":
                    if saved != "0" or replayed != "-1":
                        raise ValueError(f"inconsistent open status for {key}")
                elif result != "failed":
                    raise ValueError(f"unknown status for {key}")
                proofs[key] = {
                    "status": result,
                    "initial_confidence": int(before),
                    "saved_confidence": int(saved),
                    "replay_confidence": int(replayed),
                }
            case _:
                raise ValueError("malformed Rodin report")
    if set(components) != set(expected) or not proofs:
        raise ValueError("missing components or empty proof obligation set")
    for source, count in components.items():
        actual = sum(k.startswith(source + "/") for k in proofs)
        if actual != count or (not problems and count != len(expected[source])):
            raise ValueError(f"incomplete obligation set in {source}")
    if problems and any(p["status"] != "failed" for p in proofs.values()):
        raise ValueError("proof results from an invalid project")
    counts = {
        k: sum(p["status"] == k for p in proofs.values()) for k in ("discharged", "open", "failed")
    }
    automatic = sum(
        p["status"] == "discharged" and p["initial_confidence"] == 1000 for p in proofs.values()
    )
    return {
        "rodin": rodin,
        "eventb": eventb,
        "java": java,
        "problems": problems,
        "generated": len(proofs),
        "by_default_prover": automatic,
        "by_support_tactics": counts["discharged"] - automatic,
        **counts,
        "obligations": proofs,
    }


def measure(rodin: Path, case: str, *, auto_only: bool = False) -> dict[str, Any]:
    artifact, expected = example(case)
    if validate_target("eventb.machine", artifact).outcome is not Outcome.OK:
        raise ValueError("the exported project did not pass structural validation")
    name = PROJECTS[case]
    files = [".project", "C0.buc", "M0.bum"]
    if case == "vehicle":
        files.append("M1.bum")
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        project = work / name
        project.mkdir()
        # Only unpack the source files of this example. Never import saved proofs,
        # builder customisations or a workspace supplied by the caller.
        with ZipFile(io.BytesIO(artifact.data)) as bundle:
            if sorted(bundle.namelist()) != sorted(f"{name}/{f}" for f in files):
                raise ValueError("unexpected project members")
            inputs = {f: bundle.read(f"{name}/{f}") for f in files}
        if inputs[".project"] != project_file(name).encode():
            raise ValueError("unexpected project description")
        for filename, data in inputs.items():
            (project / filename).write_bytes(data)
        report = _build(work, rodin.resolve(), project, auto_only)
        if any((project / f).read_bytes() != data for f, data in inputs.items()):
            raise ValueError("Rodin changed a project source file")
    result = parse_report(report, expected)
    if auto_only and result["by_support_tactics"]:
        raise ValueError("unexpected discharge after the default prover")
    plugins = rodin / "plugins"
    engines = [
        plugins / f"org.rodinp.platform_{RODIN_BUILD}.jar",
        plugins / f"org.eventb.core_{CORE_BUILD}.jar",
        plugins / f"org.eventb.core.seqprover_{CORE_BUILD}.jar",
    ]
    return {
        "case": case,
        "project_hash": artifact.hash,
        "auto_only": auto_only,
        "helper_hashes": {path.name: file_hash(path) for path in [Path(__file__), *SOURCES]},
        "engine_hashes": {path.name: file_hash(path) for path in engines},
        **result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rodin",
        type=Path,
        default=os.getenv("GNN_CONNECTOR_RODIN"),
        help="Rodin directory containing plugins and configuration",
    )
    parser.add_argument("--case", choices=PROJECTS, default="toggle")
    parser.add_argument("--auto-only", action="store_true", help="omit the finite support tactics")
    args = parser.parse_args()
    if args.rodin is None:
        parser.error("set GNN_CONNECTOR_RODIN or pass --rodin")
    try:
        report = measure(args.rodin, args.case, auto_only=args.auto_only)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Rodin check failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["discharged"] == report["generated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
