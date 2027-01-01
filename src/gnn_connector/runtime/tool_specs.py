"""Built-in third-party tool specifications for gnn-connector.

Extracted verbatim from :mod:`gnn_connector.runtime.tools`, which re-exports
every specification under its original name.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from gnn_connector.runtime.tools import (
    EnvKind,
    LeaseProfile,
    ToolSpec,
    register,
)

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

