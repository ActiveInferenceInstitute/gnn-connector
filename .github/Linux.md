<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verify Connector on Linux

Use a clean Git checkout of the commit under review. The checkout includes
the verification scripts and tests that the release archives omit. The
[local merge checks](../AGENTS.md#qualify-a-change-locally) remain the default.

## Check source and both Python packages

Run the following in Bash from the checkout root with Git, GNU coreutils and
[uv](https://docs.astral.sh/uv/) 0.13.15, the exact release the gate requires.
`uv.toml` admits the wider install and lock compatibility floor `>=0.13.6,<0.15`.
The first setup needs access to
public Python distributions, package indexes and GitHub. Start without any
optional tool overrides. Use separate project environments so each run uses
its selected Python. The [default GNN reader](GNN.md) stays on Python 3.14.

```bash
set -euo pipefail
git rev-parse HEAD
work=$(mktemp -d)
printf 'Keep the evidence in %s\n' "$work"
unset GNN_CONNECTOR_GNN_PYTHON
export UV_MANAGED_PYTHON=1 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1
export UV_CONCURRENT_DOWNLOADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv python install 3.12.16 3.13.18 3.14.11
for version in 3.14.11 3.13.18 3.12.16; do
  export UV_PYTHON="$version" UV_PROJECT_ENVIRONMENT="$work/env-$version"
  ./run.sh setup
  if [[ "$version" == 3.14.11 ]]; then ./run.sh gnn-env; fi
  uv run --frozen python scripts/check_linux.py "$work/$version"
  (cd "$work/$version" && sha256sum --strict --check SHA256SUMS)
done
```

The [verifier](../scripts/check_linux.py) checks the reader's interpreter,
version and Git commit against the [pin](gnn-pin.json), runs `./run.sh gnn`,
`./run.sh all` and `./run.sh gallery --gnn`, and creates three artifacts.

| Artifact | Check |
| --- | --- |
| `source.tar` | Git exports the exact commit using [the archive rules](../.gitattributes). A wheel built directly from this download must match the wheel built through the sdist byte for byte. |
| `gnn_connector-*.tar.gz` | [uv build](https://docs.astral.sh/uv/concepts/projects/build/#using-uv-build) creates the source distribution. A fresh installation exercises the MCP extra. |
| `gnn_connector-*.whl` | uv builds the wheel from the sdist. A second empty environment exercises the base installation and packaged schemas. |

The [distribution check](../scripts/check_distribution.py) compares schemas
with `spec/`, checks required files, and runs both installations outside the
checkout with GNN disabled. Each must report the expected version, achieve L1
on a DOT round trip and reproduce a recorded workflow. The verifier exports
runtime constraints for these installs from `uv.lock`. The reader installs
its own locked `gnn-reader` group with hash checks. Isolated build requirements
resolve separately. Keep the actual interpreter and tool versions with the
results. Both builds use the commit timestamp for `SOURCE_DATE_EPOCH`.

Each run requires a new output directory outside the checkout. Keep
`context.json`, `commands.jsonl`, `tests.xml`, `results.json`, the logs and
`SHA256SUMS` together. Logs and test reports can contain local paths. To
verify a copy, use an independently retained checksum list and run
`sha256sum --strict --check /path/to/SHA256SUMS` inside the copied directory.
Inspect the package hashes in `distribution.log` alongside the manifest.
Test durations, paths and logs can differ across machines. Checksums alone
do not establish who produced a build.

## Check native tools separately

The gallery runs native file conversions and checks exported structures.
First check replay without a reader, compiler or model checker. The
[Modelica control](../tests/contract/test_local_inputs.py) passes a handwritten
dump through output collection and the importer. Run `./run.sh modelica --replay`
to repeat the Tank import with the [recorded compiler output](../tests/fixtures/modelica/runs.json).
The replay checks the generated script, source, sampled dynamics and losses.
[TAPAAL](../tests/contract/test_tapaal.py)
replays the recorded calls and checks the input hashes. The
[Storm controls](../tests/contract/test_storm.py) replay the measured
Storm and Storm-POMDP calls against exact model and query bytes. A separate
closed-form control checks the three-state example.

```bash
GNN_CONNECTOR_GNN_PYTHON=none ./run.sh test -m 'not live' -k 'modelica or tapaal or storm' \
  tests/contract/test_local_inputs.py tests/contract/test_modelica.py \
  tests/contract/test_tapaal.py tests/contract/test_storm.py
```

An external engine needs its own opt-in test. After setup, run each applicable
command separately with a verified local installation and a new output path.
Keep each tool's version and executable checksum with the results. The
following examples use the shell variables above.

```bash
GNN_CONNECTOR_MODELICA=/usr/bin/omc \
  uv run --frozen python scripts/check_linux.py --native modelica "$work/modelica"
GNN_CONNECTOR_TAPAAL=/absolute/path/to/verifytapn64 \
  uv run --frozen python scripts/check_linux.py --native tapaal "$work/tapaal"
export GNN_CONNECTOR_STORM=/usr/bin/storm GNN_CONNECTOR_STORM_POMDP=/usr/bin/storm-pomdp
uv run --frozen python scripts/check_linux.py --native storm "$work/storm"
GNN_CONNECTOR_PRISM=/absolute/path/to/prism/bin/prism \
  uv run --frozen python scripts/check_linux.py --native prism "$work/prism"
```

- [OpenModelica](../docs/first_use.md#verify-the-openmodelica-example) uses
  the Ubuntu 24.04 ARM64 pin. Check the four original packages with
  `./run.sh modelica --packages DIR` first. The live tests run the same Tank
  linearization and invalid-source control as `./run.sh modelica --live`,
  compare the new Tank capture with the recorded call and check that two
  models with different output offsets give the same linearization.
- [VerifyTAPN](../docs/first_use.md#evaluate-tapaal-deadlines) uses the pinned
  Linux x86-64 binary. The live test compares a fresh capture with the recorded
  queries. Run `./run.sh test tests/contract/test_tapaal.py -m 'not live'`
  for replay without the executable.
- For [Storm 2.0.0](../docs/connectors/README.md#check-a-model-with-storm),
  set `GNN_CONNECTOR_STORM` and use `--native storm`. Belief exploration
  additionally needs `GNN_CONNECTOR_STORM_POMDP`. Use `--native prism` with
  both Storm variables and `GNN_CONNECTOR_PRISM` pointing to PRISM 4.12 for
  the cross-engine comparisons.

Both `--native storm` and `--native prism` load the
[Storm release checks](../scripts/check_storm.py). On Linux these check the
Debian 12 ARM64 executables from the archive below. Use absolute paths.
Each selected Storm executable must match its own SHA-256 and version probe
before the tests run. The program identities appear in `tests.xml`.
Omitting or disabling `GNN_CONNECTOR_STORM_POMDP` skips the belief cases.
Verify PRISM separately. For other Storm builds, use the ordinary
[live controls](../docs/connectors/README.md#check-a-model-with-storm).

For the ARM64 [Storm](https://github.com/stormchecker/storm/releases/tag/2.0.0)
and [PRISM](https://github.com/prismmodelchecker/prism/releases/tag/v4.12)
downloads below, run this in the download directory before installation.
These checksums identify the original archives. Follow the upstream
instructions for runtime libraries and Java.

```bash
sha256sum --strict --check <<'SUMS'
eccee84f5c69140dc36dd01b5bba09f6ed58368e3ba8bb469dd0e6833fda1d3d  storm-2.0.0-debian12-arm64.deb
5aec52161a70068388037c6386fff246397bde7d9a8f7a97c6e130a05cc9d4fe  prism-4.12-linux64-arm.tar.gz
SUMS
```

The verifier selects `<tool> and live`, excluding `prism` from the Storm-only
group. Each group requires at least one passing test.
Inspect each skipped case in `tests.xml` before describing coverage. A missing
tool can produce a normal skip in the full suite. An all-skipped native run
fails verification.

### Prepare VerifyTAPN on Linux x86-64

Start from a clean checkout on Ubuntu 24.04 x86-64 with uv 0.13.15 and
Python 3.14.11. The [preparation script](../scripts/prepare_verifytapn.py)
checks the [pinned TAPAAL 4.0.4 ZIP](../src/gnn_connector/data/tools/tapaal-pin.json)
before opening it. It reads only the named VerifyTAPN 1.3.3 member, verifies
its SHA-256 before writing it and refuses to replace an existing file.
Use a private temporary directory outside the checkout. No GNN setup is required.

```bash
set -euo pipefail
work=$(mktemp -d)
export UV_PYTHON=3.14.11 GNN_CONNECTOR_GNN_PYTHON=none
./run.sh setup
uv run --frozen python scripts/prepare_verifytapn.py --archive /path/to/tapaal-4.0.4-linux64.zip \
  "$work/verifytapn64"
GNN_CONNECTOR_TAPAAL="$work/verifytapn64" \
  uv run --frozen python scripts/check_linux.py --native tapaal "$work/evidence"
(cd "$work/evidence" && sha256sum --strict --check SHA256SUMS)
```

To fetch the pinned archive with curl, replace `--archive /path/to/tapaal-4.0.4-linux64.zip`
with `--download`. Keep both printed hashes with the evidence. The live test
checks the executable again and compares actual query results with replay.

### Prepare an ARM64 group from pinned packages

Use a clean Ubuntu 24.04 ARM64 checkout as an ordinary user. Install Git,
Bash, GNU coreutils, awk, dpkg-deb and uv 0.13.15 first. Use curl for
downloads. OpenModelica also needs a working C/C++ toolchain, Clang, Make,
CMake, zip and unzip. These checks use the host system libraries. Record
the OS and compiler versions when comparing machines.

Select one group. The [preparation helper](../scripts/prepare_arm64.py)
checks the length and SHA-256 of every selected archive before unpacking
anything in a private temporary directory. It never runs a package
installation script or writes to system directories.

| Group | Verified inputs | What runs |
| --- | --- | --- |
| `modelica` | Four [OpenModelica packages](modelica-pin.json) and five Noble runtime packages | The compiler and five installed files must match the pin before the Tank and Offset controls run. |
| `storm` | [Storm 2.0.0](../scripts/check_storm.py) and ten Noble runtime packages | Both Storm programs get the two staged library directories on their own calls. Their executable hashes and version probes remain mandatory. |
| `prism` | The Storm group plus [PRISM 4.12](https://github.com/prismmodelchecker/prism/releases/tag/v4.12) and [Temurin 21.0.13.1+2](https://github.com/adoptium/temurin21-binaries/releases/tag/jdk-21.0.13.1%2B2) | The launcher may change only its installation directory. Java and PRISM must report their expected versions before the comparisons. |

Start in a fresh shell with no engine or dynamic loader overrides. Use an
empty output path for each run. The following example selects Storm.

```bash
set -euo pipefail
export UV_PYTHON=3.14.11 UV_MANAGED_PYTHON=1 GNN_CONNECTOR_GNN_PYTHON=none
export UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_DOWNLOADS=1
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv python install "$UV_PYTHON"
./run.sh setup
group=storm
work=$(mktemp -d)
UV_OFFLINE=1 uv run --frozen python scripts/check_linux.py --native "$group" --download "$work/results"
(cd "$work/results" && sha256sum --strict --check SHA256SUMS)
```

Here `UV_OFFLINE=1` keeps uv offline after setup. The explicit `--download`
still uses curl for the selected native inputs. To prepare for a disconnected
machine, first save those inputs on a connected machine with the same checkout
and project environment. Keep each file under its original name.

```bash
uv run --frozen python - "$group" "$work/archives" > "$work/archives.sha256" <<'PY'
import sys
from pathlib import Path
from scripts.prepare_arm64 import acquire, packages

folder = Path(sys.argv[2])
folder.mkdir(mode=0o700)
for item in packages(sys.argv[1]).values():
    acquire(item, folder / item.filename, None)
    print(item.sha256, item.filename, sep="  ")
PY
(cd "$work/archives" && sha256sum --strict --check ../archives.sha256)
```

Copy the directory to the offline machine. Retain the checksum list
separately. Provision the checkout and Python environment there in advance.
Set `group` as above and `archives` to the copied directory. This form checks
the packages against the checkout pins without fetching anything. For
OpenModelica it also calls the package check used by
`./run.sh modelica --packages DIR`.

```bash
work=$(mktemp -d)
export UV_OFFLINE=1 UV_PYTHON=3.14.11 GNN_CONNECTOR_GNN_PYTHON=none
uv run --frozen python scripts/check_linux.py --native "$group" --archives "$archives" "$work/results"
(cd "$work/results" && sha256sum --strict --check SHA256SUMS)
```

Inspect `tests.xml` and `native.json`. These prepared groups fail on any
skipped case. The report includes input origins and hashes, observed program
identities and a digest of the temporary installation. PRISM embeds its
temporary directory in the launcher, so installed hashes can vary by run.
Keep the original archive checksums for comparison.

To audit the [additional package pins](../scripts/linux_arm64.json), verify
the Noble and Noble Updates `InRelease` signatures with the Ubuntu archive
keyring. Match the ARM64 `Packages.xz` hashes for main and universe and the
filename, size and SHA-256 entries for the chosen packages in the
[Ubuntu ports archive](https://ports.ubuntu.com/ubuntu-ports/). Follow the
[OpenModelica provenance check](../docs/first_use.md#verify-the-openmodelica-example)
and compare the two model checker archives with their upstream release
digests. Check the [Temurin signature](https://adoptium.net/installation/gpg-verification/)
before accepting a new Java archive. Stop if a pinned file is unavailable or
differs. Use a previously verified copy of the same bytes for offline replay.

The native groups exercise specific adapters. To verify the measurements and
illustrations in the [manuscript](../docs/manuscript/README.md) independently,
run `./run.sh paper-evidence` from the provisioned checkout. This is already
part of `./run.sh all`. It checks retained evidence without rewriting it.

## Optional manual mirror

The [Linux workflow](workflows/linux.yml) accepts only a manual dispatch on
`main`. It checks the selected commit on Ubuntu 24.04 ARM64, one Python version
at a time, using the same commands. It reads repository contents, disables
credential persistence and dependency caching, and prints the checksums to
the run log. It does not install optional native engines, publish artifacts
or replace the local gate. Record hosted results only for jobs that ran.

The separate [VerifyTAPN workflow](workflows/linux-native.yml) runs only on a
manual dispatch on `main` with `run_tapaal` explicitly enabled. It uses the
x86-64 procedure above with `--download`, reads repository contents and
prints the checksums. It uploads no binaries or evidence.

The [ARM64 workflow](workflows/linux-arm64.yml) also requires a manual
dispatch on `main`. Choose `modelica`, `storm` or `prism`. The default
`none` starts no job. Each selection runs the corresponding prepared check
with `--download`, reads repository contents and prints the identities and
checksums. It uploads no artifacts and leaves the local gate unchanged.
