<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verify Connector on Linux

Use a clean Git checkout of the commit under review. The checkout includes
the verification scripts and tests that the release archives omit. The
[local merge checks](../AGENTS.md#qualify-a-change-locally) remain the default.

## Check source and both Python packages

Run the following in Bash from the checkout root with Git, GNU coreutils and
[uv](https://docs.astral.sh/uv/) 0.13.15. The first setup needs access to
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
| `source.tar` | Git exports the exact commit using [the archive rules](../.gitattributes). The source-archive contract runs in `all`. |
| `gnn_connector-*.tar.gz` | [uv build](https://docs.astral.sh/uv/concepts/projects/build/#using-uv-build) creates the source distribution. A fresh installation exercises the MCP extra. |
| `gnn_connector-*.whl` | uv builds the wheel from the sdist. A second empty environment exercises the base installation and packaged schemas. |

The [distribution check](../scripts/check_distribution.py) compares schemas
with `spec/`, checks required files, and runs both installations outside the
checkout with GNN disabled. Each must report the expected version, achieve L1
on a DOT round trip and reproduce a recorded workflow. The verifier exports
runtime constraints for these installs from `uv.lock`. The reader's validation
dependencies and isolated build requirements resolve separately. Keep the
actual interpreter and tool versions with the results.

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
An external engine needs its own opt-in test. After setup, run each applicable
command separately with a verified local installation and a new output path.
The following examples use the shell variables above.

```bash
GNN_CONNECTOR_MODELICA=/usr/bin/omc \
  uv run --frozen python scripts/check_linux.py --native modelica "$work/modelica"
GNN_CONNECTOR_TAPAAL=/absolute/path/to/verifytapn64 \
  uv run --frozen python scripts/check_linux.py --native tapaal "$work/tapaal"
```

- [OpenModelica](../docs/first_use.md#verify-the-openmodelica-example) uses
  the Ubuntu 24.04 ARM64 pin. Check the four original packages with
  `./run.sh modelica --packages DIR` first. The live test runs the same Tank
  linearization and invalid-source control as `./run.sh modelica --live`.
- [VerifyTAPN](../docs/first_use.md#evaluate-tapaal-deadlines) uses the pinned
  Linux x86-64 binary. The live test compares a fresh capture with the recorded
  queries. Run `./run.sh test tests/contract/test_tapaal.py -m 'not live'`
  for replay without the executable.
- For [Storm](../tests/contract/test_storm.py), set `GNN_CONNECTOR_STORM` and
  use `--native storm`. Belief exploration additionally needs
  `GNN_CONNECTOR_STORM_POMDP`. Use `--native prism` with
  `GNN_CONNECTOR_PRISM` and Storm for the cross-engine comparisons.

The verifier selects `<tool> and live` and requires at least one passing test.
Inspect each skipped case in `tests.xml` before describing coverage. A missing
tool can produce a normal skip in the full suite. An all-skipped native run
fails verification.

## Optional manual mirror

The [Linux workflow](workflows/linux.yml) accepts only a manual dispatch on
`main`. It checks the selected commit on Ubuntu 24.04 ARM64, one Python version
at a time, using the same commands. It reads repository contents, disables
credential persistence and dependency caching, and prints the checksums to
the run log. It does not install optional native engines, publish artifacts
or replace the local gate. Record hosted results only for jobs that ran.
