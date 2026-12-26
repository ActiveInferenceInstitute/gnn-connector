<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Working on GNN Connector

Use the public [gnn-connector repository](https://github.com/ActiveInferenceInstitute/gnn-connector).
The [run.sh](run.sh) script defines the checks. Run them from the repository root
in Bash with Git and [uv](https://docs.astral.sh/uv/). The checks require exact
uv 0.13.15; [uv.toml](uv.toml) declares the wider install and lock compatibility
floor `>=0.13.6,<0.15`. Connector supports Python 3.12–3.14. The separate GNN
reader uses Python 3.14. The first setup needs access to the package sources and
GitHub.

## Qualify a change locally

Use the local checks as the default merge gate. Run them on the exact
proposed commit and retain its SHA, the Python and uv versions, and the
results with the review. Start in a directory without an existing
`gnn-connector` checkout when qualifying from a fresh clone.

```sh
git clone https://github.com/ActiveInferenceInstitute/gnn-connector.git
cd gnn-connector
./run.sh setup
./run.sh gnn-env
./run.sh gnn
./run.sh all
```

`setup` runs `uv sync --frozen` for the project and its development tools.
The checks use `uv run --frozen`. Keep [uv.lock](uv.lock) in sync with
intentional dependency changes. Native conversions work without GNN.
Provision the reader before the full test run so the retained evidence
test can exercise the pinned installation.

`./run.sh all` runs lint, types, test, api-docs and paper-evidence. The full
test suite includes the manifest test. On a provisioned checkout, recheck
the pinned reader with `./run.sh gnn` before running `./run.sh all`.
Follow the development setup above when the lock or reader pin changes.

For [Linux verification](.github/Linux.md), use a clean checkout to check
each supported Python, install the wheel and sdist separately, and retain
checksums. Optional live tool checks have their own selectors. Local
qualification works without GitHub Actions.

| Command | What to check |
| --- | --- |
| `./run.sh lint` | Ruff diagnostics and formatting in `src`, `tests` and `scripts`. |
| `./run.sh types` | mypy with the [project settings](pyproject.toml). |
| `./run.sh manifests` | Connector IDs, YAML filenames and catalog entries agree. |
| `./run.sh modelica --packages DIR` or `./run.sh modelica --live` | Optional [OpenModelica checks](docs/first_use.md#verify-the-openmodelica-example) for four local packages or a pinned Tank linearization and invalid-source control. |
| `./run.sh test` | Pytest with resource warnings treated as errors. Bare `./run.sh` also runs tests. Pass selectors such as `./run.sh test -k manifest`; selector runs keep coverage reporting but disable the 50.55% floor. |
| `./run.sh tool-env <name>` | Build or reuse one pinned tool environment from its `.github/<name>-pin.json` pin. |
| `./run.sh test-tools` | Run the pytest markers for the pinned tool environments. |
| `./run.sh test-bpl` | Run the tests for the pinned BPL compiler (`.bpl-venv/bin/bplc`). |
| `./run.sh gallery [--gnn]` | Replay the [native cases and structural checks](docs/first_use.md#replay-the-connector-gallery). Add `--gnn` to require the pinned reader and compare the bandit transitions in JANI. |
| `./run.sh api-docs` | Public signatures and docstrings agree with [docs/api.md](docs/api.md). |
| `./run.sh paper-evidence` | Conversion measurements and the five manuscript illustrations agree with the checked inputs. |
| `./run.sh help` | List available commands. |

## Use the recorded reader

[.github/gnn-pin.json](.github/gnn-pin.json) is the source of the default
GNN repository, tag, commit and model list. `./run.sh gnn-env` provisions
`.gnn-venv` with the validation dependencies and installs that exact Git
commit. Never substitute a floating branch or an unpinned package install.
Keep GNN in its own process and environment.

`./run.sh gnn` (also `./run.sh test-gnn`) checks reader identity. The
default profile verifies the importer pointer, type checks the model and
runs the bandit calculation. An explicit `GNN_CONNECTOR_GNN_PYTHON`
takes priority over the project reader. Unset it to select the fresh
`.gnn-venv`. The [reader guide](.github/GNN.md) describes separately
qualified calendar revisions and their export checks.

## Verify a round trip across interfaces

Start with `./run.sh test tests/contract/test_public_examples.py`. The
[DOT and GraphML fixtures](tests/contract/test_public_examples.py) both
pass structural comparison. DOT records attribute loss on import and
GraphML has empty loss lists. Preserve both cases when changing projections.

Use the [Python example](README.md#try-a-structural-round-trip) to inspect
`data["stages"]` and compare the achieved level and differences with the
[CLI](src/gnn_connector/interfaces/cli.py) and
[MCP](src/gnn_connector/interfaces/mcp_server.py) summaries. Both adapters
omit the stage list. Document stage details against the Python result.

## Keep changes in the owning files

- [src/gnn_connector](src/gnn_connector/) contains the package, connector
  implementations and [manifests](src/gnn_connector/data/manifests/).
  Keep each manifest aligned with the [catalog](docs/connectors/README.md).
- [spec](spec/) is the schema source. The wheel build copies these files into
  `gnn_connector/_schemas`. Edit the originals.
- [tests](tests/) separates executable contracts from corpus fixtures.
  Check stage losses as well as the final fidelity comparison.
- [examples](examples/) contains the model and format examples. Keep the
  pinned model list aligned when changing a GNN example.
- [scripts](scripts/) owns measurement, generation and distribution checks.
  [docs](docs/README.md) contains guides and the [manuscript](docs/manuscript/README.md).
  For deliberate changes use `./run.sh api-docs --write` or
  `./run.sh paper-evidence --write` as appropriate. Inspect the generated
  diff and rerun the checks without `--write`.

## Protect the public tree

Keep private and unpublished material, local run summaries containing machine
paths, credentials and unreviewed third-party inputs out of this repository.
Follow the [security policy](SECURITY.md). Preserve SPDX headers,
[REUSE.toml](REUSE.toml), [LICENSES](LICENSES/) and [NOTICE](NOTICE).
Original software uses [Apache-2.0](LICENSE). The manuscript and specified
guides use CC BY 4.0. Third-party components retain their own terms.
Review [Git archive rules](.gitattributes) and the package inclusion lists
in [pyproject.toml](pyproject.toml) before adding distribution files.

## Read the Institute readiness results

Connector is an installable package for model interchange. An adapter check demonstrates the input and output it exercised. Qualify the separate pinned GNN reader independently.

The [readiness manifest](.aii/readiness.json) declares the Python library
tier because the package does not operate a persistent HTTP service.
Its baseline identifies the default commit examined before adoption.
Keep the local commands above as the project checks. Record the candidate
commit, interpreter, command, exit status, executed tests and skips together.
A missing hosted check stays missing in the Institute report. The manifest
grants no waivers and publishes no status.
