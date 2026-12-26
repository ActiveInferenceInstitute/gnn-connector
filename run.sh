#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# The gate is qualified on one uv release. `required-version` in uv.toml is the
# wider install compatibility floor (>=0.13.6,<0.15); this is the version the
# gate actually tests. Keep it in sync with the CI setup-uv pin.
#
# The uv precondition exits with a distinct code so an operator can tell the
# failures apart: 127 (no uv on PATH), 3 (`uv --version` failed or printed no
# version; its output is shown), 2 (a different version was found).
UV_GATE_VERSION="0.13.15"
# Pytest markers for the pinned tool environments built by `tool-env`.
TOOL_TEST_MARKERS="tla or z3 or cvc5 or lean or coq or sarsop or pddl or alloy or smv or promela or maude or mcrl2 or sbml or sbol or sedml or cellml or spm or pgmpy or arviz or nwb or fmi or rdf or cwl or gymnasium or pettingzoo or opentrons or pylabrobot or rddl or prismgames or bngl"

check_uv_version() {
    local uv_path have probe status
    if ! uv_path="$(command -v uv 2>/dev/null)"; then
        echo "gate requires uv ${UV_GATE_VERSION}, found none on PATH" >&2
        echo "install it from https://docs.astral.sh/uv/ and retry" >&2
        exit 127
    fi
    # Probe outside `set -e` so a failing `uv --version` is reported, rather
    # than aborting silently or looking like a missing binary.
    if probe="$(uv --version 2>&1)"; then
        status=0
    else
        status=$?
    fi
    if [ "$status" -ne 0 ]; then
        echo "gate requires uv ${UV_GATE_VERSION}: '${uv_path} --version' failed with exit ${status}" >&2
        echo "probe output: ${probe:-<empty>}" >&2
        exit 3
    fi
    have="$(printf '%s\n' "$probe" | awk '{print $2}')"
    if [ -z "$have" ]; then
        echo "gate requires uv ${UV_GATE_VERSION}: could not read a version from '${uv_path} --version'" >&2
        echo "probe output: ${probe:-<empty>}" >&2
        exit 3
    fi
    if [ "$have" != "$UV_GATE_VERSION" ]; then
        echo "gate requires uv ${UV_GATE_VERSION}, found ${have} — run \`uv self update --version ${UV_GATE_VERSION}\` or use the pinned toolchain (e.g. \`uv tool run --from uv==${UV_GATE_VERSION} uv run ...\`)" >&2
        echo "the compatibility floor is declared by required-version; this gate tests ${UV_GATE_VERSION}" >&2
        exit 2
    fi
}

check_uv_version

run_uv() { uv run --frozen "$@"; }

command="${1:-test}"
if (($#)); then shift; fi
case "$command" in
  setup) uv sync --frozen ;;
  lint)
    run_uv ruff check src tests scripts
    run_uv ruff format --check src tests scripts
    ;;
  types) run_uv mypy ;;
  manifests) run_uv pytest -q tests/contract/test_public_examples.py -k manifest ;;
  # Bare `test` measures the full suite and enforces [tool.coverage.report]
  # fail_under. Selector-bearing runs inspect a subset, so keep coverage
  # reporting but disable the floor for them.
  test)
    coverage_args=(--cov=gnn_connector --cov-report=term-missing)
    if (($#)); then
      coverage_args+=(--cov-fail-under=0)
    fi
    run_uv pytest -q -W error::ResourceWarning "${coverage_args[@]}" "$@"
    ;;
  tool-env)
    if (($# != 1)); then
      echo "Usage: ./run.sh tool-env <name>" >&2
      exit 2
    fi
    run_uv python -c 'import json, sys
from gnn_connector.runtime import tools
try:
    built = tools.build(sys.argv[1])
except (KeyError, tools.BuildError) as error:
    raise SystemExit(f"tool-env: {error}") from None
print(json.dumps(built, indent=2, sort_keys=True))' "$1"
    ;;
  test-tools) ./run.sh test -m "$TOOL_TEST_MARKERS" "$@" ;;
  test-bpl) ./run.sh test -m bpl "$@" ;;
  api-docs) run_uv python scripts/api_reference.py "$@" ;;
  gallery) run_uv python scripts/connector_gallery.py "$@" ;;
  modelica) run_uv python scripts/check_modelica.py "$@" ;;
  paper-evidence)
    run_uv python scripts/manuscript_evidence.py "$@"
    run_uv python scripts/manuscript_atlas.py "$@"
    ;;
  gnn-env)
    revision=$(run_uv python -c 'import json; print(json.load(open(".github/gnn-pin.json"))["commit"])')
    if [[ ! -x .gnn-venv/bin/python ]]; then
      uv venv --python 3.14 .gnn-venv
    fi
    uv export --frozen --only-group gnn-reader --no-header |
      uv pip install --python .gnn-venv/bin/python --require-hashes -r -
    uv pip install --python .gnn-venv/bin/python --no-deps \
      "git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@$revision"
    ;;
  gnn|test-gnn) run_uv python scripts/check_gnn_reader.py ;;
  all)
    ./run.sh lint
    ./run.sh types
    ./run.sh test
    ./run.sh api-docs
    ./run.sh paper-evidence
    ;;
  -h|--help|help)
    echo "Usage: ./run.sh {setup|lint|types|manifests|test|tool-env <name>|test-tools|test-bpl|gallery|modelica|api-docs|paper-evidence|gnn-env|gnn|test-gnn|all}"
    ;;
  *) echo "Unknown check: $command" >&2; exit 2 ;;
esac
