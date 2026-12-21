<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verify the GNN reader

The default reader is the public Generalized Notation Notation v6.0.0 release at commit `574a43ed25670d52e1e6c0a8418ab25cb2f47041`. The [reader pin](gnn-pin.json) in `.github/gnn-pin.json` identifies that revision and the [two-action bandit model](../examples/models/two_armed_bandit.gnn.md). GNN runs in a separate Python process. The Connector package can run native file conversions by itself.

From the repository root, install the pinned parser and its required validation dependencies into `.gnn-venv`. Then run the GNN importer and type checker against the model.

```sh
./run.sh setup
./run.sh gnn-env
./run.sh gnn
```

The local check reads the installed Git commit before running `python -m gnn.importers check --repo . --require-pointer` in the parser environment. A warning or a missing specification fails the type check. Set `GNN_CONNECTOR_GNN_PYTHON` to an existing interpreter to select it explicitly.

The default v6.0.0 check also runs the [eight-trial bandit calculation](../docs/bandit.md)
on the extracted matrices. The two optional checks below have different scopes.
Use the default reader for the local qualification suite and retained runs.

## Bind retained run evidence to a Connector run

From the Connector checkout, run the setup commands above. Pass a retained
GNN run directory and its run ID when you want Connector to verify the run
and bind its evidence to the conversion attestations.

```sh
uv run --frozen gnn-connector run examples/models/two_armed_bandit.gnn.md --connectors jsonld.cir \
  --out-root out --gnn-run-dir "$GNN_RUN_DIR" --gnn-run-id "$GNN_RUN_ID"
uv run --frozen gnn-connector reproduce "out/$CONNECTOR_RUN_ID"
```

Set `GNN_RUN_DIR` and `GNN_RUN_ID` to the path and ID of an existing GNN
run with a terminal summary and a run manifest. Use the Connector run ID
from the first command for `CONNECTOR_RUN_ID`. The pinned reader checks
the retained summary and trace without executing the GNN pipeline. The
`gnn_run` field in each Connector attestation records the reader identity,
schema IDs, and evidence digests. A standalone `--gnn-run-id` still works
as a run label.

Connector stores the evidence directory in the local `summary.json` so it
can check the same files again during reproduction. Use the attestation
records when sharing the binding. The summary contains machine-local
paths. Missing, invalid, or changed evidence causes reproduction to fail.

## Reproduce the additional calendar profile

The `core-2026-12-12` profile is tested against the accepted [calendar-version Core revision](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/commit/2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5). The following commands install only the dependencies needed for the model reader and run the six measured exports.

```sh
uv venv --python 3.14 .calendar-reader
uv pip install --python .calendar-reader/bin/python defusedxml pyyaml psutil numpy jsonschema scipy networkx
uv pip install --python .calendar-reader/bin/python --no-deps \
  'git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5'
GNN_CONNECTOR_GNN_PYTHON="$PWD/.calendar-reader/bin/python" ./run.sh gnn
```

The command verifies the installed version, source commit and model-record contract.
It compares the six exports and reported loss codes with the
[calendar measurements](../docs/manuscript/calendar-reader-main.json).
The [earlier reader](../docs/manuscript/calendar-reader.json) has a separate
reference record. Use a Git-based installation to retain the required commit identity.

Connector `2026.12.12` produced the recorded Markdown. The check binds the
raw Markdown digests to the measured Connector versions `2026.12.12` and
`2026.12.16`. It independently verifies the current version and graph ID
in the emitted line, then computes the historical digest with just the
producer version restored in memory. It prints both hashes. All other
artifact digests must match directly.
This profile measures first exports. Reattaching a sidecar records its
origin in the graph, which can change a later sidecar's digest.

The profile also qualifies Core commit `65363ceda82a1ee5e048e307bef96078de625829`, which reports package version `2026.12.12`. Substitute that exact commit in the install command to reproduce its [six measured exports](../docs/manuscript/calendar-reader-dec15.json). The retained-run verification and default bandit calculation continue to use the v6.0.0 reader pin.

Use the same procedure for the [sensing revision](../docs/manuscript/calendar-reader-sensing.json) at `7a50479c0f899f95022b224432092f01a789c354`. The [matrix revision](../docs/manuscript/calendar-reader-matrix.json) at `736e74491ccecaa41101e4b117582be36122f09c` uses the same test. The six exports are measured separately for each revision.

## Check the first export through reimport

The optional `core-2026-12-16-formats` profile covers `gnn.model` and
`gnn.format` only. It requires version `2026.12.16` from
[this exact Core commit](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/commit/6a271c7e7c0554b77aea8deba30a9a62c203170e)
and an explicit interpreter. From a Connector checkout after `./run.sh setup`,
use a separate environment and select it for this command alone.

```sh
uv venv --python 3.14 .gnn-canary-venv
uv pip install --python .gnn-canary-venv/bin/python defusedxml pyyaml psutil numpy jsonschema scipy networkx
uv pip install --python .gnn-canary-venv/bin/python --no-deps \
  'git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@6a271c7e7c0554b77aea8deba30a9a62c203170e'
GNN_CONNECTOR_GNN_PYTHON="$PWD/.gnn-canary-venv/bin/python" ./run.sh gnn
```

The [check](../scripts/check_gnn_formats.py) uses the bandit,
[two controls with a shared action](../tests/corpus/gnn/desk_controls.gnn.md)
and [two continuous gauges](../tests/corpus/gnn/instrument_needles.gnn.md).
For each of the 20 formats it writes the first export, imports that exact
file and exports the resulting graph. It requires matching bytes, a validated
model of the expected kinds, unchanged structure and tensors, and an exact
reader identity and empty loss list at each stage. The command prints the
three file hashes for each case as JSON. It leaves the six-export receipts
above untouched.

These checks cover the measured models and parsed fields. Source comments
and Markdown layout can change during a format conversion. For example, the
bandit's commented equation is absent from the parser's equation list.
The separate Markdown cycle checks the graph and its extra sections. Its
emitted provenance line includes the originating graph ID, so the file
hash can change after reimport.

### Interpret the results

- `gnn.format` reports `deterministic` when two serializations of the same
  parsed model agree. A parser can still discard information. For example,
  the default v6.0.0 Lean parser reads the bandit's symbolic dimension
  `G[π]` as `G[1]`. Inspect the first export's loss report even if later
  exports agree. Losing a parameter's section can prevent reimport of
  the continuous example because the reader needs `num_factors`.
- `gnn.render` is export-only and stays outside both calendar profiles.
  With the default reader, `receipt_matches_artifacts` compares the complete
  output paths and file digests. The receipt's source digest covers the
  emitted Markdown including provenance. The check does not execute the
  generated code or establish its numerical accuracy.
