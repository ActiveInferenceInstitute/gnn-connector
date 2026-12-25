<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verify the GNN reader

The default reader is the public Generalized Notation Notation v6.0.0 release at commit `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`. The [reader pin](gnn-pin.json) in `.github/gnn-pin.json` identifies that revision and the [two-action bandit model](../examples/models/two_armed_bandit.gnn.md). GNN runs in a separate Python process. The Connector package can run native file conversions by itself.

From the repository root, install the pinned parser and its required validation dependencies into `.gnn-venv`. Then run the GNN importer and type checker against the model.

```sh
./run.sh setup
./run.sh gnn-env
./run.sh gnn
```

`gnn-env` exports the separate `gnn-reader` dependency group from
[uv.lock](../uv.lock) and requires the recorded hashes for the six validation
packages and their dependencies. Inspect the exact requirements with
`uv export --frozen --only-group gnn-reader`. The script then installs GNN
from the pinned Git commit with `--no-deps`. The default Connector environment
and the optional reader profiles below do not enable this group.

The local check reads the installed Git commit before running `python -m gnn.importers check --repo . --require-pointer` in the parser environment. A warning or a missing specification fails the type check. Set `GNN_CONNECTOR_GNN_PYTHON` to an existing interpreter to select it explicitly.

The default v6.0.0 check also runs the [eight-trial bandit calculation](../docs/bandit.md)
on the extracted matrices. The optional reader checks below have different scopes.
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

The `core-2026-12-12` profile is tested against the accepted [calendar-version Core revision](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/commit/20989d4af4b57e8afcce95bf1106c8ccf980c253). The following commands install only the dependencies needed for the model reader and run the six measured exports.

```sh
uv venv --python 3.14 .calendar-reader
uv pip install --python .calendar-reader/bin/python defusedxml pyyaml psutil numpy jsonschema scipy networkx
uv pip install --python .calendar-reader/bin/python --no-deps \
  'git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@20989d4af4b57e8afcce95bf1106c8ccf980c253'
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
- `gnn.render` is export-only. The two calendar profiles above exclude rendering.
  With the default reader, `receipt_matches_artifacts` compares the complete
  output paths and file digests. The receipt's source digest covers the
  emitted Markdown including provenance. The check does not execute the
  generated code or establish its numerical accuracy.

## Verify Step 11 render receipts

The explicit `core-2026-12-16-render` profile covers `gnn.model`,
`gnn.format` and `gnn.render`. It requires version `2026.12.16` at
[Core commit `ae1b3f5`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/commit/ae1b3f5279896616e54c1963496c3c57d9bdee7e).
Use the public GitHub URL so the installed model reader can verify its
origin. A wheel or a local Git copy can report the same version without
a verified upstream commit. The earlier formats revision has the same
version and remains outside the render profile.

After `./run.sh setup`, select a separate reader for this command only.

```sh
render_env="$(mktemp -d)/reader"
uv venv --python 3.14 "$render_env"
uv pip install --python "$render_env/bin/python" defusedxml jsonschema networkx numpy psutil pydantic pyyaml scipy
uv pip install --python "$render_env/bin/python" --no-deps \
  'git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@ae1b3f5279896616e54c1963496c3c57d9bdee7e'
GNN_CONNECTOR_GNN_PYTHON="$render_env/bin/python" ./run.sh gnn
```

The [render check](../scripts/check_gnn_render.py) repeats the format and
Markdown cycles above, then requests one framework at a time for each file.
The report lists the outcomes, source and configuration digests, artifact
and loss report hashes, warnings and refusal reasons.

| Model | Frameworks that emitted files |
| --- | --- |
| Bandit | activeinference_jl, bnlearn, discopy, jax, numpyro, pymdp, pytorch, rxinfer, stan |
| Desk controls | activeinference_jl, discopy, jax, numpyro, pymdp, pytorch, stan |
| Instrument needles | jax |

Of the 36 requests, 17 emitted files. RxInfer warned about limited
multi-modality support for the bandit. The capability check refused 15
requests. Rendering refused four more. THRML reported structural zeros
for the bandit and desk controls. On the desk controls, RxInfer required
a different set of factor and modality matrices, and bnlearn required a
verified joint composition. These outcomes apply to the three files.
The check never executes the generated programs or measures numerical accuracy.

For GNN Markdown inputs, Connector requires a compliant model record
before rendering. At this revision, Core's strict CLI accepts the five files in
`tests/render/fixtures/timed/` in the Core repository. Its model reader
reports that they lack `Footer`, `InitialParameterization`, `ModelAnnotation`
and `Time`. Connector refuses those files even though Core can render
them directly for RxInfer.

For a successful export, the [Connector response schema](../spec/gnn-render.schema.json)
describes the leased probe's reply. The `render_receipt.json` artifact
keeps Core's summary with scratch paths replaced and volatile timestamps
and run IDs removed. Connector checks the reader identity, leased command,
strict single-framework configuration, emitted Markdown and complete set
of output paths and hashes before returning files. Inconsistent evidence
fails the export without publishing artifacts.

In Python, `result.data["receipt_matches_artifacts"]` records a verified
output set. `result.data["producer_commit_verified"]` records whether a
non-null Git revision matched the selected reader. A version-only GNN
5.4.0 wheel can still render with the second field false. Repeating a render
on the same graph must preserve all bytes. Reimporting the emitted Markdown
can change the graph provenance, source hash and receipt. The check still
requires the generated files, configuration, warnings and loss report to match.
