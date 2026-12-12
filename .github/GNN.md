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
on the extracted matrices. The calendar profile continues to verify the six
export receipts independently.

## Reproduce the additional calendar profile

The `core-2026-12-12` profile is tested against the accepted [calendar-version Core revision](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/commit/2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5). The following commands install only the dependencies needed for the model reader and run the six measured exports.

```sh
uv venv --python 3.14 .calendar-reader
uv pip install --python .calendar-reader/bin/python defusedxml pyyaml psutil numpy jsonschema scipy networkx
uv pip install --python .calendar-reader/bin/python --no-deps \
  'git+https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation.git@2bb42d5b8acc5ccb20709aa83c9f7832933bbfd5'
GNN_CONNECTOR_GNN_PYTHON="$PWD/.calendar-reader/bin/python" ./run.sh gnn
```

The command verifies the installed version, source commit and model-record contract. It compares every artifact digest and reported loss code against the [measured calendar exports](../docs/manuscript/calendar-reader-main.json). The [earlier reader](../docs/manuscript/calendar-reader.json) has a separate reference record. Use a Git-based installation to retain the required commit identity.
