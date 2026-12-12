# First Use Guide

## Install

GNN-Connector supports Python `>=3.12,<3.15` and keeps runtime dependencies
minimal (`pyyaml`, `jsonschema`, `referencing`, `defusedxml`). The optional `[mcp]` extra adds
`mcp`. Core GNN runs in a leased
child interpreter (`.gnn-venv` or `GNN_CONNECTOR_GNN_PYTHON`).

From a built wheel or sdist (outside the checkout):

```bash
pip install gnn_connector-2026.12.12-py3-none-any.whl
# optional MCP entry point:
pip install "gnn_connector-2026.12.12-py3-none-any.whl[mcp]"
```

From a source checkout using the committed lock:

```bash
./run.sh setup      # uv sync --frozen
source .venv/bin/activate
# Optional GNN model support
./run.sh gnn-env
./run.sh gnn
```

## Verify Installation & Run a Benign Conversion

```bash
gnn-connector --version
gnn-connector list --family diagram
gnn-connector describe dot.graph
printf '%s\n' 'digraph { sensor -> estimate; }' > sample.dot
mkdir -p out
gnn-connector import dot.graph sample.dot --cir out/model.cir.json --loss out/loss.json
gnn-connector roundtrip dot.graph sample.dot
```

Every CLI command emits one JSON object on stdout and uses GNN exit codes:
`0` (`ok`), `1` (`failed` / `refused`), `2` (`ok_with_warnings` / `unsupported` / `unavailable`).

## Using the GNN CLI

Install this checkout with `python -m pip install .` in the same environment
as a GNN version that supports [installed commands](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/8d0e2e729a9297ef22b9f31bd599cce2985c5c83/src/gnn/cli/README.md#installed-commands).
The Connector package registers `connect` in the `gnn.cli` group. The host
reads package metadata during discovery and loads the handler when you invoke it.

```bash
gnn capabilities --json
gnn connect list --family diagram
gnn connect roundtrip dot.graph sample.dot
```

Look for `connect` in `data.plugins["gnn.cli"]`. If two distributions claim
the command, GNN lists it under `data.plugins.unavailable_commands`.
The standalone command `gnn-connector` also works without a host. Both
commands use the same arguments, JSON output and exit codes for conversions.

The optional host command and the [GNN model reader](../.github/GNN.md)
serve different purposes. Model input still uses its separate interpreter.

The [bandit calculation](bandit.md) shows how to check an adaptive policy
against the likelihood and transition arrays from the pinned reader.

## Python API & Pipeline Reproduction

See the [Python API reference](api.md) for call signatures and model loading options.

```python
from gnn_connector import import_, export, roundtrip

imported = import_("bpmn.process", "examples/bpmn/order_to_cash.bpmn")
assert imported.outcome.succeeded
dot = export("dot.graph", imported.cir)
```

For deterministic replay, use the run directory printed by the first command. Set `RUN_ID` to its final path component.

```bash
gnn-connector run --source bpmn.process=examples/bpmn/order_to_cash.bpmn --connectors dot.graph --out-root out/
gnn-connector reproduce "out/$RUN_ID"
```

## Optional MCP Surface

When installed with the `[mcp]` extra, `gnn-connector-mcp` exposes read-only
tools (`gc_list`, `gc_describe`, `gc_admit`, `gc_import`, `gc_export`,
`gc_roundtrip`, `gc_loss_report`, `gc_attest`, `gc_diff`) and gated tools
(`gc_lower`, `gc_request_approval`, `gc_dispatch`) over the exact same Python
API contract; `gc_dispatch` verifies an out-of-band signed approval and refuses
approvals issued by the requesting session.

The Institute updated the setup and replay examples for this release. [CC BY 4.0](../LICENSES/CC-BY-4.0.txt)
