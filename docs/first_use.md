# First Use Guide

## Install

GNN-Connector supports Python `>=3.12,<3.15` and keeps runtime dependencies
minimal (`pyyaml`, `jsonschema`, `referencing`, `defusedxml`). The optional `[mcp]` extra adds
`mcp`. Core GNN runs in a leased
child interpreter (`.gnn-venv` or `GNN_CONNECTOR_GNN_PYTHON`).

From a built wheel or sdist (outside the checkout):

```bash
pip install gnn_connector-2026.12.16-py3-none-any.whl
# optional MCP entry point:
pip install "gnn_connector-2026.12.16-py3-none-any.whl[mcp]"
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

Conversion commands emit one JSON object on stdout and use GNN exit codes
`0` (`ok`), `1` (`failed` / `refused`), `2` (`ok_with_warnings` / `unsupported` / `unavailable`).
Read `outcome` before using any returned artifacts.

## Replay the Connector gallery

From a source checkout after `./run.sh setup`, run the native cases or add the
[pinned reader](../.github/GNN.md) after `./run.sh gnn-env` and `./run.sh gnn`.

```sh
./run.sh gallery
./run.sh gallery --gnn
```

Both commands print JSON. Each entry under `roundtrips` gives the fixture,
input digest, comparison level and differences. Its `stages` list shows
loss codes and the hashes of files produced at each step. The CLI and MCP
round-trip summaries omit that list. In Python use `roundtrip(...).data["stages"]`.

* DOT and GraphML both reach L1. DOT drops attributes on import. GraphML
  reports no stage losses for this fixture.
* The order process in BPMN loses guard details and serializes parallel work.
  The SysML vehicle loses executable behavior and constraints. Both preserve
  their L1 projections.
* With `--gnn`, the bandit reaches L2 in JANI. Under `targets`, the exact
  comparison checks 13 rows across seven states. Inspect the export and
  import losses separately, including observations and properties.

The other `targets` are one-way exports. The vehicle becomes an Event-B
project with `M1` refining `M0`. The BPMN case assigns `Timer_restock` an
interval of 1 to 3 time units and a deadline of 48 to the process. A valid
TAPAAL net has `structure_valid: true` and `outcome: unavailable` because
the connector does not evaluate the queries. These checks establish neither
an Event-B proof nor a deadline result.

To inspect the files, give `--out` a directory or select the ZIP by name or
unique extension. This export returns `ok_with_warnings` (exit 2). The
archive check returns `ok` (exit 0).

```sh
gnn-connector export eventb.machine examples/sysml/vehicle.sysml --model-from sysml.v2.text --out out/vehicle.zip
gnn-connector validate-target eventb.machine out/vehicle.zip
```

The CLI writes the remaining artifacts beside the selected file. Use
`M0.bum` or `M1.bum` to select a specific machine. An unmatched extension
keeps the primary output, and sidecars require an exact name. MCP import
and export return UTF-8 data in `artifacts_text` and other bytes in
`artifacts_base64`, keyed by artifact name. Decode the latter before
comparing with the SHA-256 digest in `artifacts`.

For the optional OPC UA check, use a separate Python environment with
`asyncua==2.1.0`. Set `GNN_CONNECTOR_OPCUA` to its Python executable for
this test only. The fixture runs a client and a test server on loopback,
reads two Boolean samples and checks their source timestamps.

```sh
uv venv --python 3.14 .tools/opcua
uv pip install --python .tools/opcua/bin/python asyncua==2.1.0
GNN_CONNECTOR_OPCUA="$PWD/.tools/opcua/bin/python" ./run.sh test -m opcua
```

## Verify the OpenModelica example

`gnn-connector describe modelica.linearize` reports whether it found
`omc`. When the compiler is missing or disabled with
`GNN_CONNECTOR_MODELICA=none`, you can still import a
`linearized_model` dump or scan a source file with `structure_only=true`.
The scan discards equations and cannot establish whether the source compiles.
Importing source for dynamics requires a trusted local compiler and model.
The driver disables automatic library loading and proceeds to linearization
only after loading the file successfully. Use an isolated host for compilation.

The optional check below uses the self-contained [Tank model](../examples/modelica/Tank.mo)
and the [checkout pin](../.github/modelica-pin.json) for OpenModelica
1.27.2 on Ubuntu 24.04 ARM64. The pin records the release signer, index,
four package filenames and their SHA-256 digests. To verify their origin,
use the key from the [vendor's Linux instructions](https://openmodelica.org/download/download-linux/)
to check `Release.gpg` against `Release` in the
[versioned Noble repository](https://build.openmodelica.org/omc/builds/linux/releases/1.27.2/dists/noble/).
Compare the signing fingerprint and release digest with the pin, then verify
the ARM64 `Packages.gz` digest in that release and the package entries in the
index. Put the four original `.deb` files together in one directory.

```sh
./run.sh modelica --packages /path/to/packages
GNN_CONNECTOR_MODELICA=/usr/bin/omc ./run.sh modelica --live
```

The first command checks the four local package files without running `omc`.
The second needs the installed packages and their build dependencies.
Neither check installs or downloads OpenModelica. In a checkout, a
`matches_pin` tool record requires the compiler's version and executable
digest. The live check also verifies five installed runtime files before
invoking the compiler. The pin and checks are separate from the Python
package and the default gallery.

At time zero the state and input are zero. The
[retained measurement](../examples/modelica/Tank.linearization.json)
records the source and dump digests, names, operating point and matrices.
Sampling every 0.25 seconds gives `F = exp(-0.25)`, `G = 2 * (1 - F)`
and `H = 1`. The continuous output includes direct feedthrough `D = 0.5`.
The sampled graph drops it, assumes noise and equilibrium, and leaves the
validity range unmeasured. The live check compares all recorded fields and
also requires a compiler failure (`GC-MODELICA-004`) when the input is
renamed to the reserved word `flow`. This qualifies one model and installation.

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
