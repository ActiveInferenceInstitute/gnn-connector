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
TAPAAL net has `structure_valid: true` and `outcome: unavailable` in the
gallery. The gallery validates the XML alone. It establishes neither an
Event-B proof nor a [deadline result](#evaluate-tapaal-deadlines).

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

### Save the gallery files for inspection

After setup, choose a **new directory outside the checkout**. Its parent
must exist. The following offline replay checks the [gallery index](gallery-index.md)
and [recorded measurements](gallery-evidence.json) before writing any files.
It refuses existing destinations. Use this option on its own.

```sh
work=$(mktemp -d)
UV_OFFLINE=1 ./run.sh gallery --artifacts "$work/gallery"
door="$work/gallery/examples/pomdp.cassandra"
cat "$door/input/entrance.pomdp"
cat "$door/source.cir.json"
cat "$door/1-import/loss.json"
cat "$door/gnn/export.json"
cat "$door/gnn/model.gnn.md"
```

The command writes `manifest.json` last. Its `sha256` table lists relative
paths and file digests for every other file. The `gallery_evidence`,
`example_inputs` and `retained_records` paths refer to the source tree.
Each entry in `cases` links to its
original `case.json`, staged input, source graph when present and ordered
stages. For example, `examples/catlab.acset` points back to the door input
and graph in `examples/pomdp.cassandra`. Its own export and reimport have
separate directories. A `null` loss path means the operation supplied no
report. An empty `items` list means a report recorded no losses. Keep sidecars
with their exports. Treat generated programs as files for inspection only.

The four native round trips retain their measured GNN Markdown. For local
examples with an input graph, `supplemental` marks a separate Markdown
export from that graph. A case that reuses a graph also shares its source
projection. The GNN reader stays disabled. Check `gnn/export.json` for
warnings, losses, unspecified values and completion requirements. An
`empty_state_space` projection has no state declarations. A `partial`
projection has recorded gaps or losses. Even `unvalidated` output may be
incomplete. None establishes that a reader accepts the model or that it
runs. Cases without a graph have no applicable projection. The manifest
lists unmeasured connectors, reader-only cases and `optional_only` cases
separately. The [optional Python examples](gallery-index.md#optional-python-tools)
have their own replay command and record. Their files are absent from this
native export.

## Observe a local OPC UA simulation

`opcua.nodeset` imports local XML at S0. Its optional ingest replays declared
samples on a test server it creates inside the lease. For the optional
OPC UA checks, use a separate Python environment with
`asyncua==2.1.0`. Set `GNN_CONNECTOR_OPCUA` to its Python executable for
these checks. Both tests start their own simulations on loopback.

```sh
uv venv --python 3.14 .tools/opcua
uv pip install --python .tools/opcua/bin/python asyncua==2.1.0
GNN_CONNECTOR_OPCUA="$PWD/.tools/opcua/bin/python" ./run.sh test -m opcua
```

The [read-only test](../tests/contract/test_opcua_observe.py) exercises
`opcua.observe`, an S1 ingest for a running simulation you have permission
to read. Its server counts eight batches of three selected Value attributes.
The wind speed stays at 4.25, the rain flag changes from true to false and
the third node is unavailable. The result contains three observations,
13 repeats and eight skipped readings.

For your own simulation, first import its NodeSet with `opcua.nodeset` to
find the CIR names. Use only readable scalar observations on object instances.
Get the port and namespace indexes from the simulator configuration.
The client uses `opc.tcp://127.0.0.1:<port>/gnn-connector/`. It does no
discovery or browsing and accepts no host, credentials, writes or method calls.
The namespace mapping is supplied by the operator and must match the server.
Numeric and string NodeIds in named namespaces are supported.

The run policy must permit S1 and explicitly list `127.0.0.1` in
`network.allow`. Keep the default network denial for other hosts. With
that policy and the separate interpreter selected, the example below reads
the station model used by the test.

```python
from gnn_connector import ingest


def observe_station(nodeset, simulation_port, station_index):
    return ingest("opcua.observe", nodeset, params={
        "simulation": True,
        "port": simulation_port,
        "namespace_indexes": {"urn:example:weather-station": station_index},
        "variables": ["Station_Raining", "Station_Wind"],
        "sample_count": 2,
    })
```

One lease covers one session with 1–16 distinct variables and 1–8 reads
(default one). The client waits 250 ms between batches and limits the
session to 10 seconds. The process-wide budget permits four sessions per
minute for this host. Operator limits can tighten it.

Only Good readings with a usable source timestamp produce unsigned records.
Booleans and enumerations become categorical indices. Numeric readings become
one-element vectors, or bin indices with an `observation_map` such as
`{"Station_Wind": {"discretize": [0, 4, 8]}}`. Inspect `data["opcua"]` and
the loss report for discarded metadata, skipped readings and exact repeats
within a session. If no reading is usable the operation fails. With `stream`,
`data["duplicates"]` separately counts records already in the append-only file.

## Evaluate TAPAAL deadlines

The [parcel net](../tests/corpus/tools/parcel.pnml) starts with one pending
delivery. Give its only transition the interval `[2,2]`. The clock can pass
time 1 while the delivery is pending. At time 2 the place invariant prevents
further delay until delivery. The deadline query asks whether **some run
can still be busy strictly after the deadline**. It is true at deadline 1
and false at deadline 2. Completion is reachable in both cases.

Run the [recorded cases](../tests/fixtures/tapaal/runs.json) without an
engine using `./run.sh test tests/contract/test_tapaal.py -m 'not live'`.
Replay checks arguments and input hashes against a capture. To run a new
verification, obtain the [official TAPAAL 4.0.4 bundle](https://www.tapaal.net/download/)
for Linux x86-64 or macOS arm64. Compare the download's SHA-256 with
`archive_sha256` in the [packaged pin](../src/gnn_connector/data/tools/tapaal-pin.json).
Extract the named member from the ZIP or open the disk image and locate
the member inside the app. Check its SHA-256 against `sha256` and keep
the executable outside the Python environment and repository.

Set `GNN_CONNECTOR_TAPAAL` to the absolute path of `verifytapn64`, the
[GPLv2 continuous-time engine](https://github.com/TAPAAL/verifytapn/blob/main/LICENSE).
The discrete engine `verifydtapn64` differs in its treatment of time.
Connector checks the executable digest and VerifyTAPN 1.3.3 banner and runs
each query in a separate leased process. It downloads and bundles no tools.

```sh
export GNN_CONNECTOR_TAPAAL=/absolute/path/to/verifytapn64
./run.sh test tests/contract/test_tapaal.py -m live
uv run --frozen gnn-connector export tapaal.net tests/corpus/tools/parcel.pnml \
  --model-from pnml.petri --param 'durations=[{"transition":"deliver","min":2,"max":2}]' \
  --param deadline=2 --param evaluate_queries=true --out out/parcel/
```

Inspect `data.query_results.deadline.satisfied` and
`data.query_results.completion.satisfied`. Each result includes the net
and query digests. Both true and false can accompany a successful exit.
The BPMN gallery model with just `Timer_restock` bounded allows both
completion and a miss at 48 because other steps can wait indefinitely.
These are reachability results for the exported net. Scheduling probabilities
are lost in translation.

Verification needs a process with a completion condition, at least one
initially busy place and unit-weight arcs. VerifyTAPN 1.3.3 can exit
abnormally on an initially true query. The `k_bound` option limits total
tokens, including the monitor token (default 8, range 1–256). A search
that exceeds the bound is `refused`. Missing or mismatched engines are
`unavailable`. Failed processes and incomplete reports produce no verdicts.
Plain export remains independent of the engine. `validate-target` takes
one file and never reads an adjacent net or query.

## Verify the OpenModelica example

`gnn-connector describe modelica.linearize` reports whether it found
`omc`. When the compiler is missing or disabled with
`GNN_CONNECTOR_MODELICA=none`, you can still import a
`linearized_model` dump or scan a source file with `structure_only=true`.
The scan discards equations and cannot establish whether the source compiles.
Importing source for dynamics requires a trusted local compiler and model.
The driver disables automatic library loading and proceeds to linearization
only after loading the file successfully. Use an isolated host for compilation.

To replay the [Tank model](../examples/modelica/Tank.mo) without a compiler,
run this command from a checkout.

```sh
./run.sh modelica --replay
```

The [recorded call](../tests/fixtures/modelica/runs.json) contains the
unmodified dump from OpenModelica 1.27.2 on Ubuntu 24.04 ARM64. Replay
checks the recorded compiler identity against the [checkout pin](../.github/modelica-pin.json)
and matches the source and generated script by SHA-256. It substitutes the
recorded process result, then collects and imports the dump as usual.
`replayed_linearization` describes that import. It gives no evidence about
a local compiler installation.

To repeat the measurement with the pinned compiler, verify its packages
first. The pin records the release signer, index,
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

At time zero the Tank state and input are zero. The
[retained measurement](../examples/modelica/Tank.linearization.json)
records the source and dump digests, names, operating point and matrices.
Sampling every 0.25 seconds gives `F = exp(-0.25)`, `G = 2 * (1 - F)`
and `H = 1`. The continuous output includes direct feedthrough `D = 0.5`.
The sampled graph drops it, assumes noise and equilibrium, and leaves the
validity range unmeasured. Both checks compare every field of the original
measurement, including its four losses. The live check also requires a
compiler failure (`GC-MODELICA-004`) when the input is renamed to the
reserved word `flow`.

**Read the output as a deviation.** The dump supplies `x0` and `u0` but
omits the absolute output `y0`. For example, the two
[Offset models](../tests/contract/test_modelica.py) with `y = x + 3` and
`y = x - 3` start at different outputs and produce the
[same dump](../tests/fixtures/modelica/Offset.linearized.mo). Connector keeps
the numeric zero reference for compatibility. For declared outputs it
marks `operating_point_provenance.y0` as `assumed-zero` in the graph and
the emitted GNN Linearization section. Both checks require that provenance
and the additional warning `LOSS-MODELICA-OUTPUT-OFFSET-ASSUMED`. An
absolute level requires an independent output reference.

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
