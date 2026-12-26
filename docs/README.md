# GNN Connector documentation

## Run a conversion

- [Install the package and try the CLI, Python API or MCP server](first_use.md)
- [Look up Python signatures and return types](api.md)
- [Choose a connector by direction, fidelity and format](connectors/README.md)
- [Install the GNN reader and check the two-action model](../.github/GNN.md)
- [Compare immediate and planned choices in two bandits](bandit.md)
- [Find a connector, its measured examples and the limits of each check](gallery-index.md)
- [Inspect the measured DOT and GraphML examples](gallery.md)

The [gallery index](gallery-index.md#connector-index) links 101 of 126 entries
to cases or controls and marks 25 unmeasured. The [optional Python tools](gallery-index.md#optional-python-tools)
have a separate record and replay command. A control can record a refusal
or an unavailable tool. Read each result alongside its operation and input.

## Interpret the result

A structural pass can coexist with loss of layout attributes. Follow the
[worked DOT example](../README.md#try-a-structural-round-trip) to compare
the CLI verdict with the Python stage records. Use the
[GraphML case](gallery.md) to see a conversion that preserves structure
with no recorded loss.

- [How fidelity projections define structural and numerical agreement](decisions/0003-fidelity-projections.md)
- [Machine-readable schemas for models, reports and manifests](../spec/)
- [Find where Connector uses each schema and replay the checks](schema-guide.md)
- [Independent SysML and Cypher checks](reference-readers.md)
- [Read the generated cover and graphical abstracts](manuscript/visual-guide.md)
- [Manuscript, figures and experimental receipts](manuscript/README.md)

`SPEC x.y` references in the guides, schemas and API notes cite the upstream
internal Connector specification. That specification is not included in the
repository, package or documentation reader.

## Verify a release

- [Wheel installation and measured reader profiles](distribution.md)
- [Native measurements and the separate GNN reader check](../README.md#reproduce-the-measurements)
- [Security policy](../SECURITY.md)
- [Licenses and attribution](../NOTICE)

## Read the guides offline

Start in a checkout or an extracted Git source download with Python 3.12–3.14
and uv. The gate requires exact uv 0.13.15; the install and lock compatibility
floor in `uv.toml` is `>=0.13.6,<0.15`. The [reader builder](../scripts/connector_docs.py)
uses a separate [script lock](../scripts/connector_docs.py.lock). The first command
needs package access unless the two packages are already cached.

```sh
uv sync --frozen --script scripts/connector_docs.py
work=$(mktemp -d)
uv run --offline --frozen scripts/connector_docs.py --output "$work/reader"
```

Open `$work/reader/index.html` directly. Keep the directory together when
moving it. Choose a new directory outside the source tree for each build.
Links marked ↗ need a connection, including the checkout-only contributor
instructions and skill bundle. The reader itself needs no server.

Use **Catalog** to find a manifest, then follow **Gallery entry** to see
which checks cover that connector. **Schemas** lists the JSON Schemas and
SHACL shapes in `spec/`. **Measurements** links to the gallery report and
the records it identifies by digest. Each record has an **Original file**
link for the exact bytes. The [file inventory](../src/gnn_connector/data/provenance.toml)
identifies the example inputs and the tools that produced the records.

To check pages, local links, fragments, example inputs and record hashes in memory,
run `uv run --offline --frozen scripts/connector_docs.py --check`. After
`./run.sh setup`, run the [build tests](../tests/contract/test_connector_docs.py)
with `GNN_CONNECTOR_DOCS=1 ./run.sh test tests/contract/test_connector_docs.py`.
The reader uses the committed API reference, gallery and manuscript inputs.
Use `./run.sh api-docs`, `./run.sh gallery --check` and `./run.sh paper-evidence`
to check those sources separately.

Adapted for this release from the Active Inference Institute’s documentation index under [CC BY 4.0](../LICENSES/CC-BY-4.0.txt).

## What did conversion preserve beyond the graph?

Use the [conversion procedure](manuscript/01_methods.md) to identify the vertices and
edges preserved by a reader. Check the [round-trip results](manuscript/02_results.md)
for metadata or layout information discarded during conversion. A downstream inference
comparison needs separately verified probabilities and axis labels.
