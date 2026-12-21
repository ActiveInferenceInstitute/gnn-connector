# GNN Connector documentation

## Run a conversion

- [Install the package and try the CLI, Python API or MCP server](first_use.md)
- [Look up Python signatures and return types](api.md)
- [Choose a connector by direction, fidelity and format](connectors/README.md)
- [Install the GNN reader and check the two-action model](../.github/GNN.md)
- [Compare immediate and planned choices in two bandits](bandit.md)
- [Find a connector, its measured examples and the limits of each check](gallery-index.md)
- [Inspect the measured DOT and GraphML examples](gallery.md)

## Interpret the result

A structural pass can coexist with loss of layout attributes. Follow the
[worked DOT example](../README.md#try-a-structural-round-trip) to compare
the CLI verdict with the Python stage records. Use the
[GraphML case](gallery.md) to see a conversion that preserves structure
with no recorded loss.

- [How fidelity projections define structural and numerical agreement](decisions/0003-fidelity-projections.md)
- [Machine-readable schemas for models, reports and manifests](../spec/)
- [Independent SysML and Cypher checks](reference-readers.md)
- [Read the generated cover and graphical abstracts](manuscript/visual-guide.md)
- [Manuscript, figures and experimental receipts](manuscript/README.md)

## Verify a release

- [Wheel installation and measured reader profiles](distribution.md)
- [Native measurements and the separate GNN reader check](../README.md#reproduce-the-measurements)
- [Security policy](../SECURITY.md)
- [Licenses and attribution](../NOTICE)

Adapted for this release from the Active Inference Institute’s documentation index under [CC BY 4.0](../LICENSES/CC-BY-4.0.txt).

## What did conversion preserve beyond the graph?

Use the [conversion procedure](manuscript/01_methods.md) to identify the vertices and
edges preserved by a reader. Check the [round-trip results](manuscript/02_results.md)
for metadata or layout information discarded during conversion. A downstream inference
comparison needs separately verified probabilities and axis labels.
