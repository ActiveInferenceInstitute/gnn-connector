# GNN Connector documentation

## Run a conversion

- [Install the package and try the CLI, Python API or MCP server](first_use.md)
- [Look up Python signatures and return types](api.md)
- [Choose a connector by direction, fidelity and format](connectors/README.md)
- [Install the GNN reader and check the two-action model](../.github/GNN.md)
- [Compare immediate and planned choices in two bandits](bandit.md)
- [Inspect the measured DOT and GraphML examples](gallery.md)

## Interpret the result

- [How fidelity projections define structural and numerical agreement](decisions/0003-fidelity-projections.md)
- [Machine-readable schemas for models, reports and manifests](../spec/)
- [Independent SysML and Cypher checks](reference-readers.md)
- [Read the generated cover and graphical abstracts](manuscript/visual-guide.md)
- [Manuscript, figures and experimental receipts](manuscript/README.md)

## Verify a release

- [Wheel installation and measured reader profiles](distribution.md)
- [Conversion, packaging and source checks](../README.md#reproduce-the-measurements)
- [Security policy](../SECURITY.md)
- [Licenses and attribution](../NOTICE)

Adapted for this release from the Active Inference Institute’s documentation index under [CC BY 4.0](../LICENSES/CC-BY-4.0.txt).

## What did conversion preserve beyond the graph?

Use the [conversion procedure](manuscript/01_methods.md) to identify the vertices and
edges preserved by a reader. Check the [round-trip results](manuscript/02_results.md)
for metadata or layout information discarded during conversion. A downstream inference
comparison needs separately verified probabilities and axis labels.
