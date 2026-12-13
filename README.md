<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GNN Connector

GNN Connector translates models between Generalized Notation Notation (GNN) and external formats. Each conversion records the artifacts it produced, the properties it preserved and any information it dropped. The [catalog](docs/connectors/README.md) lists 124 connectors with their supported directions and fidelity levels.

## Try a structural round trip

Use Python 3.12–3.14. From a fresh checkout, run the following commands in a shell with your chosen Python environment active.

```sh
python -m pip install .
printf '%s\n' 'digraph { sensor -> estimate; }' > sample.dot
gnn-connector describe dot.graph
gnn-connector roundtrip dot.graph sample.dot
```

The round trip imports the graph, exports it to DOT and imports the result again. The example should report `data.pass` as true, `data.level_achieved` as `L1` and no structural differences. Check `data.stages` for information lost in each step. In the [measured Graphviz example](docs/gallery.md), the graph passes structural comparison even though its visual attributes were dropped at import.

If your environment already includes a GNN host with installed command support,
you can also run `gnn connect roundtrip dot.graph sample.dot`. See
[using the GNN CLI](docs/first_use.md#using-the-gnn-cli) for discovery and installation.

To work with GNN input, use a [separate reader environment](.github/GNN.md). For prebuilt wheels and the manuscript, see the [GitHub release](https://github.com/ActiveInferenceInstitute/gnn-connector/releases/tag/v2026.12.12).

## Reproduce the measurements

With [uv](https://docs.astral.sh/uv/) 0.13.6 or later in the 0.13 series, run these commands from the repository root.

```sh
./run.sh setup
./run.sh all
```

These checks validate the connector manifests, exercise the native fixtures and compare their output to the [paper’s recorded results](docs/manuscript/README.md). The [first-use guide](docs/first_use.md) covers the Python API and workflow replay. The [API reference](docs/api.md) lists the public Python signatures. The [visual guide](docs/manuscript/visual-guide.md) traces the five opening illustrations to their source files. The [documentation index](docs/README.md) links to the data formats, validation tools and independent reader checks.

## License and citation

The Institute’s original software and this README are available under [Apache-2.0](LICENSE). The manuscript and the original guides identified in [NOTICE](NOTICE) are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Bundled third-party materials carry their own notices and terms. See the [license map](REUSE.toml), [software citation](CITATION.cff) and [security policy](SECURITY.md).

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
