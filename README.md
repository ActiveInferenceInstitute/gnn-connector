<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GNN Connector

**Cite v2026.12.16** · [Version DOI 10.5281/zenodo.25308176](https://doi.org/10.5281/zenodo.25308176) · [All versions](https://doi.org/10.5281/zenodo.25308175) · [Source and Python packages](https://github.com/ActiveInferenceInstitute/gnn-connector/releases/tag/v2026.12.16)

**Preprint** · [DOI 10.5281/zenodo.25644622](https://doi.org/10.5281/zenodo.25644622) · [Methods manuscript](docs/manuscript/README.md)

GNN Connector translates models between Generalized Notation Notation (GNN) and external formats. Each conversion records the artifacts it produced, the properties it preserved and any information it dropped. The [catalog](docs/connectors/README.md) lists 126 connectors with their supported directions and fidelity levels.

## Try a structural round trip

Use Python 3.12–3.14. From a fresh checkout, run the following commands in a shell with your chosen Python environment active.

```sh
python -m pip install .
printf '%s\n' 'digraph { sensor -> estimate; }' > sample.dot
gnn-connector describe dot.graph
gnn-connector roundtrip dot.graph sample.dot
```

The round trip imports the graph, exports it to DOT and imports the result again. The example should report `data.pass` as true, `data.level_achieved` as `L1` and no structural differences. The CLI prints a summary. To inspect losses at each stage, run the [measured Graphviz example](docs/gallery.md) with the Python API from the checkout root.

```python
from gnn_connector import roundtrip

report = roundtrip("dot.graph", "tests/corpus/tools/graphviz_appendix_e.dot")
assert report.outcome.succeeded
print(report.data["pass"], report.data["level_achieved"])
print([item["code"] for item in report.data["stages"][0]["loss"]["items"]])
```

The first line prints `True L1` because the graph structure survives. The second prints `['LOSS-DOT-ATTRIBUTES']` because import drops visual attributes. If layout matters to your application, inspect those losses before accepting the conversion.

If your environment already includes a GNN host with installed command support,
you can also run `gnn connect roundtrip dot.graph sample.dot`. See
[using the GNN CLI](docs/first_use.md#using-the-gnn-cli) for discovery and installation.

To work with GNN input, use a [separate reader environment](.github/GNN.md). For prebuilt wheels and the manuscript, see the [GitHub releases](https://github.com/ActiveInferenceInstitute/gnn-connector/releases).

## Reproduce the measurements

With [uv](https://docs.astral.sh/uv/) 0.13.15 (the exact release the gate tests; `uv.toml` admits the wider install and lock compatibility floor `>=0.13.6,<0.15`), run these commands from the repository root.

```sh
./run.sh setup
./run.sh gnn-env
./run.sh gnn
./run.sh all
```

For native formats, `setup` and `all` suffice. The full reproduction also uses `gnn-env` to install the [pinned GNN reader](.github/gnn-pin.json) separately. Run `gnn` to verify reader identity, type-check the model and compute the [eight-trial bandit](docs/bandit.md). If you set `GNN_CONNECTOR_GNN_PYTHON`, it takes precedence over the newly installed reader.

`all` runs lint, type checks, tests (including manifest checks), API documentation checks and a comparison with the [paper’s recorded results](docs/manuscript/README.md). Contributor changes follow the [local qualification gate](AGENTS.md#qualify-a-change-locally), which includes the pinned reader check.

Run [the executable gallery](docs/first_use.md#replay-the-connector-gallery) with `./run.sh gallery` to compare four native round trips and inspect the Event-B and TAPAAL exports. Add `--gnn` to check the pinned bandit model against the JANI transition system. The JSON report includes input and artifact hashes, stage losses and the scope of each target check.

The [first-use guide](docs/first_use.md) covers the Python API and workflow replay. The [API reference](docs/api.md) lists the public Python signatures. The [visual guide](docs/manuscript/visual-guide.md) traces the five opening illustrations to their source files. The [documentation index](docs/README.md) links to the data formats, validation tools and independent reader checks.

## License and citation

The Institute’s original software and this README are available under [Apache-2.0](LICENSE). The manuscript and the original guides identified in [NOTICE](NOTICE) are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Bundled third-party materials carry their own notices and terms. See the [license map](REUSE.toml), [software citation](CITATION.cff) and [security policy](SECURITY.md).

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
