# Connector software manuscript

[Abstract](00_abstract.md) · [Methods](01_methods.md) · [Results](02_results.md) · [Reproducibility and limits](03_reproducibility.md)

The [evidence receipt](evidence.json) records measured stages and refusal details. The [GraphML fixture](../../tests/corpus/tools/networkx_style_lab.graphml) and [Graphviz output](../../tests/corpus/tools/graphviz_appendix_e.dot) are original Institute fixtures. Graphviz 2.43.0 formatted the DOT example. The [fidelity decision](../decisions/0003-fidelity-projections.md) defines comparison under a connector projection.

## Verify the empirical results

```sh
./run.sh setup
./run.sh paper-evidence
```

When a reviewed change intentionally alters a measurement, regenerate the evidence and variables with `./run.sh paper-evidence --write`, inspect both JSON diffs, and run the ordinary gate. The [measurement script](../../scripts/manuscript_evidence.py) contains the full experiment.

The [independent reference-reader check](../reference-readers.md) gives the exact Java distributions, commands and [readbacks](reference-readers.json) for the SysML and Cypher experiments.

The six calendar-profile exports also have a separately reproducible record for each installed core reader. Both readers produced the same outcomes and loss codes for the two-action model. The GNN and SysML text exports match byte for byte. Cypher and the intermediate-representation sidecars record the producing commit. The DOT, GraphML and Mermaid exports reference the resulting sidecar digest. [Accepted core main](calendar-reader-main.json) · [Earlier candidate](calendar-reader.json) · [Reproduction commands](../../.github/GNN.md#reproduce-the-additional-calendar-profile)

## Render the paper

With a checkout of core Generalized Notation Notation containing the research-paper renderer, run these commands at the connector repository root. Set `GNN_CORE` to the local core checkout.

```sh
python "$GNN_CORE/scripts/research_paper.py" check --repo .
python "$GNN_CORE/scripts/research_paper.py" build --repo . --out output/manuscript
```

The [figure source](figures/native-roundtrip.dot) is included with its PNG. To regenerate the diagram after editing its source, run `dot -Tpng docs/manuscript/figures/native-roundtrip.dot -o docs/manuscript/figures/native-roundtrip.png`.

## License and attribution

The Active Inference Institute licenses its original manuscript text and diagram under CC BY 4.0. Attribute the Institute and carry the license and notices with redistributed PDFs and HTML. Embedded DejaVu fonts retain their upstream terms. Citations credit the authors of the works discussed. [License](../../LICENSES/CC-BY-4.0.txt) · [Notices](../../NOTICE)

The Institute updated the input links in this edition.
