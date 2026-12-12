# Measured connector gallery

These native examples run through import, export and reimport. The comparison covers the structural projection of each fixture. Losses are listed at the stage where they occurred.

| Connector and input | Fidelity | Projection differences | Stage losses |
| --- | --- | ---: | --- |
| [`dot.graph`](../tests/corpus/tools/graphviz_appendix_e.dot) | L1 | 0 | 1. import: LOSS-DOT-ATTRIBUTES<br>3. import: LOSS-DOT-ATTRIBUTES |
| [`graphml.graph`](../tests/corpus/tools/networkx_style_lab.graphml) | L1 | 0 | None recorded |

The resource check estimated 3 nodes against a limit of 1. The result was `refused` with 0 emitted artifacts.

The [machine-readable receipt](manuscript/evidence.json) includes input hashes, artifact hashes and individual stage outcomes. Run `./run.sh paper-evidence` in a source checkout to repeat the comparison.
