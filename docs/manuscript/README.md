# Connector software manuscript

**Preprint** · [DOI 10.5281/zenodo.25662377](https://doi.org/10.5281/zenodo.25662377)

[Graphical abstracts](visual-guide.md) · [Abstract](00_abstract.md) · [Methods](01_methods.md) · [Results](02_results.md) · [Reproducibility and limits](03_reproducibility.md)

The [evidence receipt](evidence.json) records measured stages and refusal details. The [GraphML fixture](../../tests/corpus/tools/networkx_style_lab.graphml) and [Graphviz output](../../tests/corpus/tools/graphviz_appendix_e.dot) are original Institute fixtures. Graphviz 2.43.0 formatted the DOT example. The saved DOT fixture does not embed a formatter annotation; its Graphviz 2.43.0 provenance is recorded in [provenance.toml](../../src/gnn_connector/data/provenance.toml) and the Institute [NOTICE](../../NOTICE). The [fidelity decision](../decisions/0003-fidelity-projections.md) defines comparison under a connector projection.

## Verify the empirical results

```sh
./run.sh setup
./run.sh paper-evidence
```

When a reviewed change intentionally alters a measurement, regenerate the evidence and variables with `./run.sh paper-evidence --write`, inspect the JSON, gallery and SVG changes, and run the ordinary gate. The [measurement script](../../scripts/manuscript_evidence.py) contains the full experiment.

The [independent reference-reader check](../reference-readers.md) gives the exact Java distributions, commands and [readbacks](reference-readers.json) for the SysML and Cypher experiments.

The six calendar-profile exports also have a separately reproducible record for each installed core reader. Both readers produced the same outcomes and loss codes for the two-action model. The GNN and SysML text exports match byte for byte. Cypher and the intermediate-representation sidecars record the producing commit. The DOT, GraphML and Mermaid exports reference the resulting sidecar digest. [Accepted core main](calendar-reader-main.json) · [Earlier candidate](calendar-reader.json) · [Reproduction commands](../../.github/GNN.md#reproduce-the-additional-calendar-profile)

## Render the paper

The preprint is rendered from this repository source; Version 2026.12.16 is the archived software release. The [GNN paper builder](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/2a464a6c794cbd923497dcdfbdb3263a9961ea11/scripts) sends the complete manuscript and ordered opening pages to [docxology/template](https://github.com/docxology/template/tree/c8f4a979978f103d7ab4631b6fc8a38dee36a34f). Use clean checkouts at these revisions. The connector package itself has no rendering dependency. The build uses `uv`, Pandoc with `pandoc-crossref`, `rsvg-convert`, and the template’s LaTeX toolchain and fonts.

Set `GNN_CORE` and `TEMPLATE_ROOT` to absolute checkout paths. From the connector root, run the following commands.

```sh
export TEMPLATE_ROOT
test "$(git -C "$GNN_CORE" rev-parse HEAD)" = 2a464a6c794cbd923497dcdfbdb3263a9961ea11
test "$(git -C "$TEMPLATE_ROOT" rev-parse HEAD)" = c8f4a979978f103d7ab4631b6fc8a38dee36a34f
uv sync --project "$TEMPLATE_ROOT" --locked --no-default-groups
./run.sh paper-evidence
"$TEMPLATE_ROOT/.venv/bin/python" "$GNN_CORE/scripts/research_paper.py" check --repo .
"$TEMPLATE_ROOT/.venv/bin/python" "$GNN_CORE/scripts/research_paper.py" build --repo . --out output/manuscript
```

The result contains `paper.pdf`, `index.html` and `manifest.json` under `output/manuscript`. The template places the cover on the first sheet and a separate heading, graphic and caption on each of the following four sheets. The [visual guide](visual-guide.md) explains the scope of every panel. The builder verifies the opening images against decoded PDF pixels. The manifest records the source hashes, template revision and final file digests.

The [figure source](figures/native-roundtrip.dot) is included with its PNG. To regenerate the diagram after editing its source, run `dot -Tpng docs/manuscript/figures/native-roundtrip.dot -o docs/manuscript/figures/native-roundtrip.png`.

## License and attribution

The Active Inference Institute licenses its original manuscript text, diagram and opening illustrations under CC BY 4.0. Attribute the Institute and carry the license and notices with redistributed PDFs and HTML. Embedded DejaVu fonts retain their upstream terms. Citations credit the authors of the works discussed. [License](../../LICENSES/CC-BY-4.0.txt) · [Notices](../../NOTICE)

The Institute added a measured visual sequence and its generation instructions to this edition.
