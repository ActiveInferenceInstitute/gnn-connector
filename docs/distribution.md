# GNN Connector

## Version 2026.12.16

The [calendar reader checks](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/main/.github/GNN.md) qualify six exports against each of the December 15, sensing and matrix revisions of Core. The connector version identifies the wheel. Preserve the reader commit with each exported record because several reader revisions report the same package version.

GNN Connector translates between Generalized Notation Notation and external formats. It reports what each conversion preserves, which information was lost, and which artifacts it produced. Connectors declare a fidelity level for each supported operation.

## Comparing exported artifacts across releases

The generated Markdown carries the connector version. Its full digest can change even when the graph, native round trips and displayed excerpts stay identical. The [current gallery](gallery.md) replays the same fixtures with `./run.sh paper-evidence`. The [2026.12.12 gallery](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/3b9d444208a821f37c478daa984749162650d96b/docs/gallery.md) recorded these historical SHA-256 values.

| Fixture format | 2026.12.12 Markdown |
| --- | --- |
| DOT | `50a07a45dfdd23fe64639e2fc30855d620557232c5c21330141210808a020e56` |
| GraphML | `865ad341d89d5f43f661fad5870b3fdd4a09d9cc6e30939a04a61a3ffc0a89e3` |

## Run the first conversion

Use Python 3.12, 3.13, or 3.14. Install the candidate wheel supplied by the distributor into an empty environment, then create an input file in the current directory.

```sh
python -m venv .venv
.venv/bin/python -m pip install /path/to/gnn_connector-2026.12.16-py3-none-any.whl
printf '%s\n' 'digraph { sensor -> estimate; }' > sample.dot
.venv/bin/gnn-connector describe dot.graph
.venv/bin/gnn-connector roundtrip dot.graph sample.dot
```

The CLI and MCP summaries report the achieved structural fidelity level in `data.level_achieved` and projection differences in `data.differences`. To inspect stage losses, call `gnn_connector.roundtrip("dot.graph", "sample.dot").data["stages"]` in Python. A structural comparison can pass even when the first import drops styling. This conversion uses the Python package alone. GNN input support uses a separately provisioned GNN reader.

The distribution and CLI are named `gnn-connector`, the Python import is `gnn_connector`, and extensions register in the `gnn_connector.connectors` entry-point group. The `mcp` extra installs the dependencies for the `gnn-connector-mcp` executable.

[Source and issue tracker](https://github.com/ActiveInferenceInstitute/gnn-connector) · [Measured examples](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/main/docs/gallery.md)

## Use a GNN reader for model exports

The default reader is GNN 6.0.0 at commit `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`. Six manifests also accept the GNN `2026.12.12` model-record contract under the `core-2026-12-12` profile. The accepted core main at `20989d4af4b57e8afcce95bf1106c8ccf980c253` and the earlier candidate at `52872d0d083730a2497264a4e739cd2d80c783ee` each have their own qualification. Install the chosen Git revision into a separate Python environment and set `GNN_CONNECTOR_GNN_PYTHON` to that interpreter. [Accepted main exports](manuscript/calendar-reader-main.json) · [Earlier candidate exports](manuscript/calendar-reader.json)

The source distribution includes separate measurements for [revision 65363ced](manuscript/calendar-reader-dec15.json), [revision 7a50479c](manuscript/calendar-reader-sensing.json) and [revision 736e7449](manuscript/calendar-reader-matrix.json). For each revision use the exact commit from its receipt, install the project, then run `python scripts/check_calendar_reader.py` from the extracted distribution with the chosen reader. Full retained-run verification requires the repository checkout.

The wheel and source distribution include `gnn.render` and its response schema.
For the optional `core-2026-12-16-render` profile, set `GNN_CONNECTOR_GNN_PYTHON`
to a separate GNN `2026.12.16` interpreter installed from GitHub at commit
`ae1b3f5279896616e54c1963496c3c57d9bdee7e`. The `./run.sh gnn` render check
and its tests require a Git checkout or a GitHub source download.

The wheel and source distribution deliver the Python package and retained
evidence records. The source distribution intentionally omits the manuscript
chapters, bibliography and rendering inputs, so full manuscript rendering
requires the full repository checkout or the GitHub source ZIP.

The [reader qualification procedure](https://github.com/ActiveInferenceInstitute/gnn-connector/blob/main/.github/GNN.md) lists the verified exports and how to reproduce them.

## Security reporting

The [GNN security policy](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/SECURITY.md#reporting-channels) lists the Institute's private reporting address. Use `blanket@activeinference.institute` and identify the Connector version in the report.

## License

The original software and fixtures use Apache-2.0. This newly authored guide and the measured gallery use CC BY 4.0. The distribution includes a NOTICE and the original notices for bundled third-party materials.
