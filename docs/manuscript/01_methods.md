# What a native round trip measures

Exchanging graphs across tools requires deciding which properties should survive translation. In bidirectional transformations, stating a round-trip law makes that choice testable [@foster2007]. Our unit of comparison is the connector's declared projection of a canonical intermediate representation (CIR). Each connector interprets values from its native document and selects the CIR components its fidelity level compares. Such a test is useful for model exchange whenever the downstream reader needs those components.

We supplied two files held in the repository's conformance corpus. The first is an independently authored GraphML fixture in the style emitted by NetworkX. GraphML defines a graph interchange vocabulary with extensible data keys [@brandes2001]. The second file was produced by Graphviz from the repository's own Appendix E graph. It includes the positions and dimensions the layout tool computed. The experiment reads those frozen inputs and requires only the Python connector package.

For each native file the public API runs import, export, and reimport. It compares the first CIR graph with the last under the connector's claimed structural projection. It retains each stage's loss items and the content hashes of the native input and exported artifact. The result therefore answers two questions independently. Did the projected CIR graphs agree? Which information did any individual stage report discarding?

![The first import creates the reference graph for the fidelity comparison. Loss recorded on that arrow can coexist with equality between the reference and reimported projections.](figures/native-roundtrip.png){width=49%}

We also evaluated admission independently of representation fidelity. Starting from the GraphML fixture's CIR graph, we invoked the public DOT export operation with a maximum node count of {{NODE_LIMIT}}. All three cases use the built-in connectors and the default configuration, except for this single changed resource limit.
