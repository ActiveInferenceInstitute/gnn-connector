# Reproducing and interpreting the claims

From the repository root, run `./run.sh setup` and `./run.sh paper-evidence`. The second command executes the public interfaces against the committed fixtures, rebuilds the result records in memory, and compares them with the committed evidence and manuscript variables. An input change, a different projection result, or different reported loss invalidates that comparison. The same command regenerates the opening figures in memory and compares their SVG bytes. The independent reader panel uses the recorded Java results. Its checks include the two input digests and the direction of each recovered edge. The manuscript README gives the source paths, rendering command, and link to fixture provenance.

These examples establish agreement at one declared fidelity level for two input documents. The measurements do not cover all inputs accepted by these connectors. A producer can omit a property before serialization, a connector can fail to detect an unsupported construct, and an application may depend on visual attributes that the selected projection omits. A broader interoperability study would therefore need independently labeled cases for the properties that application consumes and execution against its target readers. Here the archived Graphviz output is consumed as data. The experiment makes no timing or live-tool portability claim.

The independent reference-reader experiment uses pinned Java distributions, an original vehicle model and the same GraphML fixture. The companion software guide identifies the distributions and commands. The machine-readable reference receipt records the engine checksums, exported artifact digests, observed states and directed edges. These comparisons establish grammar acceptance and graph recovery under the named engines. Full behavioral equivalence and arbitrary Cypher semantics require separate experiments.

# Conclusion

Two native documents kept their declared structure through import, export and reimport. The GraphML case recorded no loss. The DOT case lost layout and style at the first import, and a comparison of the final graphs alone would have missed it. A third request was refused before any artifact existed. A reader who wants to know what a conversion preserved needs three facts: the projection that was compared, the loss recorded at each stage, and whether the request was admitted. The receipts record all three for the named inputs. Extending the claim to other tools requires cases labeled by people who use those tools, and runs against the readers they depend on.

# Availability

The source, both fixtures, the evidence receipts and the scripts that regenerate the opening figures are in the [public repository](https://github.com/ActiveInferenceInstitute/gnn-connector). Version 2026.12.16 of the software is archived on Zenodo [@gnnconnector]. The software is available under the Apache License 2.0. The text and original figures of this paper are available under the Creative Commons Attribution 4.0 International license.

## Authorship and AI assistance

Daniel Ari Friedman is the named author. AI tools, including Claude, assisted with numerical checks, literature search, figures and writing. This is a preprint. The computational checks do not constitute independent peer review.
