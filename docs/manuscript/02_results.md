# Structural agreement, recorded information loss, and refused output

Both fixtures passed their declared structural comparison. The stage receipts identify where the two conversions differ.

| Native input | Compared projection | Differences | First-import observation |
|:--|:--|--:|:--|
| GraphML graph | {{GRAPHML_LEVEL}} | {{GRAPHML_DIFFERENCES}} | Every checked stage returned an empty loss list. |
| Graphviz DOT diagram | {{DOT_LEVEL}} | {{DOT_DIFFERENCES}} | The connector recorded `{{DOT_FIRST_CODES}}`. |

For the GraphML fixture, the authored variables and connections supported the connector's declared structural comparison. The evidence records the input and exported graph by digest so a reader can repeat the comparison even though the exported serialization has its own identity.

For DOT, the first import recorded layout and style attributes including the bounding box, positions, and dimensions. The export and reimport still agreed with the structural projection of the graph *after* that first import. Inspecting only the difference list would hide the point at which the original diagram's appearance was lost. The final import also recorded a rank-direction attribute on the exported graph. These are distinct observations about different input bytes.

The constrained DOT export estimated {{NODE_ESTIMATE}} nodes against the limit of {{NODE_LIMIT}}, returned `refused`, and produced {{REFUSED_ARTIFACTS}} artifacts. A refused request has no translated model on which to assess fidelity. The receipt retains the estimate and reason, allowing a downstream caller to distinguish a policy decision from a conversion error.

## What independent target readers recovered

The SysML v2 Pilot 0.63.1 parsed six named states and eight transitions in the original vehicle model. Its parse of the Connector export recovered four top-level states and 28 transitions. The conversion expands transitions across the actions of the selected factor, so source and export have different state structures. Removing a closing brace caused the reference parser to reject the document.

Neo4j Community 5.26.0 executed the GraphML-derived Cypher twice in the same database. The database returned the same graph identifier, three typed vertices and two directed relationships after the second execution. A separate query with an undefined variable failed.
