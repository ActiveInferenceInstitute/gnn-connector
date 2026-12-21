# Measured connector gallery

Browse the [connector gallery index](gallery-index.md) for the BPMN, SysML and bandit examples, export checks, reference readers and unmeasured connectors.

The [Python API](api.md) imports each fixture, exports it in the same format and imports the result again. L1 compares graph structure. A passing comparison can still lose layout information.

A second experiment exports the initial graph to GNN Markdown with the reader disabled. These excerpts show incomplete models. Neither example establishes that a GNN reader accepts the result or that it can run.

## `dot.graph`

Input [graphviz_appendix_e.dot](../tests/corpus/tools/graphviz_appendix_e.dot) · 7 nodes and 8 edges in the connector intermediate representation (CIR).

CIR identifier `sha256:a615e6ed247231705ec9fa99f8cf371dd186df47ca5e8e54d9f8260cefdc5d60`

| CIR node | Kind | Role | Dimensions |
| --- | --- | --- | --- |
| `v:s` | Variable | hidden_state | 2 × 1 |
| `v:o` | Variable | observation | 2 × 1 |
| `d:A` | Distribution | — | 2 × 2 |
| `d:B` | Distribution | — | 2 × 2 × 1 |
| `d:C` | Distribution | — | 2 |
| `d:D` | Distribution | — | 2 |
| `agent:cluster_agent` | Agent | — | — |

### Native round trip

| Step | Outcome | Recorded losses |
| --- | --- | --- |
| 1. import | ok | `LOSS-DOT-ATTRIBUTES` layout and style attributes not modeled: bb, height, lheight, lp, lwidth, pos, rankdir, width |
| 2. export | ok | None recorded |
| 3. import | ok | `LOSS-DOT-ATTRIBUTES` layout and style attributes not modeled: rankdir |

The L1 structural comparison found 0 differences.

### GNN export from the imported CIR

The separate `gnn.model` export returned `ok_with_warnings`. The excerpt below comes from its Markdown artifact.

- `LOSS-GNN-NODES-NOT-REPRESENTED` 1 non-variable node(s) (process, event, agent, annotation) have no GNN section (`agent:cluster_agent`)

```text
## StateSpaceBlock

s[2,1,type=float]
o[2,1,type=int]
A[2,2,type=float]
B[2,2,1,type=float]
C[2,type=float]
D[2,type=float]

## Connections

s-A
s>B
A-o
B>s
C>o
D>s

## InitialParameterization

# A: unspecified (completion required before execution)

# B: unspecified (completion required before execution)

# C: unspecified (completion required before execution)

# D: unspecified (completion required before execution)
```

Full Markdown artifact digest `sha256:be90d2b33a00912b0f6590e7994c78e1055fae05e208ed143a87522405592d13`

## `graphml.graph`

Input [networkx_style_lab.graphml](../tests/corpus/tools/networkx_style_lab.graphml) · 3 nodes and 2 edges in the connector intermediate representation (CIR).

CIR identifier `sha256:2d7b055bcd7baa253f2688755667b105838f3f17a9a7d28bd8f96d2849f8c421`

| CIR node | Kind | Role | Dimensions |
| --- | --- | --- | --- |
| `v:s` | Variable | hidden_state | — |
| `v:o` | Variable | observation | — |
| `v:u` | Variable | action | — |

### Native round trip

| Step | Outcome | Recorded losses |
| --- | --- | --- |
| 1. import | ok | None recorded |
| 2. export | ok | None recorded |
| 3. import | ok | None recorded |

The L1 structural comparison found 0 differences.

### GNN export from the imported CIR

The separate `gnn.model` export returned `ok_with_warnings`. The excerpt below comes from its Markdown artifact.

- Missing from the input — domain size of o, s, u.

```text
## StateSpaceBlock

## Connections

s>o
u>s
```

Full Markdown artifact digest `sha256:958d2fa8a64496224910359f710e20ab421100b681893bad645231928f74d007`

## Resource limit

The GraphML-to-DOT check estimated 3 nodes against a limit of 1. The result was `refused` with 0 emitted artifacts.

The [native receipt](manuscript/evidence.json) records input hashes, artifact hashes and individual stage outcomes for the round trips. Run `./run.sh paper-evidence` in a source checkout to repeat both experiments.
