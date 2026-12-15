---
name: aii-check-gnn-roundtrip-fidelity
description: "Check whether a pinned GNN connector preserves DOT graph structure and account for stage losses separately from visual or byte fidelity."
---


# Check GNN roundtrip fidelity

Use this when an interchange step converts a DOT graph and downstream work depends on its topology. Identify the dialect and capabilities before interpreting the report. Treat topology, visual layout, and source-byte identity as separate claims.

## Procedure

1. Pin the connector and record its installed version and interpreter. Run the DOT capability description and record the fidelity level that format advertises.
2. Keep the fixture bytes and their SHA-256 digests. Compare directed node and edge identities independently, including multiplicity if the workflow needs it.
3. Run a baseline, a styled variant with the same topology, and a malformed input. Save structured stage losses and the original exit status for each.
4. Admit only the properties the downstream operation needs and the compared representation demonstrated. Preserve parse errors as failed or unavailable controls under the observed run.

## Boundary

If the installed connector cannot describe or parse the format, preserve the missing capability and the exit status. A graph that passes L1 can still lose styling.

## First check

Use the [DOT case](references/dot-fidelity.md). Compare the graph's directed edges and the style loss report separately. For a consumer that depends on red status colouring, preserve topology success and fail delivery of the required attribute if the loss report shows it was dropped. For an unsupported dialect return the exact capability or parser diagnostic.

## Inputs

- Pinned connector and declared DOT capabilities
- Original, styled, and malformed DOT fixtures

## Expected outputs

- Fidelity and loss report with one verdict per comparison
- Input digests and original CLI outcomes

## Sources

- <https://github.com/ActiveInferenceInstitute/gnn-connector/blob/b23441bad67923ffe88e8929321f59476eff71ab/README.md>
