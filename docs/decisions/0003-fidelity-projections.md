# ADR 0003: Fidelity claims are tested projections

Status: accepted (2026-12-01)

## Context

SPEC 7.3 requires `import(export(m)) == m` at the claimed level modulo declared
losses. Connectors view a model differently: a state diagram sees one factor's
transition support; BPMN sees a process structure.

## Decision

Each connector defines `projection(graph, level)`: the comparable data its
claimed level promises to preserve. `roundtrip_model` (export then import) and
`roundtrip` (import, export, import) compare projections and report
`level_claimed`, `level_achieved`, `differences` and `pass`. The generic
projection covers L0 (name, ontology), L1 (variables with role and size,
directed connections, controls) and L2 (tensors within rtol 1e-9, atol 1e-12).

## Consequences

A level claim is only as strong as its projection, so projections are reviewed
with the manifest. Property tests round-trip random categorical models through
every bidirectional connector.


## Reading the evidence for a native file

A native round trip retains the ordered import, export, and reimport results in
`data.stages`. The declared projection compares the two CIR graphs. Inspect the
first stage to see which native information was lost before the reference CIR
graph existed. The [measured examples](../manuscript/README.md) exercise both
an empty loss report and a passing comparison that drops layout attributes.
