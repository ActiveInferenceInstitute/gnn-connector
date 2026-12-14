# Check GNN roundtrip fidelity with a pinned fixture

With a pinned connector and fresh scratch paths, execute:

```sh
printf 'digraph { sensor -> estimate; }
' > sample.dot
printf 'digraph { sensor [color=red]; sensor -> estimate; }
' > styled.dot
printf 'digraph { sensor -> }
' > malformed.dot
gnn-connector describe dot.graph
gnn-connector roundtrip dot.graph sample.dot
gnn-connector roundtrip dot.graph styled.dot
gnn-connector import dot.graph styled.dot --loss styled-loss.json
gnn-connector roundtrip dot.graph malformed.dot
```

The baseline has two named nodes and one directed edge. Check `data.pass` and
`data.level_achieved` against the declared L1 comparison. The styled graph
has the same topology. Check the import loss report for attribute loss before making any
visual-preservation claim. The malformed graph must fail parsing or fail the
roundtrip gate. Preserve the exact observed diagnostics. A parser that does not
execute should be reported separately.
