# Security policy

GNN Connector checks each operation before interpreting its input. The [admission logic](src/gnn_connector/interfaces/api.py) checks connector declarations and policy settings. Each [manifest](src/gnn_connector/data/manifests) specifies its supported operations and safety class.

## Running local conversions

The default policy admits S0 and S1 operations. The [runtime lease](src/gnn_connector/runtime/lease.py) limits child resources and controls the environment passed to external tools. When evaluating files from other sources, keep the default policy and review the requested operation, reported losses and emitted artifacts. Use updated dependencies and a separate working directory.

A saved model may reference external files. Keep artifacts and sidecars from a given run together and check their digests when accepting a handoff.

## Reporting

Send a private report to `blanket@activeinference.institute` with the subject
“GNN Connector security report”. Include the affected version and the minimum
information needed to identify the issue. The Institute publishes this address
in the [GNN security reporting policy](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/SECURITY.md#reporting-channels).
