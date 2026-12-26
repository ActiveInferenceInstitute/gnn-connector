# Python API reference

Use the interface module for all calls, including `api.registry()`. The package also has a submodule named `gnn_connector.registry`.

```python
from gnn_connector.interfaces import api

result = api.describe("dot.graph")
print(result.outcome.value)
```

The [measured gallery](gallery.md) shows how to interpret a conversion. Run `./run.sh api-docs --write` in the source checkout to regenerate this page from public signatures and docstrings.

## `ModelSource`

```python
ModelSource(
    path: 'str | Path | CIRGraph',
    connector_id: 'str | None' = None,
    profile: 'str | None' = None,
) -> None
```

Where a model comes from; `resolve` is the one way every surface loads it.

`path` is a file or a `CIRGraph` already in hand. `connector_id`
names the importing connector (`gnn.model` for GNN Markdown, `bpmn.process`,
`pnml.petri`, ...) and `profile` its mapping profile. Without a
connector, `.json` is CIR JSON, `.md` a GNN model and anything else
JSON-LD CIR (`--model`, `--model-from`, `--model-profile` on the CLI).

### `ModelSource.gnn`

```python
ModelSource.gnn(path: 'str | Path | CIRGraph') -> 'ModelSource'
```

A GNN model read through the pinned GNN parser (export, roundtrip, admit).

### `ModelSource.loader`

Identify the selected connector, CIR JSON loader or in-memory graph.

### `ModelSource.refusal`

```python
ModelSource.refusal(
    self,
    loaded: 'OperationResult',
    operation: 'str',
    connector_id: 'str',
) -> 'OperationResult | None'
```

`None` when `loaded` holds a valid model; otherwise the result to return:
the loader's outcome when nothing loaded, `refused` when the model did not
validate (GC-CIR-002).

### `ModelSource.resolve`

```python
ModelSource.resolve(
    self,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Load the model; `result.cir` holds it (`None` when loading failed).

## `admit`

```python
admit(
    connector_id: 'str',
    direction: 'str',
    *,
    model: 'str | Path | ModelSource | None' = None,
    params: 'Mapping[str, Any] | None' = None,
    backend: 'str | None' = None,
    backend_supports_continuous: 'bool | None' = None,
    target_compliance: 'str | None' = None,
    artifact_compliance: 'str | None' = None,
    target_is_simulation: 'bool' = True,
    config: 'Mapping[str, Any] | None' = None,
) -> 'AdmissionResult'
```

Admission without executing the connector (GC-API-010). `params` are the
request's options, from which the connector names the hosts it would contact.

It predicts the operation exactly: the request's own checks first (a refusal
there loads no model), then the model's.

## `attest`

```python
attest(
    result: 'OperationResult',
    *,
    config: 'Mapping[str, Any] | None' = None,
    run_id: 'str | None' = None,
    previous: 'str | None' = None,
) -> 'dict[str, Any]'
```

Build a provenance record for an operation using its evidence and manifest.

Supply the configuration used by the operation to record its settings and seed.

## `capability_catalog`

```python
capability_catalog(
    extra_manifests: 'Sequence[Path]' = (),
    *,
    graph: 'CIRGraph | None' = None,
) -> 'dict[str, Any]'
```

Export sorted manifests with resolved direction safety and content hashes.

The executable registry's explicit-manifest precedence is preserved. Factory
names and tool probes are opaque data. Entry points are never enumerated.

## `describe`

```python
describe(connector_id: 'str') -> 'OperationResult'
```

Report a connector’s manifest, fidelity claims, runtime and tool status.

An unknown identifier raises `RegistryError`.

## `export`

```python
export(
    connector_id: 'str',
    model: 'str | Path | CIRGraph | ModelSource',
    *,
    profile: 'str | None' = None,
    params: 'Mapping[str, Any] | None' = None,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Export from a validated GNN model (GC-CIR-002), a CIR graph already in hand,
or any `ModelSource`. Admitted before the model is read, and again with
the loaded model before the connector runs.

## `import_`

```python
import_(
    connector_id: 'str',
    path: 'str | Path',
    *,
    emit_gnn: 'bool' = False,
    profile: 'str | None' = None,
    params: 'Mapping[str, Any] | None' = None,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Import a native file to CIR (`emit_gnn`: and on to GNN Markdown through the
admitted `gnn.model` export). Admitted before the file is read.

## `ingest`

```python
ingest(
    connector_id: 'str',
    path: 'str | Path',
    *,
    params: 'Mapping[str, Any] | None' = None,
    model: 'str | Path | CIRGraph | ModelSource | None' = None,
    model_from: 'str | None' = None,
    model_profile: 'str | None' = None,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Ingest observations; with `model` the trust engine filters them exactly.

Every ingest is admitted first, on the path `admit` uses (SPEC 5.3, 5.6):
the connector's safety class for `ingest` against the run policy (an S2 ingest
is never admitted: SPEC 13.1 defines ingest as read-only, S1 at most), its tools,
the model's kinds and size, and the hosts the request would contact against the
manifest's declared network access and the run allowlist (SPEC 3.4, 13.1).
Nothing is read from `path`, and no model is loaded, unless the request's own
checks pass. `result.data["admission"]` records the admission.

## `load_any`

```python
load_any(
    path: 'str | Path',
    *,
    connector_id: 'str | None' = None,
    profile: 'str | None' = None,
    config: 'Mapping[str, Any] | None' = None,
) -> 'CIRGraph'
```

A CIR from a CIR JSON file, a GNN model, or any importable file (`connector_id`);
raises `ValueError` when it cannot be loaded. See `ModelSource`.

## `load_model`

```python
load_model(
    path: 'str | Path',
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Read a GNN model through the pinned GNN parser; `result.cir` holds the CIR.

## `lower`

```python
lower(
    connector_id: 'str',
    plan: 'Mapping[str, Any] | str | Path',
    *,
    params: 'Mapping[str, Any] | None' = None,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Lower a policy plan (a mapping, or a JSON file read once admitted) to a target
artifact (SPEC 5.7). Never dispatches; dispatch is a separate, approval-gated
operation.

## `registry`

```python
registry() -> 'Registry'
```

Return the cached connector registry, including installed connector entry points.

## `roundtrip`

```python
roundtrip(
    connector_id: 'str',
    path: 'str | Path | CIRGraph',
    *,
    profile: 'str | None' = None,
    params: 'Mapping[str, Any] | None' = None,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

GNN model (or a CIR graph in hand) in: export then import. Native file in:
import, export, import. Both directions are admitted, in the order they run.

## `validate_target`

```python
validate_target(
    connector_id: 'str',
    artifact: 'str | Path | Artifact',
    *,
    config: 'Mapping[str, Any] | None' = None,
) -> 'OperationResult'
```

Run the target's own validators on an artifact (SPEC 5.7), admitted as the
direction whose artifacts they check (lower, else export, else import); a path is
read once admitted.

## Out-of-line tensors (CLI)

`gnn-connector import ID SRC --cir OUT.json --tensors-out-of-line` moves large tensors from the CIR JSON into a content-addressed NPY store beside it. For `model.cir.json`, the store directory is `model.cir.tensors/`, named by the document's top-level `"tensors"` entry (`{"store": "npy", "path": "<dir>"}`). Each moved rectangular all-`int` or all-`float` tensor is replaced by `{"$tensor": "sha256:<hex>", "shape": [...], "dtype": "float64"|"int64", "store": "npy"}`, with its NPY 1.0 little-endian C-order bytes at `<store>/<hex>.npy` and `<hex>` the SHA-256 of that file. Mixed, boolean, symbolic and ragged values stay inline. `--tensor-min-elements N` (default 64) sets the minimum number of elements to move. Out-of-line storage leaves `graph_id` unchanged: loading a document verifies each blob's hash and restores the inline tensors before building the graph.
