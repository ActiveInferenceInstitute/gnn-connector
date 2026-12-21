<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Where Connector uses each schema

The [schema loader](../src/gnn_connector/core/schemas.py) registers the JSON
Schemas in `spec/` for Draft 2020-12 validation. Use the tables to find the
code that checks or produces a record. To see what a particular conversion
preserved, [replay the checks](#replay-the-checks) on the same input.

## Registry and profiles

| Definition | Where the check runs |
| --- | --- |
| [`connector-manifest`](../spec/connector-manifest.schema.json) | [`validate_manifest`](../src/gnn_connector/registry/manifest.py) checks the YAML data before comparing directions with fidelity claims. |
| [`mapping-profile`](../spec/mapping-profile.schema.json) | [`Profile.from_dict`](../src/gnn_connector/mapping/engine.py) checks a mapping before building rules and looking for duplicate IDs. |
| [`roadmap`](../spec/roadmap.schema.json) | [`load_roadmap`](../src/gnn_connector/registry/roadmap.py) checks the scoring file. Comparing its entries with manifests is a separate step. |
| [`trust-profile`](../spec/trust-profile.schema.json) | [`TrustProfile.from_dict`](../src/gnn_connector/trust/tiers.py) checks the profile data before constructing the profile. |

## Models and operation records

| Definition | Where the check runs |
| --- | --- |
| [`cir`](../spec/cir.schema.json) | [`JsonLdConnector.import_`](../src/gnn_connector/connectors/jsonld/connector.py) checks the JSON-LD document, then builds and validates the connector intermediate representation (CIR) graph. |
| [`cir-annotations`](../spec/cir-annotations.schema.json) | [`validate_annotations`](../src/gnn_connector/cir/annotations.py) checks the annotation set before checking graph identity and references. |
| [`gnn-record`](../spec/gnn-record.schema.json) | [`read_gnn`](../src/gnn_connector/gnn_bridge/reader.py) checks the probe record before matching the selected [GNN reader](../.github/GNN.md). |
| [`gnn-render`](../spec/gnn-render.schema.json) | [`verify_render`](../src/gnn_connector/connectors/gnn_render_receipt.py) checks a successful response before matching the [Step 11 receipt](../.github/GNN.md#verify-step-11-render-receipts) to the request and files. |
| [`jspsych-timeline`](../spec/jspsych-timeline.schema.json) | [`JspsychTimelineConnector.import_`](../src/gnn_connector/connectors/jspsych.py) checks the supported JSON subset. |
| [`autoprotocol`](../spec/autoprotocol.schema.json) | The [adapter](../src/gnn_connector/data/manifests/autoprotocol.json.yaml) checks JSON on export and in [target validation](api.md#validate_target). |
| [`observation`](../spec/observation.schema.json) | One [ingest](api.md#ingest) path, [`ObservationJsonlConnector.ingest`](../src/gnn_connector/connectors/observation.py), checks each record it constructs. |
| [`approval`](../spec/approval.schema.json) | [`verify_approval`](../src/gnn_connector/safety/approvals.py) checks the record structure as one part of verification. |
| [`attestation`](../spec/attestation.schema.json) | [`attest`](api.md#attest) builds a record. [`verify_attestation`](../src/gnn_connector/prov/attestation.py) applies the full schema to unredacted records and handles redactions separately. |
| [`cir-shapes.ttl`](../spec/cir-shapes.ttl) | The [RDF target check](../src/gnn_connector/connectors/rdf/turtle.py) sends SHACL shapes to an [optional tool](../src/gnn_connector/data/tools/rdf_tool.py). It reports structural conformance and graph isomorphism separately. |

## Outputs to check explicitly

These producers build records without running the corresponding output schema.

| Definition | What the producer does |
| --- | --- |
| [`capability-catalog`](../spec/capability-catalog.schema.json) | The [catalog builder](../src/gnn_connector/registry/catalog.py) returns checked manifests through [`capability_catalog`](api.md#capability_catalog). The catalog schema references the manifest schema. |
| [`loss-report`](../spec/loss-report.schema.json) | [`LossReport.to_dict`](../src/gnn_connector/core/loss.py) serializes each stage's losses. An empty `items` list is valid. Omitting `items` is an error. |

## Replay the checks

Run these commands after `./run.sh setup` in a checkout or Git source download.

```sh
./run.sh manifests
./run.sh test tests/contract/test_connector_docs.py -k explicit_output_schema_checks
./run.sh test tests/contract/test_public_examples.py -k 'dot or graphml'
./run.sh paper-evidence
./run.sh gallery --check
```

- The [manifest test](../tests/contract/test_public_examples.py) compares IDs,
  filenames and [catalog entries](connectors/README.md). The [output test](../tests/contract/test_connector_docs.py)
  loads every JSON Schema and validates the catalog and stage reports. It also
  verifies rejection when a manifest lacks `id` or a report lacks `items`.
- For native files, [L1 compares structure](decisions/0003-fidelity-projections.md#decision)
  after the first import. [DOT and GraphML](gallery-index.md#native-round-trips)
  both pass. Inspect `data["stages"]` on the Python [`roundtrip`](api.md#roundtrip)
  result. DOT records `LOSS-DOT-ATTRIBUTES` for discarded styling on import.
  GraphML records no stage losses. The [native record](manuscript/evidence.json)
  also shows a [refused export](gallery-index.md#control-cases) with no artifacts.
- Compare the [gallery report](gallery-evidence.json) with the
  [file origins](../src/gnn_connector/data/provenance.toml). Native replay reuses
  the recorded GNN results. Follow the [reader instructions](gallery-index.md#replay-and-inspect)
  to repeat those measurements. An unmeasured [catalog entry](gallery-index.md#connector-index)
  has no case or control in this gallery.
- The [independent checks](reference-readers.md#what-the-external-engines-establish)
  cover SysML syntax and counts, and Neo4j graph readback after repeated merges.
  The [reference record](manuscript/reference-readers.json) shows that the
  SysML parser rejected a missing brace and Neo4j rejected an
  [undefined variable](../scripts/reference/CypherGraph.java). The gallery compares
  hashes. [Replaying the engines](reference-readers.md#reference-distributions)
  requires a separate Java installation and the specified distributions.

## Where to find the files

The checkout and Git source download include this guide and the
[offline reader builder](README.md#read-the-guides-offline). The Python
[source distribution](../pyproject.toml) includes `spec/` and selected records.
The wheel carries the definitions under `gnn_connector/_schemas/`. Neither
Python package includes the offline builder or this guide.
