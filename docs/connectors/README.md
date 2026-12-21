# Connector catalog

Select a connector to read its machine-readable manifest. Run `gnn-connector describe ID` to inspect the installed entry, including its options, fidelity and supported directions. See [fidelity projections](../decisions/0003-fidelity-projections.md) and the [first-use guide](../first_use.md).

## What a check establishes

`describe` reports whether the manifest's tools were found in `data.self_test`.
Availability can depend on the direction and input. Use `admit` for a specific
request and read the operation's outcome, diagnostics and losses. The
[executable gallery](../first_use.md#replay-the-connector-gallery) shows these
distinctions on the bundled models.

* `storm.check` runs a [local Storm installation](#check-a-model-with-storm).
  It reports values, belief bounds and MDP strategies at L0 and retains the
  underlying export losses.
* `eventb.machine` checks XML structure and links in one Rodin project.
  The optional [Rodin check](#check-event-b-proof-obligations) generates and
  replays feasibility proofs for two exported examples.
* `tapaal.net` checks the structure of a single XML net. Export with
  [`evaluate_queries=true`](../first_use.md#evaluate-tapaal-deadlines)
  to check the generated queries with the pinned continuous-time VerifyTAPN.
  A satisfied deadline query means some run can miss the deadline.
* `modelica.linearize` reads a linearized dump as data. Deriving dynamics
  from model source requires OpenModelica. With `structure_only=true` the
  source scan returns declarations and reports equation loss. The optional
  [Tank check](../first_use.md#verify-the-openmodelica-example) reproduces
  one linearization and its reported losses with a pinned compiler.
* `opcua.nodeset` imports local NodeSet2 XML without a server. Ingest uses a
  separate asyncua interpreter to replay samples on its own loopback server.
* `opcua.observe` reads explicitly selected variables from an
  [authorized local simulation](../first_use.md#observe-a-local-opc-ua-simulation).
  It requires a separate S1 admission, an explicit loopback allowlist entry
  and a rate lease. The client reads only the selected Value attributes.
* [Darwin Core and GBIF](#ingest-occurrences) share a spatial observation
  mapping. `darwincore.occ` reads local archives. `gbif.occ` requires
  separate permission for each bounded search.

## Ingest occurrences

Both inputs are experimental S1 ingests at L1. Run the
[garden-flower checks](../../tests/contract/test_darwincore.py) with
`./run.sh test tests/contract/test_darwincore.py`. They replay synthetic
HTTP responses in memory and compare the results with a local archive.
They make no web requests and establish no live service availability.

### Local Darwin Core archive

Pass a ZIP with one Occurrence core to `darwincore.occ`. The
[Darwin Core text guide](https://dwc.tdwg.org/text/) describes the
`meta.xml` column indexes, defaults and delimiters. The core must be a
relative member of the ZIP. Nothing is extracted and no URL is followed.
Given a local file named `garden.zip`, run

```python
from gnn_connector import ingest

grid = {"kind": "latlon_grid", "cell_deg": 0.5, "bbox": [0, 0, 1, 1]}
result = ingest("darwincore.occ", "garden.zip", params={"spatial": grid})
print(result.outcome, result.reasons)
if result.outcome.succeeded:
    print(result.data["occurrences"], result.data["records"], result.loss.to_dict())
```

Repeated field mappings, duplicate declared core IDs and repeated
`occurrenceID` values fail the batch before any stream append. The
importer reports skipped extensions, unused date format hints and
unmapped terms. It retains the dataset title and rights when available in
`eml.xml`.

### Opt-in GBIF search

The separate `gbif.occ` input takes a local JSON file such as
`{"datasetKey":"00000000-0000-4000-8000-000000000001","limit":10,"maxPages":2}`.
This UUID is synthetic. Only one dataset UUID is accepted. The reader sends
that UUID, the page size and a zero-based offset to the fixed HTTPS GET
endpoint `api.gbif.org/v1/occurrence/search`. It accepts no other filters,
credentials, redirects or custom URLs. See the [GBIF v1 occurrence
schema](https://techdocs.gbif.org/openapi/occurrence.json).

An operator must explicitly list `api.gbif.org` in `network.allow`.
Each ingest must also pass `allow_gbif=true` and a spatial grid.
Use this admission check to inspect the configured policy without
contacting GBIF or spending a request. The default policy refuses it.

```sh
gnn-connector admit gbif.occ --direction ingest --param allow_gbif=true \
  --param 'spatial={"kind":"latlon_grid","cell_deg":0.5,"bbox":[0,0,1,1]}'
```

The query file is capped at 4 KiB. `limit` defaults to 20 records and accepts
1–50. `maxPages` defaults to one page and accepts 1–3. Each page uses a
10-second socket timeout, a 1 MiB response cap and its own lease.
The local budget allows three requests per minute in one process. Operator
limits can tighten it. [GBIF throttling](https://techdocs.gbif.org/en/openapi/)
varies with load. A failed request, changed count, out-of-scope row,
duplicate GBIF key or exhausted lease stops the batch without a retry
or stream append. When the page cap leaves results unread, look for
`LOSS-GBIF-PAGE-LIMIT` and `data.dataset.complete=false`.
`inputs` records the query and response hashes. Each emitted record
retains its GBIF key, dataset and license under `raw.gbif`. Check the
publisher's terms and attribution before sharing data. Keep observation
streams containing locations outside the public repository.

### Read the observations and losses

* `observations.jsonl` uses a grid declared in south, west, north, east
  order. A positive uncertainty radius in metres becomes an equal-area
  square approximation. Grid clipping renormalizes the remaining mass.
  Above 10,000 cells only the point is used. Both cases report loss.
  [Coordinate precision](https://dwc.tdwg.org/terms/#dwc:coordinatePrecision)
  is retained in degrees and does not supply a radius.
* The [event date](https://techdocs.gbif.org/en/data-processing/temporal-interpretation)
  is normalized to UTC. Partial dates and intervals use their start and
  report precision loss. GBIF date components can supply a missing
  `eventDate`. Timestamps without offsets use the declared clock, UTC by
  default. Review `raw.date_precision` before using observation times.
* Absences and non-detections, missing coordinates, out-of-grid points,
  unknown taxa under a supplied map and unreadable rows have separate
  losses. The biodiversity trust profile caps unsigned records at T1.
  GBIF reads are always unsigned. When publisher IDs and mapped fields
  match, the two inputs produce the same observation ID. Without a
  publisher ID, GBIF uses its occurrence key as the source.

## Check a model with Storm

Install [Storm 2.0.0](https://github.com/stormchecker/storm/releases/tag/2.0.0)
separately. The [GPL-3.0-only tool](https://github.com/stormchecker/storm/blob/2.0.0/LICENSE)
runs in a child process. Connector neither downloads nor bundles it. Normal operations
look on `PATH` or use the overrides below. Set them explicitly to run the live controls.

```sh
export GNN_CONNECTOR_STORM="$(command -v storm)"
export GNN_CONNECTOR_STORM_POMDP="$(command -v storm-pomdp)"
test -x "$GNN_CONNECTOR_STORM" && test -x "$GNN_CONNECTOR_STORM_POMDP" &&
  ./run.sh test tests/contract/test_storm.py -m 'storm and not prism'
```

The [controls](../../tests/contract/test_storm.py) use a three-state model.
An attempt can win with probability 3/8, return to the initial state with
probability 1/2 or lose. Repeating the attempt gives eventual success 3/4.
An alternative action with success 1/2 and no retries is better on the last
step. With both actions available, the optimal two-step probability is 5/8.
The tests check these values in PRISM and JANI, the PRISM reward and the
unbounded MDP scheduler's original state and action IDs. A scheduler failure
leaves a warning and the independently checked property values.

For an independent engine comparison, install
[PRISM 4.12](https://www.prismmodelchecker.org/download.php) (GPL version 2)
separately and keep both Storm variables set. This compares PRISM's exact
transition matrix with the model and its numerical answers with Storm on the
same PRISM artifact. The two POMDP intervals must contain the analytical optimum.

```sh
export GNN_CONNECTOR_PRISM="$(command -v prism)"
test -x "$GNN_CONNECTOR_PRISM" && ./run.sh test tests/contract/test_storm.py -m prism
```

PRISM POMDPs require `storm-pomdp`. Each property runs separately because
Storm-POMDP 2.0.0 reads only the first query. When both bounds are present,
the reported value is their midpoint. A single bound supplies no point
estimate. JANI POMDPs and artifacts
without properties are unsupported. Missing executables report `unavailable`.
Failed or incomplete property checks produce no annotations.

### Replay the measured Storm checks

Run the offline tests from the checkout or the Git source archive. They
need neither a model checker nor a GNN reader.

```sh
./run.sh test tests/contract/test_storm.py -m 'not live'
```

The [Storm record](../../tests/fixtures/storm/runs.json) contains 17 calls,
including eight scheduler exports and one rejected model. The
[Storm-POMDP record](../../tests/fixtures/storm_pomdp/runs.json) contains
three belief queries. Replay checks the engine, argument order, file names
and SHA-256 of each input. The connector reads the recorded results and
scheduler files through its normal parsers. The same controls check
probabilities, state and action IDs, and the losses from PRISM or JANI
export. A separate test supplies closed-form answers for the DTMC.

These measurements use the original models in the
[test file](../../tests/contract/test_storm.py) and the unmodified binaries
from Storm's [arm64_golden_gate bottle](https://github.com/stormchecker/homebrew-stormchecker/releases/tag/stormchecker-2.0.0_1).
The [release checks](../../scripts/check_storm.py) identify the archive and
each executable member by SHA-256. The records retain the version line,
property and result lines, scheduler JSON and exit status. The invalid model
retains only the error token and status from the failure. The records omit
local paths and timing logs. No Storm executable or library is bundled.

To compare a fresh run on Apple silicon, check the bottle hash before
unpacking. Set `STORM_ROOT` to its absolute `stormchecker/2.0.0_1` directory
and `STORM_DEPENDENCY_LIBS` to the colon-separated absolute library
directories for its [dependencies](https://github.com/stormchecker/homebrew-stormchecker).
Use the original executables before Homebrew rewrites library paths.

```sh
export GNN_CONNECTOR_STORM="$STORM_ROOT/bin/storm-2.0.0"
export GNN_CONNECTOR_STORM_POMDP="$STORM_ROOT/bin/storm-pomdp-2.0.0"
uv run --frozen python -m tests.contract.test_storm \
  --library-path "$STORM_ROOT/lib:$STORM_DEPENDENCY_LIBS"
```

Add `--output DIR` to write fresh records in a new directory for review
instead of comparing them. The release checks verify both executables and
their version probes before the first model. They leave ordinary Connector
discovery and trust decisions unchanged.

## Check Event-B proof obligations

`eventb.machine` exports the support of the transition matrix and initial
distribution at L1. Its normal validation checks XML and project links. It
rejects overlapping assignments, incomplete explicit initialisation and
cyclic refinements. An assignment to the empty set can pass these checks
while leaving a feasibility obligation open.

To run the [separate proof check](../../scripts/check_eventb.py), use a
checkout, a 64-bit JDK 21 or later and a clean installation of
[Rodin 3.10](https://wiki.event-b.org/index.php/Rodin_Platform_3.10_Release_Notes)
from the [platform release](https://sourceforge.net/projects/rodin-b-sharp/files/Core_Rodin_Platform/3.10/).
The check targets build `3.10.0.202607010932-881664d81` with Event-B core
`3.8.0.202607010932-881664d81`. Rodin (EPL-1.0) and its dependencies retain
their own licenses. Connector downloads and bundles none of them.

Set `GNN_CONNECTOR_RODIN` to the directory containing `plugins` and
`configuration` (on macOS, `rodin.app/Contents/Eclipse`). Set `JAVA_HOME`
to the JDK or put `javac` and `java` on `PATH`. Run from the checkout root.

```sh
uv run --frozen python scripts/check_eventb.py --case toggle
uv run --frozen python scripts/check_eventb.py --case vehicle
./run.sh test tests/contract/test_eventb.py -m live
```

Each run creates a new project and a temporary workspace. The script compiles
the [headless application](../../scripts/rodin/RodinCheck.java) locally. It
reads Rodin's build markers and proof statuses, then tries
[finite support tactics](../../scripts/rodin/SupportTactics.java) on open
goals. The tactics unfold the transition relations, split on the parent
state and try witnesses for identity or constant maps. Rodin must close the
proof and rebuild it on a fresh tree for the same obligation.

| Example | Generated | Discharged by default | Additional discharges | Open after tactics | Failed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-state toggle with both initial states possible | 2 | 1 | 1 | 0 | 0 |
| [Vehicle](../../examples/sysml/vehicle.sysml), seven events at each of two levels | 14 | 0 | 14 | 0 | 0 |

Add `--auto-only` to either Python command to reproduce the default prover's
open goals. These runs exit 1. The JSON records project and tool hashes,
obligation names, counts and confidence before and after replay. Exit 0
requires every expected obligation to be present and discharged. Missing
evidence, static errors and incomplete proofs fail the check. These results
cover feasibility of the exported assignments only. They establish no
probability, liveness or safety guarantee for the source model.

## Implemented (126)

| Connector | Directions | Fidelity | Safety | Family | Name |
| --- | --- | --- | --- | --- | --- |
| [`aadl.model`](../../src/gnn_connector/data/manifests/aadl.model.yaml) | import | L1 | S0 | systems | AADL components and modes |
| [`aas.asset`](../../src/gnn_connector/data/manifests/aas.asset.yaml) | import | L1 | S0 | systems | Asset Administration Shell submodels (JSON, XML, AASX) |
| [`ach.matrix`](../../src/gnn_connector/data/manifests/ach.matrix.yaml) | import, export | L0, L1 | S0 | security | Analysis of Competing Hypotheses matrices |
| [`agentspeak.bdi`](../../src/gnn_connector/data/manifests/agentspeak.bdi.yaml) | import | L1 | S0 | agents | BDI agents in AgentSpeak(L) (Jason syntax) |
| [`allotrope.asm`](../../src/gnn_connector/data/manifests/allotrope.asm.yaml) | ingest | L1 | S0 | life-science | Plate-reader results (Allotrope Simple Model JSON) as observations |
| [`alloy.export`](../../src/gnn_connector/data/manifests/alloy.export.yaml) | export | L1 | S0 | verification | Alloy 6 models of the transition support (mutable fields, temporal checks) |
| [`arviz.posterior`](../../src/gnn_connector/data/manifests/arviz.posterior.yaml) | ingest | L2 | S0 | pgm | ArviZ InferenceData posteriors |
| [`asyncapi.events`](../../src/gnn_connector/data/manifests/asyncapi.events.yaml) | import | L1 | S0 | agents | AsyncAPI 3.0 channels as observation modalities |
| [`attack.matrix`](../../src/gnn_connector/data/manifests/attack.matrix.yaml) | import | L1 | S0 | security | MITRE ATT&CK tactics and techniques as a hidden-state taxonomy |
| [`autoprotocol.json`](../../src/gnn_connector/data/manifests/autoprotocol.json.yaml) | export | L1 | S0 | life-science | Autoprotocol JSON instructions (through the intent algebra) |
| [`behaviortree.xml`](../../src/gnn_connector/data/manifests/behaviortree.xml.yaml) | export | L1 | S0 | agents | Plans and policies as behaviour trees (BehaviorTree.CPP 4 XML) |
| [`bids.events`](../../src/gnn_connector/data/manifests/bids.events.yaml) | ingest | L1 | S0 | neuro-behavior | BIDS task events (events.tsv) |
| [`bif.bayesnet`](../../src/gnn_connector/data/manifests/bif.bayesnet.yaml) | import, export | L2 | S0 | pgm | Bayesian networks in BIF and XMLBIF |
| [`bngl.model`](../../src/gnn_connector/data/manifests/bngl.model.yaml) | import | L1 | S0 | life-science | BioNetGen rule-based models (BNGL) via network generation |
| [`bpl.protocol`](../../src/gnn_connector/data/manifests/bpl.protocol.yaml) | export, lower, dispatch | L1 | S0 (dispatch S2) | lab-protocol | BPL protocol (GNN-BPL) |
| [`bpl.trace`](../../src/gnn_connector/data/manifests/bpl.trace.yaml) | ingest | L2 | S0 | lab-protocol | BPL state-trace ingest |
| [`bpmn.engine.history`](../../src/gnn_connector/data/manifests/bpmn.engine.history.yaml) | ingest | L1 | S0 | process | Process-engine history (Camunda 7, Flowable) as observations |
| [`bpmn.process`](../../src/gnn_connector/data/manifests/bpmn.process.yaml) | import, export | L1 | S0 | process | BPMN 2.0 process (skeleton profile) |
| [`c2sim.message`](../../src/gnn_connector/data/manifests/c2sim.message.yaml) | import, ingest, export, dispatch | L1 | S2 (export S1, import S1, ingest S1) | exercise | C2SIM messages (simulation and exercise only) |
| [`cacao.playbook`](../../src/gnn_connector/data/manifests/cacao.playbook.yaml) | import, export | L1 | S0 | security | CACAO 2.0 security playbooks (workflow structure & manual recommendations) |
| [`capella.arcadia`](../../src/gnn_connector/data/manifests/capella.arcadia.yaml) | import | L1 | S0 | systems | Capella (Arcadia) functional chains, modes and states |
| [`catlab.acset`](../../src/gnn_connector/data/manifests/catlab.acset.yaml) | import, export | L1 | S0 | category-theory | Catlab wiring diagrams (ACSets JSON) |
| [`cellml.model`](../../src/gnn_connector/data/manifests/cellml.model.yaml) | import | L1 | S0 | life-science | CellML 2.0 ODE models (linearized) |
| [`cmmn.case`](../../src/gnn_connector/data/manifests/cmmn.case.yaml) | import | L1 | S0 | process | CMMN 1.1 case models (milestones and plan items) |
| [`combine.omex`](../../src/gnn_connector/data/manifests/combine.omex.yaml) | import, export | L1, L2 | S0 | life-science | COMBINE archives (OMEX 1) |
| [`coq.certificate`](../../src/gnn_connector/data/manifests/coq.certificate.yaml) | export | L2 | S0 | proof | Coq/Rocq well-formedness certificates |
| [`cwl.workflow`](../../src/gnn_connector/data/manifests/cwl.workflow.yaml) | import, export | L1 | S0 | semantic | CWL workflows as process structure |
| [`darwincore.occ`](../../src/gnn_connector/data/manifests/darwincore.occ.yaml) | ingest | L1 | S1 | ecology | Darwin Core Archive occurrences |
| [`dmn.decision`](../../src/gnn_connector/data/manifests/dmn.decision.yaml) | import, export | L1 | S0 | process | DMN decision tables |
| [`dot.graph`](../../src/gnn_connector/data/manifests/dot.graph.yaml) | import, export | L1 | S0 | diagram | Graphviz DOT (dependency graph) |
| [`dtdl.twin`](../../src/gnn_connector/data/manifests/dtdl.twin.yaml) | import | L1 | S0 | systems | DTDL v3 digital-twin interfaces |
| [`eventb.machine`](../../src/gnn_connector/data/manifests/eventb.machine.yaml) | export | L1 | S0 | verification | Event-B machines and contexts (Rodin project files) |
| [`fhir.observation`](../../src/gnn_connector/data/manifests/fhir.observation.yaml) | ingest | L1 | S0 | observation | HL7 FHIR R4 Observation resources (privacy-preserving ingest) |
| [`fmi.fmu`](../../src/gnn_connector/data/manifests/fmi.fmu.yaml) | import, step | L1 | S1 | systems | FMI 2.0/3.0 FMUs (linearization and co-simulation) |
| [`frictionless.package`](../../src/gnn_connector/data/manifests/frictionless.package.yaml) | ingest | L1 | S0 | observation | Frictionless Data Packages with Table Schemas |
| [`gambit.efg`](../../src/gnn_connector/data/manifests/gambit.efg.yaml) | import, export | L1 | S0 | planning | Gambit extensive-form games (.efg) for multi-agent models |
| [`gbif.occ`](../../src/gnn_connector/data/manifests/gbif.occ.yaml) | ingest | L1 | S1 | ecology | GBIF occurrence search |
| [`geojson.features`](../../src/gnn_connector/data/manifests/geojson.features.yaml) | ingest, export | L1 | S0 | observation | GeoJSON features through the spatial service |
| [`gnn.format`](../../src/gnn_connector/data/manifests/gnn.format.yaml) | import, export | L1 | S0 | gnn | GNN's own format serializers and parsers (20 formats) |
| [`gnn.model`](../../src/gnn_connector/data/manifests/gnn.model.yaml) | import, export | L2 | S0 | gnn | GNN Markdown model (pinned GNN parser) |
| [`gnn.render`](../../src/gnn_connector/data/manifests/gnn.render.yaml) | export | L0 | S0 | gnn | GNN's renderers to executable frameworks (12 frameworks) |
| [`graphml.graph`](../../src/gnn_connector/data/manifests/graphml.graph.yaml) | import, export | L1 | S0 | semantic | GraphML (connection graph) |
| [`gymnasium.env`](../../src/gnn_connector/data/manifests/gymnasium.env.yaml) | import, step | L1 | S1 | agents | Gymnasium toy-text environments for closed-loop agents |
| [`hddl.export`](../../src/gnn_connector/data/manifests/hddl.export.yaml) | export | L1 | S0 | planning | HDDL hierarchical task networks (IPC 2020 hierarchical track) |
| [`hed.tags`](../../src/gnn_connector/data/manifests/hed.tags.yaml) | import | L1 | S0 | neuro-behavior | HED annotations of BIDS events sidecars |
| [`icd203.lexicon`](../../src/gnn_connector/data/manifests/icd203.lexicon.yaml) | export | L0 | S0 | security | Beliefs as calibrated estimative language (ICD 203 table) |
| [`jani.model`](../../src/gnn_connector/data/manifests/jani.model.yaml) | import, export | L2 | S0 | verification | JANI model interchange (JSON) |
| [`jsoncanvas.board`](../../src/gnn_connector/data/manifests/jsoncanvas.board.yaml) | import, export | L1 | S0 | semantic | JSON Canvas board (connections view) |
| [`jsonld.cir`](../../src/gnn_connector/data/manifests/jsonld.cir.yaml) | import, export | L2 | S0 | semantic | GNN-CIR as JSON-LD 1.1 |
| [`jspsych.timeline`](../../src/gnn_connector/data/manifests/jspsych.timeline.yaml) | import | L1 | S0 | neuro-behavior | jsPsych timelines (JSON subset) as task models |
| [`labop.protocol`](../../src/gnn_connector/data/manifests/labop.protocol.yaml) | export, import, ingest | L1 | S0 | life-science | LabOP laboratory protocols and execution records (SBOL 3 / UML Activity RDF) |
| [`langgraph.export`](../../src/gnn_connector/data/manifests/langgraph.export.yaml) | export | L1 | S0 | agents | Plans and policies as LangGraph workflow skeletons |
| [`lean.certificate`](../../src/gnn_connector/data/manifests/lean.certificate.yaml) | export | L2 | S0 | proof | Lean 4 well-formedness certificates |
| [`lts.aut`](../../src/gnn_connector/data/manifests/lts.aut.yaml) | import, export | L1 | S0 | verification | Labeled transition systems in the Aldebaran (.aut) format |
| [`lustre.kind2`](../../src/gnn_connector/data/manifests/lustre.kind2.yaml) | export | L1 | S0 | verification | Lustre synchronous dataflow and policy controllers for Kind 2 |
| [`maude.spec`](../../src/gnn_connector/data/manifests/maude.spec.yaml) | export | L1 | S0 | verification | Maude rewrite theories of the transition support (search) |
| [`mcp.tools`](../../src/gnn_connector/data/manifests/mcp.tools.yaml) | import | L1 | S0 | agents | Model Context Protocol tool listings as safety-classified actions |
| [`mcrl2.spec`](../../src/gnn_connector/data/manifests/mcrl2.spec.yaml) | export | L1 | S0 | verification | mCRL2 process specifications of the transition support (agents in parallel) |
| [`mermaid.er`](../../src/gnn_connector/data/manifests/mermaid.er.yaml) | import, export | L0 | S0 | diagram | Mermaid ER diagram (variable, distribution and tensor-shape schema view) |
| [`mermaid.flowchart`](../../src/gnn_connector/data/manifests/mermaid.flowchart.yaml) | import, export | L1 | S0 | diagram | Mermaid flowchart (connections view) |
| [`mermaid.gantt`](../../src/gnn_connector/data/manifests/mermaid.gantt.yaml) | import, export | L0 | S0 | diagram | Mermaid Gantt diagram (session, plan and horizon timeline view) |
| [`mermaid.mindmap`](../../src/gnn_connector/data/manifests/mermaid.mindmap.yaml) | import, export | L0 | S0 | diagram | Mermaid mindmap (hierarchical model-structure overview) |
| [`mermaid.sequence`](../../src/gnn_connector/data/manifests/mermaid.sequence.yaml) | import, export | L0 | S0 | diagram | Mermaid sequence diagram (perception-action loop view) |
| [`mermaid.stateDiagram`](../../src/gnn_connector/data/manifests/mermaid.stateDiagram.yaml) | import, export | L1 | S0 | diagram | Mermaid stateDiagram-v2 (transition view) |
| [`midi.export`](../../src/gnn_connector/data/manifests/midi.export.yaml) | export | L0 | S0 | semantic | Belief trajectories as Standard MIDI Files (sonification) |
| [`modelica.linearize`](../../src/gnn_connector/data/manifests/modelica.linearize.yaml) | import | L1 | S0 | systems | Modelica models linearized by OpenModelica |
| [`modest.model`](../../src/gnn_connector/data/manifests/modest.model.yaml) | export | L2 | S0 | verification | Modest process-algebraic probabilistic timed models (Modest Toolset) |
| [`msdl.scenario`](../../src/gnn_connector/data/manifests/msdl.scenario.yaml) | import | L1 | S0 | simulation | MSDL scenario initialization as factored priors |
| [`neo4j.cypher`](../../src/gnn_connector/data/manifests/neo4j.cypher.yaml) | export | L2 | S0 | semantic | CIR as an openCypher property-graph script (Neo4j) |
| [`neuroml.model`](../../src/gnn_connector/data/manifests/neuroml.model.yaml) | import | L0 | S0 | neuro-behavior | NeuroML v2 network structure |
| [`nwb.ingest`](../../src/gnn_connector/data/manifests/nwb.ingest.yaml) | ingest | L1 | S0 | neuro-behavior | NWB trials and behavioural time series (PyNWB in a lease) |
| [`observation.jsonl`](../../src/gnn_connector/data/manifests/observation.jsonl.yaml) | ingest | L2 | S0 | observation | Observation records (JSON Lines) |
| [`ocel.log`](../../src/gnn_connector/data/manifests/ocel.log.yaml) | ingest | L1 | S0 | observation | OCEL 2.0 object-centric event logs |
| [`ocsf.events`](../../src/gnn_connector/data/manifests/ocsf.events.yaml) | ingest | L1 | S0 | security | OCSF normalized security events as observations |
| [`opcua.nodeset`](../../src/gnn_connector/data/manifests/opcua.nodeset.yaml) | import, ingest | L1 | S0 | systems | OPC UA information models (NodeSet2 XML) |
| [`opcua.observe`](../../src/gnn_connector/data/manifests/opcua.observe.yaml) | ingest | L1 | S1 | systems | OPC UA observations from a local simulation |
| [`openapi.actions`](../../src/gnn_connector/data/manifests/openapi.actions.yaml) | import | L1 | S0 | agents | OpenAPI 3.0/3.1 operations as action catalogs |
| [`openmetrics.ingest`](../../src/gnn_connector/data/manifests/openmetrics.ingest.yaml) | ingest | L1 | S0 | observation | OpenMetrics / Prometheus text exposition |
| [`opentelemetry.traces`](../../src/gnn_connector/data/manifests/opentelemetry.traces.yaml) | ingest | L1 | S0 | observation | OpenTelemetry traces (OTLP JSON) |
| [`opentrons.sim`](../../src/gnn_connector/data/manifests/opentrons.sim.yaml) | export, lower, dispatch | L1 | S2 (export S0, lower S0) | lab-protocol | Opentrons Python Protocol API v2 (simulation only) |
| [`owl.ontology`](../../src/gnn_connector/data/manifests/owl.ontology.yaml) | import | L0 | S0 | semantic | OWL ontologies as a term index for annotation alignment |
| [`pddl.export`](../../src/gnn_connector/data/manifests/pddl.export.yaml) | export, import | L1 | S0 | planning | PDDL domain/problem export (all-outcomes determinization) |
| [`petab.problem`](../../src/gnn_connector/data/manifests/petab.problem.yaml) | import, ingest | L1 | S0 | life-science | PEtab 1 parameter-estimation problems |
| [`pettingzoo.env`](../../src/gnn_connector/data/manifests/pettingzoo.env.yaml) | import, step | L1 | S1 | agents | PettingZoo multi-agent environments for closed-loop agents |
| [`plantuml.activity`](../../src/gnn_connector/data/manifests/plantuml.activity.yaml) | import, export | L1 | S0 | process | PlantUML activity diagram (process structure) |
| [`plantuml.state`](../../src/gnn_connector/data/manifests/plantuml.state.yaml) | import, export | L1 | S0 | diagram | PlantUML state diagram (transition view) |
| [`pnml.colored`](../../src/gnn_connector/data/manifests/pnml.colored.yaml) | import | L1 | S0 | process | High-level PNML with finite colour sets (symmetric nets) |
| [`pnml.petri`](../../src/gnn_connector/data/manifests/pnml.petri.yaml) | import, export | L1 | S0 | process | PNML place/transition nets (ISO/IEC 15909-2) |
| [`pomdp.cassandra`](../../src/gnn_connector/data/manifests/pomdp.cassandra.yaml) | import, export | L2 | S0 | planning | Cassandra .POMDP files (pomdp-solve, SARSOP, POMDPs.jl) |
| [`pomdpx.appl`](../../src/gnn_connector/data/manifests/pomdpx.appl.yaml) | import, export | L2 | S0 | planning | POMDPX (APPL toolkit, SARSOP) with policy import |
| [`ppddl.export`](../../src/gnn_connector/data/manifests/ppddl.export.yaml) | export | L2 | S0 | planning | PPDDL probabilistic planning tasks (exact probabilities from B) |
| [`prism.export`](../../src/gnn_connector/data/manifests/prism.export.yaml) | export | L2 | S0 | verification | PRISM language (DTMC/MDP/POMDP) with properties |
| [`prismgames.export`](../../src/gnn_connector/data/manifests/prismgames.export.yaml) | export | L2 | S0 | verification | PRISM-games concurrent stochastic games with rPATL properties |
| [`promela.export`](../../src/gnn_connector/data/manifests/promela.export.yaml) | export | L1 | S0 | verification | Promela models of the transition support (SPIN), agents as processes |
| [`prov.o`](../../src/gnn_connector/data/manifests/prov.o.yaml) | export | L0 | S0 | provenance | W3C PROV-O (JSON-LD) |
| [`psychopy.experiment`](../../src/gnn_connector/data/manifests/psychopy.experiment.yaml) | import | L1 | S0 | neuro-behavior | PsychoPy Builder experiments (.psyexp) as task models |
| [`pylabrobot.sim`](../../src/gnn_connector/data/manifests/pylabrobot.sim.yaml) | export, lower, dispatch | L1 | S2 (export S0, lower S0) | lab-protocol | PyLabRobot LiquidHandler (Chatterbox simulation only) |
| [`rddl.ippc`](../../src/gnn_connector/data/manifests/rddl.ippc.yaml) | import, export | L1 | S0 | planning | RDDL domains and instances (IPPC), checked by pyRDDLGym |
| [`rdf.turtle`](../../src/gnn_connector/data/manifests/rdf.turtle.yaml) | import, export | L2 | S0 | semantic | GNN-CIR as RDF 1.1 Turtle with SHACL shapes |
| [`rocrate.package`](../../src/gnn_connector/data/manifests/rocrate.package.yaml) | export | L0 | S0 | provenance | RO-Crate 1.1 package |
| [`ros2.node`](../../src/gnn_connector/data/manifests/ros2.node.yaml) | import, step | L1 | S2 (import S1) | embodiment | ROS 2 node (simulation and recorded bag replay) |
| [`sbgn.ml`](../../src/gnn_connector/data/manifests/sbgn.ml.yaml) | import, export | L1 | S0 | life-science | SBGN-ML 0.3 maps (activity flow, process description) |
| [`sbml.model`](../../src/gnn_connector/data/manifests/sbml.model.yaml) | import | L1 | S0 | life-science | SBML Level 3 reaction networks (linearized) |
| [`sbol.design`](../../src/gnn_connector/data/manifests/sbol.design.yaml) | import, export | L0, L1 | S0 | life-science | SBOL 3 genetic designs |
| [`scxml.statechart`](../../src/gnn_connector/data/manifests/scxml.statechart.yaml) | import, export | L1 | S0 | process | SCXML statecharts (W3C SCXML 1.0) |
| [`sedml.experiment`](../../src/gnn_connector/data/manifests/sedml.experiment.yaml) | import, export | L1 | S0 | life-science | SED-ML simulation experiment descriptions |
| [`sensorthings.api`](../../src/gnn_connector/data/manifests/sensorthings.api.yaml) | ingest | L1 | S0 | observation | OGC SensorThings API observations (recorded responses) |
| [`smtlib.check`](../../src/gnn_connector/data/manifests/smtlib.check.yaml) | export | L2 | S0 | verification | SMT-LIB 2.6 certificates checked by z3 and cvc5 |
| [`smv.export`](../../src/gnn_connector/data/manifests/smv.export.yaml) | export | L1 | S0 | verification | SMV models of the transition support (NuSMV, CTL and LTL) |
| [`sosa.observations`](../../src/gnn_connector/data/manifests/sosa.observations.yaml) | ingest | L1 | S0 | observation | SOSA/SSN observations (RDF) as observation streams |
| [`spm.mdp`](../../src/gnn_connector/data/manifests/spm.mdp.yaml) | import, export | L2 | S0 | pgm | SPM MDP structure (MATLAB .mat) |
| [`ssp.system`](../../src/gnn_connector/data/manifests/ssp.system.yaml) | import | L1 | S0 | systems | SSP system structure (components, connectors, connections) |
| [`stix.bundle`](../../src/gnn_connector/data/manifests/stix.bundle.yaml) | ingest, import | L1 | S1 | security | STIX 2.1 bundles as observations and taxonomy |
| [`storm.check`](../../src/gnn_connector/data/manifests/storm.check.yaml) | export | L0 | S0 | verification | Storm model checking and POMDP belief analysis |
| [`sysml.v2.api`](../../src/gnn_connector/data/manifests/sysml.v2.api.yaml) | import | L1 | S0 | systems | SysML v2 API and Services (recorded element responses) |
| [`sysml.v2.text`](../../src/gnn_connector/data/manifests/sysml.v2.text.yaml) | import, export | L1 | S0 | systems | SysML v2 textual notation |
| [`tapaal.net`](../../src/gnn_connector/data/manifests/tapaal.net.yaml) | export | L1 | S0 | verification | TAPAAL timed-arc Petri nets with deadline queries |
| [`tla.export`](../../src/gnn_connector/data/manifests/tla.export.yaml) | export | L1 | S0 | verification | TLA+ specifications of the transition support (SANY, TLC) |
| [`uai.pgm`](../../src/gnn_connector/data/manifests/uai.pgm.yaml) | import, export | L2 | S0 | pgm | UAI inference-competition format |
| [`uml.xmi.statemachine`](../../src/gnn_connector/data/manifests/uml.xmi.statemachine.yaml) | import | L1 | S0 | process | UML 2 state machines (XMI) |
| [`uppaal.xml`](../../src/gnn_connector/data/manifests/uppaal.xml.yaml) | export | L1 | S0 | verification | UPPAAL timed-automata XML of the transition support (structural validation) |
| [`urdf.robot`](../../src/gnn_connector/data/manifests/urdf.robot.yaml) | import | L1 | S0 | agents | URDF robot descriptions (joint state and action schemas) |
| [`xapi.statements`](../../src/gnn_connector/data/manifests/xapi.statements.yaml) | ingest | L1 | S0 | observation | xAPI statements as pseudonymous learner observation streams |
| [`xes.log`](../../src/gnn_connector/data/manifests/xes.log.yaml) | ingest | L1 | S0 | process | XES event logs (IEEE 1849) |
| [`xstate.machine`](../../src/gnn_connector/data/manifests/xstate.machine.yaml) | import, export | L1 | S0 | process | XState machine configuration (JSON subset) |
| [`yawl.spec`](../../src/gnn_connector/data/manifests/yawl.spec.yaml) | import | L1 | S0 | process | YAWL workflow specifications (root net, Petri-net semantics) |
