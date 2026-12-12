# Independent SysML and Cypher checks

The [reference receipt](manuscript/reference-readers.json) records the input and exported bytes, independently observed state and graph data, and both negative controls. These checks run locally with Java 21 on Linux. No database server or external model service is required.

## Reference distributions

| Engine | Distribution and checksum | Local input to the check |
| --- | --- | --- |
| OMG SysML v2 Pilot 0.63.1 | [Conda-forge kernel package](https://conda.anaconda.org/conda-forge/noarch/jupyter-sysml-kernel-0.63.1-pyhd8ed1ab_0.conda), SHA-256 `8da665d2b2131dcfbde62d32926864d0d03a62393ffdf4598efa64e0bc4b2251` | Extract the `.conda` ZIP and the inner `pkg-*.tar.zst` archive. Locate `jupyter-sysml-kernel-0.63.1-all.jar`. |
| Neo4j Community 5.26.0 | [Linux Community archive](https://dist.neo4j.org/neo4j-community-5.26.0-unix.tar.gz), SHA-256 `ad8ac3398606145502b8f489530bbd39333707ae4668156af16b6086b5b037d7` | Extract the archive and use its `lib` directory. |

```sh
uv run --frozen python scripts/reference_readers.py \
  --pilot-jar "$PILOT_JAR" --neo4j-lib "$NEO4J_LIB"
```

The checker verifies the executable jar and library-set digests before launching Java. Use `--write` when deliberately updating the reference evidence. The measurement uses disposable local files.

## What the external engines establish

The SysML Pilot parses the authored vehicle fixture into six named state usages and eight transition usages. The exported model contains four named top-level states and 28 transition usages. The export projects the selected factor and expands its supported action transitions. The Pilot rejects a copy of the export with its closing brace removed. These checks establish syntax and syntax-tree counts. They do not establish full SysML behavior equivalence or type resolution against an external model library.

Neo4j runs the actual exported Cypher twice in an embedded database. Reading the resulting graph returns the original graph identifier, all three typed vertices, and both directed relationships, without duplicates after the second merge. A query that names an undefined variable is rejected. The check does not establish recovery of arbitrary graph properties or compatibility with other Cypher engines.
