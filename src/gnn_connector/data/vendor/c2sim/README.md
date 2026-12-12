# Vendored: C2SIM 1.1 schema (SMX and LOX extensions)

`C2SIM_SMX_LOX.xsd` is `Derived products/C2SIM_SMX_LOX.xsd` from
`https://github.com/OpenC2SIM/C2SIMArtifacts` at commit
`947d8b521ef173a19585f60df8e566f73ebb020a` (2025-01-03, the head of the
default branch when it was fetched on 2026-12-06). It is unmodified (sha256
`df9e89a3cc84ffe7784d62e89da24c6ca3cf3426473242dd69eb8d839fee32ed`, 5,072
lines).

The file is the XML Schema 1.1 of C2SIM, target namespace
`http://www.sisostds.org/schemas/C2SIM/1.1`. It was generated from the C2SIM
Core ontology (CWIX2025), the Land Operations Extension v1.0.0 and the
Standard Military Extension (CWIX-2024).

License: MIT (`LICENSE`, copied from the same repository: "Copyright (c) 2022
OpenC2SIM Project"). The SISO standard documents in that repository were not
read or copied.

`connectors/c2sim_message.py` reads the enumerations and observation kinds it
uses from this file (`schema_vocabulary`). `tests/unit/test_c2sim_message.py` validates
the example messages and the connector's exports against it with the pinned
`xmlschema` (XSD 1.1). The audit is in
`docs/audits/c2sim.message.md`.
