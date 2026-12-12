# Vendored: OpenAPI 3.0 and 3.1 document schemas

`schema-3.0.json` and `schema-3.1.json` are `schemas/v3.0/schema.json` and
`schemas/v3.1/schema.json` from `https://github.com/OAI/OpenAPI-Specification`
at tag `3.1.0-schemas` (commit `157a4c81ae537ef793b2bee368bc00d88b461de8`,
fetched 2026-12-01), unmodified:

| File | `$id` / `id` | sha256 |
| --- | --- | --- |
| `schema-3.0.json` | `https://spec.openapis.org/oas/3.0/schema/2021-09-28` (draft-04) | `7a0db7311a69d8b7f2505f59c5d4cbb58539a0961df0c05724a07538014822cf` |
| `schema-3.1.json` | `https://spec.openapis.org/oas/3.1/schema/2022-10-07` (2020-12) | `da01ba28852cac0de53893797cb8d1942bc3b05084f526dcc216717dec314ed0` |

They are the published validation schemas for OpenAPI 3.0.x and 3.1.x
documents (the 3.1 schema does not validate Schema Objects themselves).
License: Apache-2.0 (`LICENSE`, copied from the same repository). Used by
`connectors/openapi_actions.py` through `jsonschema`; audit in
`docs/audits/openapi.actions.md`.
