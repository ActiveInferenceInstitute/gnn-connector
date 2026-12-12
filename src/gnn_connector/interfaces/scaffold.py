"""``gnn-connector new``: scaffold a connector that passes the gate before any edits.

A scaffolded connector is complete as far as the contract tests go: a valid
manifest naming its factory, a module whose undeclared methods return
``unsupported`` (the base class), a test that names the connector, a docs page
and an audit template. Implementation then replaces the stubs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from gnn_connector.registry.manifest import validate_manifest

ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(\.[a-z0-9][a-zA-Z0-9-]*)+$")
DIRECTIONS = ("import", "export", "ingest", "lower", "dispatch", "step")
PATTERN_OF = {
    "import": "P1",
    "export": "P1",
    "ingest": "P2",
    "lower": "P3",
    "dispatch": "P3",
    "step": "P6",
}


@dataclass(frozen=True)
class Scaffold:
    connector_id: str
    module: str
    class_name: str
    files: list[Path]


def names(connector_id: str) -> tuple[str, str]:
    """``prism.export`` -> (``prism_export``, ``PrismExportConnector``)."""
    module = re.sub(r"[^a-z0-9]+", "_", connector_id.lower()).strip("_")
    words = re.split(r"[^A-Za-z0-9]+", connector_id)
    class_name = "".join(w[:1].upper() + w[1:] for w in words if w) + "Connector"
    return module, class_name


def manifest_data(
    connector_id: str, family: str, directions: list[str], display_name: str, factory: str
) -> dict[str, object]:
    patterns = sorted({PATTERN_OF[d] for d in directions})
    return {
        "manifest_version": "0.1",
        "id": connector_id,
        "factory": factory,
        "family": family,
        "display_name": display_name,
        "version": "0.1.0",
        "status": "experimental",
        "license": "Apache-2.0",
        "upstream": {"name": display_name, "verified": False},
        "gnn": {"range": ">=5.4,<7"},
        "patterns": patterns,
        "directions": directions,
        "model_kinds": ["flat"],
        "fidelity": {
            d: {"level": "L0", "notes": "set after the upstream audit"}
            for d in directions
            if d in ("import", "export", "ingest")
        },
        "safety_class": "S0",
        "runtime": {"mode": "in_process", "python": ">=3.12,<3.15", "network": "none"},
        "evidence": ["source_hash", "tool_version", "loss_report"],
        "notes": f"Scaffolded; see docs/audits/{connector_id}.md before implementing.",
        "options": {"params": {"type": "object", "additionalProperties": False, "properties": {}}},
    }


MODULE = '''"""``{cid}``: {display}.

Scaffolded by ``gnn-connector new``. Every method the manifest does not declare
returns ``unsupported`` from the base class; implement the declared directions
after the upstream audit (``docs/audits/{cid}.md``).
"""

from __future__ import annotations

from gnn_connector.connectors.base import Connector


class {cls}(Connector):
    """Implements the directions declared in ``{cid}.yaml``."""
'''

TEST = '''"""Scaffold tests for ``{cid}``; extend with golden, round-trip and security tests."""

from __future__ import annotations

from gnn_connector.core.outcomes import Outcome
from gnn_connector.interfaces import api


def test_{module}_describes_itself() -> None:
    result = api.describe("{cid}")
    assert result.outcome is Outcome.OK
'''

PAGE = """# `{cid}` (scaffolded)

{display}. Scaffolded by `gnn-connector new`; this page states what the
connector preserves, what it reports as loss, and its limits once implemented.
"""

AUDIT = """# Upstream audit: `{cid}`

Complete before implementing (AGENTS.md: no invented upstream syntax).

- Specification and version pinned:
- Reference tool and version (if any) and how it is pinned:
- License of the specification, tool and any vendored data:
- Grammar or schema source:
- Corpus (files, provenance, licenses):
- Facts that differ from the SPEC or the issue:
"""


def scaffold(
    connector_id: str,
    *,
    family: str,
    directions: list[str],
    display_name: str | None = None,
    root: Path,
) -> Scaffold:
    """Write the files for a new connector under ``root``; refuse to overwrite."""
    if not ID_PATTERN.match(connector_id):
        raise ValueError(f"connector id {connector_id!r} must look like 'family.name'")
    unknown = [d for d in directions if d not in DIRECTIONS]
    if unknown or not directions:
        raise ValueError(f"directions must be a non-empty subset of {DIRECTIONS}")
    module, cls = names(connector_id)
    display = display_name or connector_id
    factory = f"gnn_connector.connectors.{module}:{cls}"
    data = manifest_data(connector_id, family, directions, display, factory)
    problems = validate_manifest(data)[0]
    if problems:
        raise ValueError(f"scaffolded manifest is invalid: {problems}")
    targets = {
        root / "src/gnn_connector/data/manifests" / f"{connector_id}.yaml": "# Connector manifest "
        "(schema: spec/connector-manifest.schema.json)\n"
        + yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        root / "src/gnn_connector/connectors" / f"{module}.py": MODULE.format(
            cid=connector_id, display=display, cls=cls
        ),
        root / "tests/unit" / f"test_{module}.py": TEST.format(cid=connector_id, module=module),
        root / "docs/connectors" / f"{connector_id}.md": PAGE.format(
            cid=connector_id, display=display
        ),
        root / "docs/audits" / f"{connector_id}.md": AUDIT.format(cid=connector_id),
    }
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite: {', '.join(existing)}")
    for path, text in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return Scaffold(connector_id, module, cls, list(targets))
