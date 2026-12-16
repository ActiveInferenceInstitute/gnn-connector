"""Each qualified calendar revision must have a distributable reader receipt."""

import json
import tomllib
from pathlib import Path

from gnn_connector.core.reader_profile import qualified_calendar_reader

ROOT = Path(__file__).resolve().parents[2]


def test_bound_commit():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    included = project["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    for suffix, revision in (
        ("dec15", "65363ceda82a1ee5e048e307bef96078de625829"),
        ("sensing", "7a50479c0f899f95022b224432092f01a789c354"),
        ("matrix", "736e74491ccecaa41101e4b117582be36122f09c"),
    ):
        name = f"docs/manuscript/calendar-reader-{suffix}.json"
        assert name in included
        receipt = json.loads((ROOT / name).read_bytes())
        assert receipt["reader"] == {"version": "2026.12.12", "commit": revision}
        assert len(receipt["exports"]) == 6
        assert qualified_calendar_reader("2026.12.12", revision)
        assert not qualified_calendar_reader("2026.12.13", revision)
    assert not qualified_calendar_reader("2026.12.12", None)
    assert not qualified_calendar_reader("2026.12.12", "a" * 40)
