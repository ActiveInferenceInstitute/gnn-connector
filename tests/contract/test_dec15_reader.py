"""Each qualified calendar revision must have a distributable reader receipt."""

import json
import tomllib
from pathlib import Path

import pytest
from scripts import check_calendar_reader as calendar

from gnn_connector.core.reader_profile import (
    ACCEPTED_CALENDAR_COMMIT,
    CALENDAR_COMMIT,
    CALENDAR_VERSION,
    DEC15_CALENDAR_COMMIT,
    MATRIX_CALENDAR_COMMIT,
    REWRITTEN_CALENDAR_COMMIT,
    SENSING_CALENDAR_COMMIT,
    qualified_calendar_reader,
)

ROOT = Path(__file__).resolve().parents[2]
QUALIFIED_COMMITS = (
    CALENDAR_COMMIT,
    ACCEPTED_CALENDAR_COMMIT,
    REWRITTEN_CALENDAR_COMMIT,
    DEC15_CALENDAR_COMMIT,
    SENSING_CALENDAR_COMMIT,
    MATRIX_CALENDAR_COMMIT,
)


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


def test_every_qualified_calendar_commit_maps_to_a_receipt():
    assert set(calendar.RECEIPT_FILES) == set(QUALIFIED_COMMITS)
    for commit in QUALIFIED_COMMITS:
        assert qualified_calendar_reader(CALENDAR_VERSION, commit)
        name = calendar.receipt_file(CALENDAR_VERSION, commit)
        assert (ROOT / "docs/manuscript" / name).is_file()
    rewritten = calendar.receipt_file(CALENDAR_VERSION, REWRITTEN_CALENDAR_COMMIT)
    assert rewritten == "calendar-reader-main.json"


def test_rewritten_calendar_commit_normalizes_to_the_recorded_accepted_identity():
    identity = {"version": CALENDAR_VERSION, "commit": REWRITTEN_CALENDAR_COMMIT}
    assert calendar.recorded_identity(identity) == {
        "version": CALENDAR_VERSION,
        "commit": ACCEPTED_CALENDAR_COMMIT,
    }
    accepted = {"version": CALENDAR_VERSION, "commit": ACCEPTED_CALENDAR_COMMIT}
    assert calendar.recorded_identity(accepted) == accepted
    with pytest.raises(ValueError, match="unqualified"):
        calendar.recorded_identity({"version": "2026.12.13", "commit": REWRITTEN_CALENDAR_COMMIT})
    with pytest.raises(ValueError, match="unqualified"):
        calendar.receipt_file("2026.12.13", REWRITTEN_CALENDAR_COMMIT)
