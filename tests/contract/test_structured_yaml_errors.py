# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Malformed YAML reaches callers as each loader's structured error with its path."""

from __future__ import annotations

import json
import sys

import pytest

from gnn_connector.core.config import PROJECT_FILE, load_config
from gnn_connector.interfaces import cli
from gnn_connector.mapping.engine import MappingError
from gnn_connector.mapping.engine import load_profile as load_mapping_profile
from gnn_connector.trust.tiers import TrustError
from gnn_connector.trust.tiers import load_profile as load_trust_profile

MALFORMED = "{ [unclosed"
DEPTH = sys.getrecursionlimit() + 1


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (MALFORMED, "invalid YAML"),
        ("o: !!timestamp invalid", "invalid YAML"),
        ("o: !!timestamp 2026-02-30", "invalid YAML"),
        ("o: !!bool unknown", "invalid YAML"),
        ("o: !!int ''", "invalid YAML"),
        pytest.param("o: " + "[" * DEPTH + "0" + "]" * DEPTH, "invalid YAML", id="nested"),
        ("[]", "expected a mapping"),
        ("{1: null, o: null}", "string factor names"),
    ],
)
def test_ingest_map_error_is_one_json_result(tmp_path, capsys, text, reason):
    source = tmp_path / "input.jsonl"
    source.write_text('{"time":"2026-01-01T00:00:00Z","factor":"o","index":0}')
    path = tmp_path / "map.yaml"
    path.write_text(text)
    args = ["--config-dir", str(tmp_path), "ingest", "observation.jsonl", str(source)]
    assert cli.main([*args, "--map", str(path)]) == 1
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    assert result["outcome"] == "failed"
    assert result["diagnostics"][0]["code"] == "GC-API-023"
    assert str(path) in result["reasons"][0] and reason in result["reasons"][0]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("o: !!timestamp invalid", "not JSON or YAML"),
        ("[]", "expected a mapping"),
        ("{1: null, o: null}", "string factor names"),
    ],
)
def test_ingest_map_param_error_is_one_json_result(tmp_path, capsys, text, reason):
    path = tmp_path / "map.yaml"
    path.write_text(text)
    source = tmp_path / "input.jsonl"
    source.write_text('{"time":"2026-01-01T00:00:00Z","factor":"o","index":0}')
    args = ["--config-dir", str(tmp_path), "ingest", "observation.jsonl", str(source)]
    assert cli.main([*args, "--param", f"observation_map=@{path}"]) == 1
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    assert result["outcome"] == "failed"
    assert result["diagnostics"][0]["code"] == "GC-API-023"
    assert str(path) in result["reasons"][0] and reason in result["reasons"][0]


@pytest.mark.parametrize("option", ["--map", "--param"])
@pytest.mark.parametrize("field", ["edges", "magnitude"])
def test_overflowing_number_rejects_the_reading(tmp_path, capsys, option, field):
    magnitude = 10**309 if field == "magnitude" else 1
    upper = 10**309 if field == "edges" else 2
    source = tmp_path / "input.jsonl"
    source.write_text(
        json.dumps({"time": "2026-01-01T00:00:00Z", "factor": "o", "magnitude": magnitude})
    )
    path = tmp_path / "map.yaml"
    path.write_text(f"o:\n  discretize: [0, {upper}]\n")
    value = str(path) if option == "--map" else f"observation_map=@{path}"
    args = ["--config-dir", str(tmp_path), "ingest", "observation.jsonl", str(source)]
    assert cli.main([*args, option, value]) == 1
    captured = capsys.readouterr()
    assert not captured.err
    result = json.loads(captured.out)
    assert result["outcome"] == "failed"
    assert result["data"]["records"] == 0
    assert [item["code"] for item in result["diagnostics"]] == ["GC-OBS-001"]
    assert field in result["diagnostics"][0]["message"]


def test_observation_map_param_preserves_quoted_factor_names(tmp_path):
    path = tmp_path / "map.yml"
    path.write_text('"1": {}\no: {}')
    params = cli._params([f"observation_map=@{path}"])
    assert params["observation_map"] == {"1": {}, "o": {}}


def test_trust_profile_yaml_error_is_a_trust_error(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text(MALFORMED, encoding="utf-8")
    with pytest.raises(TrustError, match="invalid YAML") as raised:
        load_trust_profile(path)
    assert str(path) in str(raised.value)


def test_mapping_profile_yaml_error_is_a_mapping_error(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text(MALFORMED, encoding="utf-8")
    with pytest.raises(MappingError, match="invalid YAML") as raised:
        load_mapping_profile(path)
    assert str(path) in str(raised.value)


def test_config_yaml_error_names_the_project_file(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text(MALFORMED, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML") as raised:
        load_config(tmp_path, environ={})
    assert str(path) in str(raised.value)
