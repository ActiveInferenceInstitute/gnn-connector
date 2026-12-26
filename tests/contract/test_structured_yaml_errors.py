# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Malformed YAML reaches callers as each loader's structured error with its path."""

from __future__ import annotations

import pytest

from gnn_connector.core.config import PROJECT_FILE, load_config
from gnn_connector.mapping.engine import MappingError
from gnn_connector.mapping.engine import load_profile as load_mapping_profile
from gnn_connector.trust.tiers import TrustError
from gnn_connector.trust.tiers import load_profile as load_trust_profile

MALFORMED = "{ [unclosed"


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
