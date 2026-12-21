# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Admission for operations which run the separately installed GNN reader."""

from dataclasses import replace
from typing import Any

from gnn_connector.connectors.base import Connector
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import FORMAT_PROFILE, calendar_profile
from gnn_connector.gnn_bridge.reader import ENV_VAR, gnn_identity, locate_interpreter


class GnnReaderConnector(Connector):
    def tool_status(self) -> list[dict[str, Any]]:
        interpreter = locate_interpreter()
        return [
            {
                "name": "gnn",
                "found": interpreter is not None,
                "path": interpreter.python if interpreter else None,
                "origin": interpreter.origin if interpreter else None,
            }
        ]

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Check the request before starting a child. Native file imports and
        # in-memory CIR exports have no loader identity to check for us.
        result = super().admit(request)
        if result.outcome is not Outcome.OK:
            return result
        interpreter = locate_interpreter()
        identity = gnn_identity(interpreter.python) if interpreter else None
        if interpreter is None or not identity or not identity.get("version"):
            return AdmissionResult(Outcome.UNAVAILABLE, ["Cannot identify the selected GNN reader"])
        version, commit = identity["version"], identity.get("commit")
        if calendar_profile(version, commit) == FORMAT_PROFILE and interpreter.origin != "env":
            return AdmissionResult(
                Outcome.UNAVAILABLE, [f"Select the format reader with {ENV_VAR}"]
            )
        return super().admit(replace(request, gnn_version=version, gnn_commit=commit))
