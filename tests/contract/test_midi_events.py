# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Generic event ordering for one isolated synthetic accent."""

import pytest

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.midi_export import read_smf
from gnn_connector.core.sources import Options
from gnn_connector.interfaces import api


@pytest.mark.parametrize(("ticks", "duration"), [(1, 1), (2, 1), (5, 2)])
def test_isolated_accent_is_released_after_its_onset(ticks, duration):
    connector = api.get("midi.export")
    params = {
        "ticks_per_step": ticks,
        "beliefs": {"s": [[0.5, 0.5]]},
        "min_probability": 1.0,  # Suppress all factor events.
        "accent_threshold": 1.0,
        "surprise": [1.0],
    }
    result = connector.export(CIRGraph(), Options(params=params))
    assert result.outcome.succeeded
    artifact = result.artifact("beliefs.mid")
    assert connector.validate_target(artifact).outcome.succeeded
    events = [event for track in read_smf(artifact.data).tracks for event in track.notes]
    assert [(event[0], event[-1]) for event in events] == [(0, duration)]
