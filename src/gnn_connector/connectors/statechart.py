"""Compatibility shim: the statechart service lives in :mod:`gnn_connector.cir.statechart`."""

from __future__ import annotations

from gnn_connector.cir.statechart import (
    SAFE,
    ParsedStates,
    Region,
    Statechart,
    action_ids,
    state_ids,
    view_loss,
)

__all__ = ["SAFE", "ParsedStates", "Region", "Statechart", "action_ids", "state_ids", "view_loss"]
