"""Planned connectors: manifest only, every method ``unsupported`` (SPEC 23 waves)."""

from __future__ import annotations

from gnn_connector.connectors.base import Connector


class PlannedConnector(Connector):
    """Registered so ``list`` and ``admit`` can plan with it; nothing is implemented."""
