"""Serving layer: plug trained RL models into the standalone GAME web UI."""

from __future__ import annotations

from .policy_provider import RLModelProvider, get_provider

__all__ = ["RLModelProvider", "get_provider"]
