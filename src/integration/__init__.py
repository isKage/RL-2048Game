"""Thin integration layer shared by the experiment branches.

Only UI-facing model integration lives here -- no algorithm, network, trainer
or branch-specific state encoding:

- :mod:`src.integration.model_registry` -- explicit registry of the seven
  trained models (display name, group, algorithm type, checkpoint path, adapter);
- :mod:`src.integration.model_loader` -- builds each branch's public read-only
  model provider for the registry checkpoint directories;
- :mod:`src.integration.adapters` -- :class:`UnifiedModelProvider`, the thin
  GAME ``PolicyProvider`` that routes the seven registry entries to the three
  branches (``src.reproduce.serving``, ``src.deep_rl.ui_adapter`` and
  ``src.post_decision.serving``).
"""

from __future__ import annotations

from .adapters import UnifiedModelProvider
from .model_registry import (
    GROUPS,
    MODEL_IDS,
    MODEL_SPECS,
    ModelSpec,
    checkpoint_path,
    get_model_spec,
    registry_entries,
)

__all__ = [
    "GROUPS",
    "MODEL_IDS",
    "MODEL_SPECS",
    "ModelSpec",
    "UnifiedModelProvider",
    "checkpoint_path",
    "get_model_spec",
    "registry_entries",
]
