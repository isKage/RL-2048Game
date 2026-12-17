"""Branch loader wiring for the unified UI model registry.

``src.integration.model_registry`` is the single source of truth for *which*
models exist and where their checkpoints live.  This module builds the public
loader/provider of each experiment branch for the registry checkpoint
directories:

* reproduce (2014) -> :class:`src.reproduce.serving.policy_provider.RLModelProvider`
* Deep RL           -> :class:`src.deep_rl.ui_adapter.DeepRLModelProvider`

Both are the branches' public GAME ``PolicyProvider`` implementations and both
only read checkpoints (they never train, never write to ``outputs/`` and never
load a trainer).  This module contains no algorithm, model or state encoding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .model_registry import PROJECT_ROOT


def reproduce_checkpoint_dir(project_root: str | Path | None = None) -> Path:
    """Directory holding the three promoted 2014 checkpoints."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    return root / "outputs" / "checkpoints" / "reproduce"


def deep_rl_checkpoint_root(project_root: str | Path | None = None) -> Path:
    """Root directory holding ``<method>/final.pt`` for the two Deep RL models."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    return root / "outputs" / "checkpoints" / "deep-rl"


def deep_rl_log_root(project_root: str | Path | None = None) -> Path:
    """Deep RL log root (model-card metrics come from ``<method>/run_summary.json``)."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    return root / "outputs" / "logs" / "deep-rl"


def create_reproduce_provider(
    project_root: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> Any:
    """Build the reproduce (2014) branch's public policy provider (read-only)."""
    from src.reproduce.serving.policy_provider import RLModelProvider

    directory = Path(checkpoint_dir) if checkpoint_dir is not None else reproduce_checkpoint_dir(project_root)
    return RLModelProvider(checkpoint_dir=directory)


def create_deep_rl_provider(
    project_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    *,
    device: str = "cpu",
) -> Any:
    """Build the Deep RL branch's public policy provider (read-only, lazy torch)."""
    from src.deep_rl.ui_adapter import DeepRLModelProvider

    root = Path(checkpoint_root) if checkpoint_root is not None else deep_rl_checkpoint_root(project_root)
    return DeepRLModelProvider(
        checkpoint_root=root,
        logs_root=deep_rl_log_root(project_root),
        device=device,
    )


def create_branch_providers(
    project_root: str | Path | None = None,
    *,
    device: str = "cpu",
    reproduce_checkpoint_dir: str | Path | None = None,
    deep_rl_checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return ``{"reproduce": provider, "deep_rl": provider}`` for the registry."""
    return {
        "reproduce": create_reproduce_provider(
            project_root, checkpoint_dir=reproduce_checkpoint_dir
        ),
        "deep_rl": create_deep_rl_provider(
            project_root, checkpoint_root=deep_rl_checkpoint_root, device=device
        ),
    }


__all__ = [
    "create_branch_providers",
    "create_deep_rl_provider",
    "create_reproduce_provider",
    "deep_rl_checkpoint_root",
    "deep_rl_log_root",
    "reproduce_checkpoint_dir",
]
