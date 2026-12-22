"""Thin GAME ``PolicyProvider`` adapter over the seven-model registry.

``UnifiedModelProvider`` is the single policy provider injected into the GAME
web UI by ``main/play.py``.  It exposes exactly the seven models recorded in
:mod:`src.integration.model_registry` -- grouped as ``Reproduce (2014)``,
``Deep RL`` and ``Post-Decision TD (500k)`` -- and routes each model to its own
branch provider:

* ``reproduce`` models -> :class:`src.reproduce.serving.policy_provider.RLModelProvider`
* ``deep_rl`` models   -> :class:`src.deep_rl.ui_adapter.DeepRLModelProvider`
* ``post_decision`` models -> :class:`src.post_decision.serving.PostDecisionModelProvider`

This module only coordinates model discovery, selection and inference as the
GAME server's duck-typed ``PolicyProvider``: ``list_models()``,
``select_model(id)`` and ``choose_action(game)``.  It contains no algorithm,
no network structure, no state encoding and never writes a checkpoint.
A missing or unloadable checkpoint is reported as an ``available: false``
descriptor with an ``error`` reason; it never falls back to another model.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Mapping

from .model_registry import (
    GROUPS,
    MODEL_IDS,
    MODEL_SPECS,
    ModelSpec,
    checkpoint_path,
    get_model_spec,
)
from .model_loader import create_branch_providers


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class UnifiedModelProvider:
    """GAME ``PolicyProvider`` exposing the seven registered trained models.

    The registry decides the model list and order.  Branch providers only load
    checkpoints and choose actions, through their public read-only APIs.
    """

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        device: str = "cpu",
        reproduce_checkpoint_dir: str | Path | None = None,
        deep_rl_checkpoint_root: str | Path | None = None,
        post_decision_checkpoint_dir: str | Path | None = None,
        reproduce_provider: Any = None,
        deep_rl_provider: Any = None,
        post_decision_provider: Any = None,
    ) -> None:
        self.project_root = Path(project_root) if project_root is not None else None
        self.device = str(device)
        self._providers: dict[str, Any] = {}
        if reproduce_provider is not None:
            self._providers["reproduce"] = reproduce_provider
        if deep_rl_provider is not None:
            self._providers["deep_rl"] = deep_rl_provider
        if post_decision_provider is not None:
            self._providers["post_decision"] = post_decision_provider
        if (
            reproduce_provider is None
            or deep_rl_provider is None
            or post_decision_provider is None
        ):
            made = create_branch_providers(
                project_root,
                device=device,
                reproduce_checkpoint_dir=reproduce_checkpoint_dir,
                deep_rl_checkpoint_root=deep_rl_checkpoint_root,
                post_decision_checkpoint_dir=post_decision_checkpoint_dir,
            )
            self._providers.setdefault("reproduce", made["reproduce"])
            self._providers.setdefault("deep_rl", made["deep_rl"])
            self._providers.setdefault("post_decision", made["post_decision"])
        self._lock = threading.RLock()
        self._selected_id: str | None = None
        self._selected_model: dict[str, Any] | None = None
        #: Unusable checkpoints / missing files (path + reason) of the latest scan.
        self.skipped: list[dict[str, str]] = []

    # -- discovery ---------------------------------------------------------
    def _branch_snapshot(self) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
        """Call each branch provider's ``list_models()`` once per list_models() call."""
        by_branch: dict[str, dict[str, dict[str, Any]]] = {}
        errors: dict[str, str] = {}
        for branch in ("reproduce", "deep_rl", "post_decision"):
            provider = self._providers[branch]
            try:
                entries = provider.list_models() or []
                by_branch[branch] = {str(item["id"]): dict(item) for item in entries}
            except Exception as exc:  # a broken branch must not hide the other one
                by_branch[branch] = {}
                errors[branch] = f"{type(exc).__name__}: {exc}"
        return by_branch, errors

    def _effective_checkpoint_path(self, spec: ModelSpec) -> Path:
        """Resolve ``spec``'s checkpoint against the branch provider roots in use."""
        fallback = checkpoint_path(spec, self.project_root)
        try:
            if spec.adapter == "reproduce":
                base = getattr(self._providers["reproduce"], "checkpoint_dir", None)
                if base is not None:
                    return Path(base) / Path(spec.checkpoint).name
            elif spec.adapter == "deep_rl":
                base = getattr(self._providers["deep_rl"], "checkpoint_root", None)
                if base is not None:
                    return Path(base) / Path(spec.checkpoint).relative_to("outputs/checkpoints/deep-rl")
            elif spec.adapter == "post_decision":
                provider = self._providers.get("post_decision")
                paths = getattr(provider, "checkpoint_paths", None)
                if isinstance(paths, Mapping):
                    method = spec.id[len("post_decision_"):]
                    path = paths.get(method)
                    if path is not None:
                        return Path(path)
        except (TypeError, ValueError, OSError, KeyError):
            pass
        return fallback


    def _diagnose_missing(
        self,
        spec: ModelSpec,
        branch_models: Mapping[str, Mapping[str, Any]],
        branch_errors: Mapping[str, str],
    ) -> str:
        path = self._effective_checkpoint_path(spec)
        if not path.is_file():
            return f"checkpoint not found: {spec.checkpoint}"
        provider = self._providers[spec.adapter]
        for item in getattr(provider, "skipped", None) or []:
            if not isinstance(item, Mapping):
                continue
            try:
                skipped_path = Path(str(item.get("path", ""))).resolve()
            except OSError:
                skipped_path = None
            if skipped_path is not None and skipped_path == path.resolve():
                return str(item.get("reason") or "checkpoint was skipped by the branch loader")
        if spec.adapter in branch_errors:
            return branch_errors[spec.adapter]
        return f"checkpoint was not recognised by the {spec.adapter} loader: {spec.checkpoint}"

    @staticmethod
    def _base_descriptor(spec: ModelSpec, path: Path) -> dict[str, Any]:
        return {
            "id": spec.id,
            "name": spec.name,
            "group": spec.group,
            "group_order": spec.group_order,
            "algorithm": spec.algorithm,
            "algorithm_label": spec.algorithm_label,
            "method": spec.algorithm,
            "description": spec.description,
            "checkpoint": str(path),
            "path": str(path),
            "registry_checkpoint": spec.checkpoint,
            "adapter": spec.adapter,
            "trained_games": None,
            "eval_games": None,
            "win_rate": None,
            "mean_score": None,
            "std_score": None,
            "max_tile": None,
        }

    def _descriptor_for(self, spec: ModelSpec, branch_models, branch_errors) -> dict[str, Any]:
        path = self._effective_checkpoint_path(spec)
        raw = branch_models.get(spec.adapter, {}).get(spec.id)
        if raw is None:
            reason = self._diagnose_missing(spec, branch_models, branch_errors)
            descriptor = self._base_descriptor(spec, path)
            descriptor.update({"available": False, "error": reason})
            return descriptor
        descriptor = dict(raw)
        available = bool(raw.get("available", True))
        descriptor.update(
            {
                "id": spec.id,
                "name": spec.name,
                "group": spec.group,
                "group_order": spec.group_order,
                "algorithm": spec.algorithm,
                "algorithm_label": spec.algorithm_label,
                "adapter": spec.adapter,
                "registry_checkpoint": spec.checkpoint,
                "available": available,
            }
        )
        descriptor.setdefault("path", str(path))
        descriptor.setdefault("checkpoint", str(path))
        if available:
            descriptor.pop("error", None)
        else:
            descriptor.setdefault("error", "model is unavailable")
        return descriptor

    def list_models(self) -> list[dict[str, Any]]:
        """Return the seven registered model descriptors in registry/group order.

        Models whose checkpoint is missing or rejected by the branch loader are
        still listed, with ``available: false`` and a human-readable ``error``
        reason; the UI must show them as unavailable rather than falling back.
        """
        with self._lock:
            branch_models, branch_errors = self._branch_snapshot()
            descriptors = [
                self._descriptor_for(spec, branch_models, branch_errors) for spec in MODEL_SPECS
            ]
            skipped: list[dict[str, str]] = []
            for branch in ("reproduce", "deep_rl", "post_decision"):
                provider = self._providers[branch]
                for item in getattr(provider, "skipped", None) or []:
                    if isinstance(item, Mapping):
                        skipped.append(
                            {
                                "path": str(item.get("path", "")),
                                "reason": str(item.get("reason", "")),
                            }
                        )
            for descriptor in descriptors:
                if not descriptor.get("available", True):
                    skipped.append(
                        {
                            "path": str(descriptor.get("path", "")),
                            "reason": str(descriptor.get("error", "unavailable")),
                        }
                    )
            self.skipped = skipped
            return descriptors

    # -- selection & inference --------------------------------------------
    def _descriptor_map(self) -> dict[str, dict[str, Any]]:
        return {model["id"]: model for model in self.list_models()}

    def select_model(self, model_id: str) -> dict[str, Any]:
        """Select a registered model; raises ``ValueError``/``RuntimeError`` on failure."""
        with self._lock:
            if not isinstance(model_id, str) or model_id not in MODEL_IDS:
                raise ValueError(
                    f"unknown model id {model_id!r}; available models: {list(MODEL_IDS)}"
                )
            spec = get_model_spec(model_id)
            descriptor = self._descriptor_map().get(model_id)
            if descriptor is None or not descriptor.get("available", True):
                reason = (descriptor or {}).get("error") or "model is not available"
                raise RuntimeError(f"model {model_id!r} is unavailable: {reason}")
            provider = self._providers[spec.adapter]
            try:
                provider.select_model(model_id)
            except Exception as exc:
                raise RuntimeError(
                    f"failed to load model {model_id!r} ({spec.checkpoint}): {exc}"
                ) from exc
            self._selected_id = model_id
            self._selected_model = dict(descriptor)
            return dict(descriptor)

    @property
    def selected_id(self) -> str | None:
        return self._selected_id

    @property
    def selected_model(self) -> dict[str, Any] | None:
        return dict(self._selected_model) if self._selected_model is not None else None

    def choose_action(self, game: Any) -> Any:
        """Return the greedy action for the current board via the selected branch provider."""
        with self._lock:
            if self._selected_id is None:
                available = [model for model in self.list_models() if model.get("available", True)]
                if not available:
                    raise RuntimeError("no RL models are available; check the registry checkpoints")
                self.select_model(available[0]["id"])
            assert self._selected_id is not None
            spec = get_model_spec(self._selected_id)
            provider = self._providers[spec.adapter]
            return provider.choose_action(game)

    def branch_provider(self, branch: str) -> Any:
        """Return the branch provider (diagnostics/tests only)."""
        return self._providers[branch]

    def __repr__(self) -> str:
        return (
            f"UnifiedModelProvider(groups={GROUPS!r}, selected={self._selected_id!r}, "
            f"models={list(MODEL_IDS)!r})"
        )


__all__ = ["UnifiedModelProvider"]
