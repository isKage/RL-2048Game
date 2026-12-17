"""RL policy provider plugged into the GAME web UI / HTTP server.

``RLModelProvider`` implements the duck-typed ``PolicyProvider`` protocol of
``GAME.server``:

* :meth:`list_models` -- scan ``outputs/checkpoints/reproduce/*.npz`` (or an explicit
  directory), read only the lightweight metadata of each checkpoint and return
  model descriptors ordered by :data:`config.ALGORITHMS`; corrupt or
  unrecognised files are skipped and reported in :attr:`skipped`;
* :meth:`select_model` -- lazily load (and cache) the checkpoint's weights and
  build the matching :class:`~src.reproduce.agents.ntuple_agent.NtupleAgent`;
* :meth:`choose_action` -- greedily evaluate the legal actions of the current
  live ``GAME`` board and return an ``Action``, without mutating the game.

The evaluation mode is derived from the checkpoint metadata ``algorithm``:
``q-learning`` -> ``"q"`` (four networks), ``td-state`` -> ``"state"``,
``td-afterstate`` -> ``"afterstate"``.  Display names come from
:data:`config.ALGORITHM_LABELS`.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.reproduce import config
from ..agents.ntuple_agent import NtupleAgent, mode_for_algorithm
from src.common.envs.game2048_env import Game2048Env
from ..models.serialization import list_checkpoints, read_checkpoint_metadata


def _optional_int(value: Any) -> int | None:
    """Best-effort conversion to ``int`` (``None`` when absent/invalid)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    """Best-effort conversion to a finite ``float`` (``None`` when absent/invalid/NaN)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _infer_algorithm(metadata: Mapping[str, Any], path: Path) -> str | None:
    """Resolve the canonical algorithm name from metadata, then from the file name."""
    raw = metadata.get("algorithm")
    if isinstance(raw, str):
        candidate = raw.strip().lower().replace("_", "-")
        if candidate in config.ALGORITHMS:
            return candidate
    stem = path.stem.lower()
    for algorithm in config.ALGORITHMS:
        if stem == algorithm or stem.startswith(f"{algorithm}_") or stem.startswith(f"{algorithm}-run"):
            return algorithm
    return None


class RLModelProvider:
    """Policy provider exposing trained n-tuple checkpoints to the GAME UI.

    Parameters
    ----------
    checkpoint_dir:
        Directory containing ``*.npz`` checkpoints; defaults to
        :data:`config.CHECKPOINT_DIR` (``outputs/checkpoints``).  The
        ``cache/`` sub-directory is not scanned.
    algorithms:
        Optional subset of :data:`config.ALGORITHMS` to expose (default: all,
        in :data:`config.ALGORITHMS` order).

    The provider is safe to call from a request handler: :meth:`list_models` is
    read-only and cheap (metadata only), weights are loaded lazily on
    :meth:`select_model` and cached by model id + file signature, and
    :meth:`choose_action` evaluates a *copy* of the live board, so the game
    owned by the server is never mutated.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        algorithms: Iterable[str] | None = None,
    ) -> None:
        self.checkpoint_dir: Path = (
            Path(checkpoint_dir) if checkpoint_dir is not None else Path(config.CHECKPOINT_DIR)
        )
        if algorithms is None:
            self.algorithms: tuple[str, ...] = tuple(config.ALGORITHMS)
        else:
            requested = tuple(algorithms)
            unknown = [name for name in requested if name not in config.ALGORITHMS]
            if unknown:
                raise ValueError(
                    f"unknown algorithm(s) {unknown!r}; expected a subset of {config.ALGORITHMS}"
                )
            # Keep the canonical config order regardless of the caller's order.
            self.algorithms = tuple(name for name in config.ALGORITHMS if name in requested)
        self._selected_id: str | None = None
        self._selected_model: dict[str, Any] | None = None
        #: Files skipped by the latest :meth:`list_models` call (path + reason).
        self.skipped: list[dict[str, str]] = []
        self._scan_cache: dict[Path, tuple[tuple[int, int], dict[str, Any] | None, str | None]] = {}
        self._loaded: dict[str, tuple[tuple[int, int], str, NtupleAgent]] = {}

    # -- model discovery ---------------------------------------------------
    def _scan_checkpoints(self) -> list[tuple[Path, dict[str, Any], str]]:
        """Return ``(path, metadata, algorithm)`` for every usable checkpoint."""
        usable: list[tuple[Path, dict[str, Any], str]] = []
        skipped: list[dict[str, str]] = []
        for path in list_checkpoints(self.checkpoint_dir):
            try:
                stat = path.stat()
                signature = (int(stat.st_mtime_ns), int(stat.st_size))
            except OSError as exc:
                skipped.append({"path": str(path), "reason": f"cannot stat checkpoint: {exc}"})
                continue
            cached = self._scan_cache.get(path)
            if cached is not None and cached[0] == signature:
                metadata, error = cached[1], cached[2]
            else:
                try:
                    metadata = read_checkpoint_metadata(path)
                    error = None
                except Exception as exc:  # corrupt/unreadable checkpoint: skip it
                    metadata = None
                    error = f"{type(exc).__name__}: {exc}"
                self._scan_cache[path] = (signature, metadata, error)
            if error is not None or metadata is None:
                skipped.append({"path": str(path), "reason": error or "unreadable metadata"})
                continue
            algorithm = _infer_algorithm(metadata, path)
            if algorithm is None:
                skipped.append(
                    {
                        "path": str(path),
                        "reason": "cannot determine algorithm from metadata or file name",
                    }
                )
                continue
            if algorithm not in self.algorithms:
                continue
            usable.append((path, metadata, algorithm))
        self.skipped = skipped
        return usable

    def _build_model(
        self,
        path: Path,
        metadata: Mapping[str, Any],
        algorithm: str,
        counts: Mapping[str, int],
    ) -> dict[str, Any]:
        """Build the JSON-friendly model descriptor returned by :meth:`list_models`."""
        label = config.ALGORITHM_LABELS.get(algorithm, algorithm)
        trained_games = _optional_int(metadata.get("trained_games"))
        win_rate = _optional_float(metadata.get("win_rate"))
        mean_score = _optional_float(metadata.get("mean_score"))
        std_score = _optional_float(metadata.get("std_score"))
        max_tile = _optional_int(metadata.get("max_tile"))
        eval_games = _optional_int(metadata.get("eval_games"))
        cpu_time = _optional_float(metadata.get("cpu_time_seconds"))
        run = _optional_int(metadata.get("run"))
        meta_name = metadata.get("name")
        base_name = meta_name.strip() if isinstance(meta_name, str) and meta_name.strip() else label
        if counts.get(algorithm, 1) > 1:
            suffix: list[str] = []
            if run is not None:
                suffix.append(f"run {run:02d}")
            if trained_games is not None:
                suffix.append(f"{trained_games:,} games")
            name = f"{base_name} ({', '.join(suffix)})" if suffix else f"{base_name} ({path.stem})"
        else:
            name = base_name

        description_parts: list[str] = [f"{label} n-tuple model"]
        if trained_games is not None:
            description_parts.append(f"{trained_games:,} training games")
        if win_rate is not None:
            description_parts.append(f"win rate {100.0 * win_rate:.2f}%")
        if mean_score is not None:
            description_parts.append(f"mean score {mean_score:,.1f}")
        if max_tile is not None:
            description_parts.append(f"max tile {max_tile:,}")
        description = " · ".join(description_parts)

        created_at = metadata.get("created_at")
        return {
            "id": path.stem,
            "name": name,
            "label": label,
            "algorithm": algorithm,
            "algorithm_label": label,
            "description": description,
            "trained_games": trained_games,
            "win_rate": win_rate,
            "mean_score": mean_score,
            "std_score": std_score,
            "max_tile": max_tile,
            "eval_games": eval_games,
            "cpu_time_seconds": cpu_time,
            "alpha": _optional_float(metadata.get("alpha")),
            "epsilon": _optional_float(metadata.get("epsilon")),
            "seed": _optional_int(metadata.get("seed")),
            "run": run,
            "created_at": str(created_at) if isinstance(created_at, str) else None,
            "path": str(path),
        }

    def list_models(self) -> list[dict[str, Any]]:
        """Return descriptors of all usable checkpoints, ordered by algorithm.

        Only the metadata JSON of each ``.npz`` is read (no weights), so the
        call is cheap enough for the UI to poll.  Corrupt files and files whose
        algorithm cannot be determined are skipped and listed in
        :attr:`skipped`.  Returns an empty list when the directory is missing or
        contains no usable checkpoints.
        """
        usable = self._scan_checkpoints()
        counts = Counter(algorithm for _, _, algorithm in usable)
        models = [self._build_model(path, metadata, algorithm, counts) for path, metadata, algorithm in usable]
        order = {algorithm: index for index, algorithm in enumerate(config.ALGORITHMS)}
        models.sort(
            key=lambda model: (
                order.get(model["algorithm"], len(order)),
                model["run"] if model["run"] is not None else -1,
                model["id"].lower(),
            )
        )
        return models

    # -- selection & loading -----------------------------------------------
    def _load_agent(self, model: Mapping[str, Any]) -> NtupleAgent:
        """Load (or reuse cached) n-tuple agent for ``model``."""
        path = Path(model["path"])
        algorithm = str(model["algorithm"])
        model_id = str(model["id"])
        try:
            stat = path.stat()
            signature = (int(stat.st_mtime_ns), int(stat.st_size))
        except OSError as exc:
            raise RuntimeError(f"checkpoint for model {model_id!r} is not readable: {path}: {exc}") from exc
        cached = self._loaded.get(model_id)
        if cached is not None and cached[0] == signature and cached[1] == algorithm:
            return cached[2]
        mode = mode_for_algorithm(algorithm)
        try:
            agent = NtupleAgent.from_checkpoint(path, mode=mode, name=str(model["name"]))
        except Exception as exc:
            raise RuntimeError(
                f"failed to load checkpoint {path} for model {model_id!r} "
                f"(algorithm {algorithm!r}): {exc}"
            ) from exc
        self._loaded[model_id] = (signature, algorithm, agent)
        return agent

    def select_model(self, model_id: str) -> dict[str, Any]:
        """Select the model with ``model_id``, lazily loading its checkpoint.

        Returns the model descriptor (same dictionary as :meth:`list_models`).
        Raises :class:`ValueError` when ``model_id`` is unknown and
        :class:`RuntimeError` when the checkpoint exists but cannot be loaded.
        The previously selected model is kept if loading fails.
        """
        models = {model["id"]: model for model in self.list_models()}
        if model_id not in models:
            available = ", ".join(models) if models else "<none>"
            raise ValueError(f"unknown model id {model_id!r}; available models: {available}")
        model = models[model_id]
        self._load_agent(model)
        self._selected_id = model_id
        self._selected_model = dict(model)
        return dict(model)

    @property
    def selected_id(self) -> str | None:
        """Id of the currently selected model (``None`` before selection)."""
        return self._selected_id

    @property
    def selected_model(self) -> dict[str, Any] | None:
        """Descriptor of the currently selected model, or ``None``."""
        return dict(self._selected_model) if self._selected_model is not None else None

    # -- acting ------------------------------------------------------------
    @staticmethod
    def _extract_board(game: Any) -> Any:
        """Return the board to evaluate from a live ``Game2048`` (or a Board)."""
        board = getattr(game, "board", None)
        if board is None and hasattr(game, "to_exponents"):
            board = game
        if board is None:
            raise TypeError(
                "choose_action expects a Game2048-like object with a .board "
                f"attribute (or a Board), got {type(game).__name__}"
            )
        return board

    def choose_action(self, game: Any) -> Any:
        """Return the greedy ``Action`` for the current board of ``game``.

        ``game`` may be a ``GAME.game2048.Game2048`` (the board is copied and
        only read-only queries are used, so the game is never mutated) or a
        ``Board``.  The model is selected automatically to the first available
        one when none has been selected yet.

        Raises :class:`RuntimeError` when no usable model exists and
        :class:`ValueError` when the game is over (no legal actions).
        """
        if self._selected_id is None:
            models = self.list_models()
            if not models:
                raise RuntimeError(
                    f"no RL models available in {self.checkpoint_dir}; "
                    "train or copy a checkpoint .npz there first"
                )
            self.select_model(models[0]["id"])
        assert self._selected_id is not None
        cached = self._loaded.get(self._selected_id)
        if cached is None:  # defensive: selection always loads the agent
            raise RuntimeError(f"model {self._selected_id!r} is not loaded; call select_model() again")
        agent = cached[2]
        board = self._extract_board(game)
        env = Game2048Env.from_board(board)
        return agent.choose_action(env)

    def __repr__(self) -> str:
        return (
            f"RLModelProvider(checkpoint_dir={str(self.checkpoint_dir)!r}, "
            f"algorithms={self.algorithms!r}, selected={self._selected_id!r})"
        )


def get_provider(
    checkpoint_dir: str | Path | None = None,
    algorithms: Iterable[str] | None = None,
) -> RLModelProvider:
    """Create the :class:`RLModelProvider` used by ``main/play.py`` / the GAME server.

    Convenience factory: ``get_provider()`` scans ``config.CHECKPOINT_DIR`` and
    exposes all algorithms in ``config.ALGORITHMS`` order.
    """
    return RLModelProvider(checkpoint_dir=checkpoint_dir, algorithms=algorithms)


__all__ = ["RLModelProvider", "get_provider"]
