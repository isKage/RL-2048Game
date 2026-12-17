"""Deep RL ``PolicyProvider`` for the existing GAME 2048 web UI.

This is the only bridge between the Deep RL extension and ``GAME/``.  It
implements the duck-typed ``GAME.server.PolicyProvider`` protocol:

* :meth:`DeepRLModelProvider.list_models` -- discover ``final.pt`` checkpoints
  under a checkpoint root (default ``outputs/checkpoints/deep-rl``) and return
  UI-friendly model descriptors;
* :meth:`DeepRLModelProvider.select_model` -- lazily load the checkpoint's
  inference weights with the matching FC-CNN agent and remember the selection;
* :meth:`DeepRLModelProvider.choose_action` -- read the live board and its legal
  actions, ask the selected agent for a greedy action (``epsilon = 0``, seeded
  tie-break) and return its integer action id.

Design notes
------------
* **Inference only.**  Only ``agents``, ``interfaces``, ``checkpoint`` and the
  torch-free ``config_io`` helpers are imported.  Trainers, replay buffers and
  optimizers are never touched, so the UI never starts training machinery.
* **Lazy loading.**  Listing models reads at most ``run_summary.json`` and (when
  no summary exists) checkpoint metadata; weights are loaded on the first
  ``select_model`` / ``choose_action`` call and cached by file signature.
* **Read-only.**  ``choose_action`` only reads ``game.board`` and the legal
  actions.  The agent builds a ``BoardObservation`` from the board's exponents,
  so the live game, its score/moves counters and its RNG are never modified.
* **Explicit failures.**  A checkpoint whose metadata cannot be read is skipped
  and recorded in :attr:`skipped`; a checkpoint that cannot be loaded raises a
  clear ``RuntimeError`` -- the adapter never falls back to a random action.
* **Action ids** follow the existing GAME / 2014 mapping, never reordered:
  ``UP = 0, RIGHT = 1, DOWN = 2, LEFT = 3``.

The module-level :func:`create_provider` factory is what
``python main/play.py --provider src.deep_rl.ui_adapter:create_provider`` (or
``python main/play_deep_rl.py``) uses.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import METHOD_DOUBLE_DQN, METHOD_TD_AFTERSTATE, METHODS
from .agents import (
    FCCNNDoubleDQNAgent,
    FCCNNTDAfterstateAgent,
    load_inference_state,
)
from .checkpoint import load_checkpoint
from .config_io import PROJECT_ROOT, method_short_name
from .interfaces import BoardObservation

__all__ = [
    "DEFAULT_CHECKPOINT_ROOT",
    "DEFAULT_DEVICE",
    "DEFAULT_LOGS_ROOT",
    "CHECKPOINT_ROOT_ENV",
    "DeepRLModelProvider",
    "create_provider",
    "resolve_checkpoint_root",
]

#: Default checkpoint root (project-root relative, independent of the CWD).
DEFAULT_CHECKPOINT_ROOT: Path = PROJECT_ROOT / "outputs" / "checkpoints" / "deep-rl"
#: Default log root that holds ``<method>/run_summary.json`` for model cards.
DEFAULT_LOGS_ROOT: Path = PROJECT_ROOT / "outputs" / "logs" / "deep-rl"
#: Optional override read by the zero-argument :func:`create_provider` factory
#: (used by ``main/play.py --provider src.deep_rl.ui_adapter:create_provider``).
CHECKPOINT_ROOT_ENV = "DEEP_RL_CHECKPOINT_ROOT"
#: The UI evaluates one board at a time; CPU inference keeps loading cheap and
#: deterministic and avoids initialising CUDA just to serve the browser game.
DEFAULT_DEVICE = "cpu"

_DISPLAY_NAMES: dict[str, str] = {
    METHOD_TD_AFTERSTATE: "FC-CNN+TD-Afterstate",
    METHOD_DOUBLE_DQN: "FC-CNN+Double DQN",
}
_BASE_DESCRIPTIONS: dict[str, str] = {
    METHOD_TD_AFTERSTATE: (
        "FC-CNN + Global Embedding; greedy 1-ply TD-afterstate value network (no search)"
    ),
    METHOD_DOUBLE_DQN: (
        "FC-CNN + Global Embedding; Double DQN Q-network with masked greedy selection (epsilon=0)"
    ),
}
_AGENT_CLASSES: dict[str, type] = {
    METHOD_TD_AFTERSTATE: FCCNNTDAfterstateAgent,
    METHOD_DOUBLE_DQN: FCCNNDoubleDQNAgent,
}
#: Method names / aliases accepted in checkpoint metadata, run summaries and
#: run directory names.  Keys are lower-case with ``-`` and spaces normalised to
#: ``_``; the 2014 algorithms (``q-learning``, ``td-state``, ``td-afterstate``
#: *without* the FC-CNN prefix) are deliberately **not** mapped here: this
#: adapter only serves the two Deep RL methods.
_METHOD_ALIASES: dict[str, str] = {
    "fc_cnn_td_afterstate": METHOD_TD_AFTERSTATE,
    "td_afterstate": METHOD_TD_AFTERSTATE,
    "fc_cnn_td_afterstate_agent": METHOD_TD_AFTERSTATE,
    "fc_cnn_double_dqn": METHOD_DOUBLE_DQN,
    "double_dqn": METHOD_DOUBLE_DQN,
    "ddqn": METHOD_DOUBLE_DQN,
    "fc_cnn_ddqn": METHOD_DOUBLE_DQN,
}

_MISSING = object()


class _SkipCheckpoint(Exception):
    """Internal: a discovered checkpoint is unusable; the message is the reason."""


# --------------------------------------------------------------------------- #
# Small value helpers
# --------------------------------------------------------------------------- #
def _optional_int(value: Any) -> int | None:
    """Best-effort conversion to ``int`` (``None`` when absent/invalid)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    """Best-effort conversion to a finite ``float`` (``None`` when invalid)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _file_signature(path: Path) -> tuple[int, int] | None:
    """``(mtime_ns, size)`` used to invalidate cached agents; ``None`` if unreadable."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return int(stat.st_mtime_ns), int(stat.st_size)


# --------------------------------------------------------------------------- #
# Method / metadata resolution
# --------------------------------------------------------------------------- #
def _normalise_method(value: Any) -> str | None:
    """Map a method / algorithm / directory name to one of the two Deep RL methods."""
    if not isinstance(value, str):
        return None
    key = value.strip().lower()
    if not key:
        return None
    key = re.sub(r"[\s\-]+", "_", key)
    key = re.sub(r"_+", "_", key).strip("_")
    mapped = _METHOD_ALIASES.get(key)
    if mapped is not None:
        return mapped
    # Tolerant fallbacks for display strings such as "FC-CNN + TD-Afterstate".
    if "afterstate" in key and ("td" in key or "cnn" in key):
        return METHOD_TD_AFTERSTATE
    if "double" in key and "dqn" in key:
        return METHOD_DOUBLE_DQN
    return None


def _method_from_path(path: Path) -> str | None:
    """Infer the method from the run directory name or the checkpoint file name."""
    names: list[str] = []
    if path.name.lower() != "final.pt":
        names.append(path.stem)
    if path.parent.name:
        names.append(path.parent.name)
    for name in names:
        method = _normalise_method(name)
        if method is not None:
            return method
    for name in names:
        lowered = name.lower()
        for method in METHODS:
            if method in lowered:
                return method
    return None


def _probe_checkpoint_metadata(path: Path) -> dict[str, Any]:
    """Read card metadata from a checkpoint without constructing an inference agent.

    ``agents.common.load_inference_state`` exposes the inference-relevant
    entries (method, algorithm, training_games, env_steps, config and
    ``final_metrics``); checkpoints store a few additional card fields at the
    top level (notably ``eval_games``) that the inference helper omits.  If the
    eval count is not available from the returned state, re-read the raw payload
    via ``checkpoint.load_checkpoint`` and recover those fields.  Either way
    this uses only the lightweight inference/checkpoint modules -- never the
    trainer, optimizer or replay buffer.
    """
    state = load_inference_state(str(path))
    summary = state.get("summary")
    has_eval_games = state.get("eval_games") is not None or (
        isinstance(summary, Mapping) and summary.get("eval_games") is not None
    )
    if not has_eval_games:
        try:
            payload = load_checkpoint(str(path), map_location="cpu")
        except Exception:  # pragma: no cover - metadata probe already validated the file
            payload = None
        if isinstance(payload, Mapping):
            for key in ("eval_games", "final_metrics", "extra", "created_at", "saved_at"):
                if state.get(key) is None and payload.get(key) is not None:
                    state[key] = payload[key]
    return state


def _checkpoint_container_error(path: Path) -> str | None:
    """Cheap structural check: return an error string unless ``path`` is a torch zip.

    ``torch.save`` writes a zip archive containing ``<prefix>/data.pkl``.  Reading
    only the central directory (no tensor data, no unpickling) lets
    :meth:`DeepRLModelProvider.list_models` skip obviously corrupt / truncated
    checkpoints even when a valid ``run_summary.json`` sits next to them.  A
    structurally valid archive with bad contents is still caught later by the
    real ``from_checkpoint`` load, which raises a clear ``RuntimeError``.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (OSError, zipfile.BadZipFile) as exc:
        return f"not a readable torch checkpoint archive ({type(exc).__name__}: {exc})"
    if any(name == "data.pkl" or name.endswith("/data.pkl") for name in names):
        return None
    return "not a torch checkpoint archive (missing data.pkl)"


def _method_from_metadata(metadata: Any) -> str | None:
    """Resolve the method from a run summary / checkpoint metadata mapping."""
    if not isinstance(metadata, Mapping):
        return None
    for key in ("method", "algorithm", "algo"):
        method = _normalise_method(metadata.get(key))
        if method is not None:
            return method
    config = _mapping(metadata.get("config"))
    for section, key in (("experiment", "method"), ("training", "algorithm")):
        method = _normalise_method(_mapping(config.get(section)).get(key))
        if method is not None:
            return method
    return None


def _run_key(path: Path) -> str:
    """Stable name of the run a checkpoint belongs to.

    ``<root>/<method>/final.pt`` -> ``<method>``; a top-level ``<root>/foo.pt``
    -> ``foo``.
    """
    if path.name.lower() == "final.pt":
        return path.parent.name or path.stem
    return path.stem


def _run_label(run_key: str) -> str:
    """Human-readable run qualifier used only when a method has several runs."""
    return run_key if run_key else "run"


def _sanitise_id(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return cleaned or "run"


# --------------------------------------------------------------------------- #
# Metadata extraction (run_summary.json + checkpoint metadata)
# --------------------------------------------------------------------------- #
def _metadata_layers(*sources: Any) -> list[Mapping[str, Any]]:
    """Flatten the likely metric tables of a run summary / checkpoint payload.

    The first layer wins in :func:`_lookup`.  For ``run_summary.json`` the
    canonical location is ``final_metrics``; a few common aliases
    (``evaluation``, ``final_evaluation``, ``metrics``, ``extra.final_metrics``,
    the last row of ``progress_rows`` and finally the top level) are accepted
    so the adapter tolerates small schema changes without failing.
    """
    layers: list[Mapping[str, Any]] = []
    seen: set[int] = set()

    def add(value: Any) -> None:
        if not isinstance(value, Mapping) or id(value) in seen:
            return
        seen.add(id(value))
        layers.append(value)

    for source in sources:
        if not isinstance(source, Mapping):
            continue
        for key in (
            "final_metrics",
            "final_evaluation",
            "evaluation",
            "evaluation_metrics",
            "metrics",
            "summary",
        ):
            add(source.get(key))
        final_evaluation = source.get("final_evaluation")
        if isinstance(final_evaluation, Mapping):
            add(final_evaluation.get("final_metrics"))
            add(final_evaluation.get("metrics"))
        extra = source.get("extra")
        if isinstance(extra, Mapping):
            add(extra)
            add(extra.get("final_metrics"))
            add(extra.get("evaluation"))
        rows = source.get("progress_rows") or source.get("training_progress")
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and rows:
            add(rows[-1])
        add(source)
    return layers


def _lookup(layers: Sequence[Mapping[str, Any]], *keys: str) -> Any:
    for layer in layers:
        for key in keys:
            value = layer.get(key, _MISSING)
            if value is not _MISSING and value is not None:
                return value
    return None


def _first_text(layers: Sequence[Mapping[str, Any]], *keys: str) -> str | None:
    for layer in layers:
        for key in keys:
            value = layer.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _extract_metrics(summary: Any, checkpoint_meta: Any) -> dict[str, Any]:
    """Extract UI card metrics from a run summary and/or checkpoint metadata.

    ``run_summary.json`` fields take precedence; checkpoint metadata fills the
    gaps.  Every missing or malformed value becomes ``None``.
    """
    sources = [source for source in (summary, checkpoint_meta) if isinstance(source, Mapping)]
    layers = _metadata_layers(*sources)

    # Only measured / recorded values are shown on the cards; if a field is
    # absent from both the run summary and the checkpoint metadata it stays
    # ``None`` (the UI simply hides that metric).  In particular, configured
    # budgets in ``config.experiment`` are not presented as measured results.
    trained_games = _optional_int(
        _lookup(layers, "trained_games", "training_games", "train_games", "trained_episodes")
    )
    eval_games = _optional_int(
        _lookup(layers, "eval_games", "evaluation_games", "n_eval_games", "eval_episodes")
    )

    win_rate = _optional_float(
        _lookup(layers, "win_rate", "winning_rate", "winning_rate_mean", "winrate")
    )
    mean_score = _optional_float(
        _lookup(
            layers,
            "mean_score",
            "mean_total_score",
            "avg_score",
            "average_score",
            "avg_total_score",
            "score_mean",
        )
    )
    std_score = _optional_float(_lookup(layers, "std_score", "std_total_score", "score_std"))
    max_tile = _optional_int(_lookup(layers, "max_tile", "max_tile_mean"))
    win_rate_low = _optional_float(
        _lookup(layers, "winning_rate_ci_low", "win_rate_ci_low")
    )
    win_rate_high = _optional_float(
        _lookup(layers, "winning_rate_ci_high", "win_rate_ci_high")
    )
    mean_score_low = _optional_float(
        _lookup(
            layers,
            "mean_total_score_ci_low",
            "mean_score_ci_low",
            "score_ci_low",
        )
    )
    mean_score_high = _optional_float(
        _lookup(
            layers,
            "mean_total_score_ci_high",
            "mean_score_ci_high",
            "score_ci_high",
        )
    )
    env_steps = _optional_int(_lookup(layers, "env_steps", "total_env_steps"))
    n_train_runs = _optional_int(
        _lookup(layers, "n_train_runs", "training_runs", "num_train_runs")
    )
    created_at = _first_text(
        layers, "finished_at", "completed_at", "created_at", "saved_at"
    )

    return {
        "trained_games": trained_games,
        "eval_games": eval_games,
        "win_rate": win_rate,
        "mean_score": mean_score,
        "std_score": std_score,
        "max_tile": max_tile,
        "win_rate_ci_low": win_rate_low,
        "win_rate_ci_high": win_rate_high,
        "mean_score_ci_low": mean_score_low,
        "mean_score_ci_high": mean_score_high,
        "env_steps": env_steps,
        "n_train_runs": n_train_runs,
        "created_at": created_at,
    }


def _build_description(method: str, metrics: Mapping[str, Any]) -> str:
    parts: list[str] = [_BASE_DESCRIPTIONS.get(method, f"Deep RL model ({method})")]
    trained_games = metrics.get("trained_games")
    if trained_games is not None:
        parts.append(f"{int(trained_games):,} training games")
    eval_games = metrics.get("eval_games")
    if eval_games is not None:
        parts.append(f"evaluated on {int(eval_games):,} games")
    win_rate = metrics.get("win_rate")
    if win_rate is not None:
        parts.append(f"win rate {100.0 * float(win_rate):.2f}%")
    mean_score = metrics.get("mean_score")
    if mean_score is not None:
        parts.append(f"mean score {float(mean_score):,.1f}")
    return " · ".join(parts)


# --------------------------------------------------------------------------- #
# Provider
# --------------------------------------------------------------------------- #
class DeepRLModelProvider:
    """GAME ``PolicyProvider`` exposing Deep RL ``final.pt`` checkpoints.

    Parameters
    ----------
    checkpoint_root:
        Checkpoint root directory (scans ``<root>/*/final.pt`` and
        ``<root>/*.pt``), a single ``.pt`` file, or a run directory containing
        ``final.pt``.  ``None`` selects ``DEEP_RL_CHECKPOINT_ROOT`` when set,
        otherwise :data:`DEFAULT_CHECKPOINT_ROOT` (``outputs/checkpoints/deep-rl``
        under the project root).
    device:
        Torch device used for inference (default ``"cpu"``).
    logs_root:
        Optional directory containing ``<method>/run_summary.json``.  When not
        given, the adapter looks next to the checkpoint and, for checkpoints
        below a ``checkpoints/`` directory, in the sibling ``logs/deep-rl``
        directory (the canonical ``outputs/logs/deep-rl`` layout).

    Notes
    -----
    * :meth:`list_models` never raises for a missing root or a broken
      checkpoint; unusable files are reported in :attr:`skipped`.
    * :meth:`select_model` raises ``ValueError`` for an unknown id and
      ``RuntimeError`` when the checkpoint cannot be loaded; the previously
      selected model is kept when loading fails.
    * :meth:`choose_action` auto-selects the first available model when none is
      selected and raises ``RuntimeError`` when no usable model exists.  A
      terminal board (no legal actions) raises ``ValueError``.
    """

    def __init__(
        self,
        checkpoint_root: str | os.PathLike[str] | None = None,
        *,
        device: str = DEFAULT_DEVICE,
        logs_root: str | os.PathLike[str] | None = None,
        checkpoint_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if checkpoint_root is not None and checkpoint_dir is not None:
            if resolve_checkpoint_root(checkpoint_root) != resolve_checkpoint_root(checkpoint_dir):
                raise ValueError(
                    "checkpoint_root and checkpoint_dir point to different paths; pass only one of them"
                )
        explicit_root = checkpoint_root if checkpoint_root is not None else checkpoint_dir
        self.checkpoint_root: Path = resolve_checkpoint_root(explicit_root)
        self.device: str = str(device)
        self.logs_root: Path | None = (
            Path(logs_root).expanduser().resolve() if logs_root is not None else None
        )
        self._lock = threading.RLock()
        self._selected_id: str | None = None
        self._selected_model: dict[str, Any] | None = None
        # model id -> (file signature, method, loaded inference agent)
        self._loaded: dict[str, tuple[tuple[int, int], str, Any]] = {}
        # checkpoint path -> (file signature, failure reason) discovered while loading
        self._load_failures: dict[Path, tuple[tuple[int, int] | None, str]] = {}
        #: Checkpoints skipped by the latest scan / failed loads (``path`` + ``reason``).
        self.skipped: list[dict[str, str]] = []

    # -- model discovery ---------------------------------------------------
    def _discover_checkpoint_paths(self) -> list[Path]:
        """Return every candidate ``.pt`` checkpoint path, de-duplicated."""
        root = self.checkpoint_root
        paths: list[Path] = []
        seen: set[Path] = set()

        def add(path: Path) -> None:
            if path.suffix.lower() != ".pt":
                return
            try:
                resolved = path.resolve()
            except OSError:  # pragma: no cover - exotic path
                resolved = path
            if resolved in seen or not resolved.is_file():
                return
            seen.add(resolved)
            paths.append(resolved)

        if root.is_file():
            add(root)
            return paths
        if not root.is_dir():
            return paths
        for path in sorted(root.glob("*/final.pt")):
            add(path)
        for path in sorted(root.glob("*.pt")):
            add(path)
        return paths

    def _derived_logs_root(self, start: Path) -> Path | None:
        """Derive ``<prefix>/logs/deep-rl`` from ``<prefix>/checkpoints/...`` paths."""
        try:
            parts = start.resolve().parts
        except OSError:  # pragma: no cover - exotic path
            parts = start.parts
        for index in range(len(parts) - 1, -1, -1):
            if str(parts[index]).lower() == "checkpoints":
                candidate = Path(*parts[:index]) / "logs" / "deep-rl"
                if candidate.is_dir():
                    return candidate
        return None

    def _logs_roots_for(self, start: Path) -> list[Path]:
        roots: list[Path] = []
        if self.logs_root is not None:
            roots.append(self.logs_root)
        derived = self._derived_logs_root(start)
        if derived is not None and derived not in roots:
            roots.append(derived)
        return roots

    def _summary_candidates(
        self, path: Path, run_key: str, method_hint: str | None
    ) -> list[Path]:
        keys: list[str] = []
        for key in (method_hint, run_key, path.parent.name):
            if key and key not in keys:
                keys.append(key)
        candidates: list[Path] = [path.parent / "run_summary.json"]
        for logs_root in self._logs_roots_for(path.parent):
            for key in keys:
                candidates.append(logs_root / key / "run_summary.json")
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            try:
                marker = str(candidate.resolve()).lower()
            except OSError:  # pragma: no cover - exotic path
                marker = str(candidate).lower()
            if marker in seen:
                continue
            seen.add(marker)
            unique.append(candidate)
        return unique

    def _read_summary(
        self, path: Path, run_key: str, method_hint: str | None
    ) -> tuple[dict[str, Any] | None, Path | None]:
        """Read the first valid ``run_summary.json`` candidate (``None`` if absent)."""
        for candidate in self._summary_candidates(path, run_key, method_hint):
            if not candidate.is_file():
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeError):
                continue
            if isinstance(data, Mapping):
                return dict(data), candidate
        return None, None

    def _describe_checkpoint(self, path: Path) -> dict[str, Any]:
        """Read metadata for one checkpoint; raise :class:`_SkipCheckpoint` if unusable."""
        container_error = _checkpoint_container_error(path)
        if container_error is not None:
            raise _SkipCheckpoint(f"cannot read checkpoint metadata: {container_error}")
        run_key = _run_key(path)
        method_hint = _method_from_path(path)
        summary, summary_path = self._read_summary(path, run_key, method_hint)
        method = _method_from_metadata(summary) or method_hint
        checkpoint_meta: Mapping[str, Any] | None = None

        # Probe checkpoint metadata only when a summary cannot supply both the
        # method and the metrics.  A trained run always has run_summary.json, so
        # launching the UI does not load multi-GB replay buffers from final.pt.
        if summary is None or method is None:
            try:
                state = _probe_checkpoint_metadata(path)
            except Exception as exc:  # corrupt / truncated / not a torch checkpoint
                raise _SkipCheckpoint(
                    f"cannot read checkpoint metadata: {type(exc).__name__}: {exc}"
                ) from exc
            checkpoint_meta = state
            method = method or _method_from_metadata(state) or _method_from_path(path)
            if summary is None:
                summary, summary_path = self._read_summary(path, run_key, method)
                if summary is not None:
                    method = _method_from_metadata(summary) or method

        if method is None:
            raise _SkipCheckpoint(
                "cannot determine Deep RL method from run_summary.json, checkpoint metadata "
                "or directory name"
            )
        if method not in METHODS:
            raise _SkipCheckpoint(
                f"unsupported Deep RL method {method!r}; expected one of {METHODS}"
            )

        metrics = _extract_metrics(summary, checkpoint_meta)
        return {
            "path": path,
            "method": method,
            "run_key": run_key,
            "summary_path": summary_path,
            "metrics": metrics,
        }

    def _add_skipped(self, path: Path, reason: str) -> None:
        text_path = str(path)
        for item in self.skipped:
            if item.get("path") == text_path:
                if reason and reason != item.get("reason"):
                    item["reason"] = reason
                return
        self.skipped.append({"path": text_path, "reason": reason})

    def _scan_entries(self) -> list[dict[str, Any]]:
        """Scan checkpoints, collecting metadata and skipped-file diagnostics."""
        skipped: list[dict[str, str]] = []
        entries: list[dict[str, Any]] = []
        for path in self._discover_checkpoint_paths():
            signature = _file_signature(path)
            failure = self._load_failures.get(path)
            if failure is not None:
                if failure[0] == signature:
                    skipped.append({"path": str(path), "reason": failure[1]})
                    continue
                # The file changed since the failed load: give it another chance.
                self._load_failures.pop(path, None)
            try:
                entry = self._describe_checkpoint(path)
            except _SkipCheckpoint as exc:
                skipped.append({"path": str(path), "reason": str(exc)})
                continue
            except Exception as exc:  # defensive: a broken file must not break the model list
                skipped.append(
                    {
                        "path": str(path),
                        "reason": f"failed to inspect checkpoint: {type(exc).__name__}: {exc}",
                    }
                )
                continue
            entries.append(entry)
        self.skipped = skipped
        return entries

    def _finalise_models(self, entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Assign unique, stable ids/names and turn entries into UI descriptors."""
        order = {method: index for index, method in enumerate(METHODS)}
        groups: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            groups.setdefault(str(entry["method"]), []).append(entry)

        models: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for method in METHODS:
            group = groups.get(method, [])
            group = sorted(
                group,
                key=lambda item: (
                    0 if item["run_key"] == method else 1,
                    str(item["run_key"]).lower(),
                    str(item["path"]).lower(),
                ),
            )
            display = _DISPLAY_NAMES.get(method) or method_short_name(method)
            for index, entry in enumerate(group):
                run_key = str(entry["run_key"])
                if len(group) == 1 or (index == 0 and run_key == method):
                    base_id = method
                else:
                    base_id = f"{method}__{_sanitise_id(run_key)}"
                model_id = base_id
                suffix = 2
                while model_id in used_ids:
                    model_id = f"{base_id}__{suffix}"
                    suffix += 1
                used_ids.add(model_id)

                if len(group) == 1:
                    name = display
                elif run_key == method:
                    name = display
                else:
                    name = f"{display} ({_run_label(run_key)})"

                metrics = entry["metrics"]
                models.append(
                    {
                        "id": model_id,
                        "name": name,
                        "label": display,
                        "algorithm": method,
                        "algorithm_label": display,
                        "method": method,
                        "description": _build_description(method, metrics),
                        "trained_games": metrics.get("trained_games"),
                        "eval_games": metrics.get("eval_games"),
                        "win_rate": metrics.get("win_rate"),
                        "mean_score": metrics.get("mean_score"),
                        "std_score": metrics.get("std_score"),
                        "max_tile": metrics.get("max_tile"),
                        "win_rate_ci_low": metrics.get("win_rate_ci_low"),
                        "win_rate_ci_high": metrics.get("win_rate_ci_high"),
                        "mean_score_ci_low": metrics.get("mean_score_ci_low"),
                        "mean_score_ci_high": metrics.get("mean_score_ci_high"),
                        "n_train_runs": metrics.get("n_train_runs"),
                        "env_steps": metrics.get("env_steps"),
                        "created_at": metrics.get("created_at"),
                        "checkpoint": str(entry["path"]),
                        "path": str(entry["path"]),
                        "run_key": run_key,
                        "summary_path": (
                            str(entry["summary_path"]) if entry["summary_path"] else None
                        ),
                    }
                )

        models.sort(
            key=lambda model: (
                order.get(str(model["algorithm"]), len(order)),
                str(model["run_key"]).lower(),
                str(model["id"]).lower(),
            )
        )
        return models

    def list_models(self) -> list[dict[str, Any]]:
        """Return descriptors for all usable Deep RL checkpoints (never raises).

        The list is ordered by method (FC-CNN+TD-Afterstate, FC-CNN+Double DQN)
        then by run name / id.  Only metadata is read here: no agent is created
        and no model weights are loaded.  Unusable checkpoints are skipped and
        reported in :attr:`skipped`; a missing root yields an empty list.
        """
        with self._lock:
            try:
                entries = self._scan_entries()
                return self._finalise_models(entries)
            except Exception as exc:  # pragma: no cover - defensive wiring
                self._add_skipped(
                    self.checkpoint_root,
                    f"model discovery failed: {type(exc).__name__}: {exc}",
                )
                return []

    # -- selection & lazy loading ------------------------------------------
    def _load_agent(self, model: Mapping[str, Any]) -> Any:
        """Load (or reuse) the inference-only agent for ``model``.

        Raises :class:`RuntimeError` with a clear message when the checkpoint
        cannot be read or does not match its declared method/architecture.
        """
        path = Path(str(model["checkpoint"]))
        model_id = str(model["id"])
        method = str(model["method"])
        signature = _file_signature(path)
        if signature is None:
            reason = f"checkpoint for model {model_id!r} is not readable: {path}"
            self._load_failures[path] = (None, reason)
            self._add_skipped(path, reason)
            raise RuntimeError(reason)

        cached = self._loaded.get(model_id)
        if cached is not None and cached[0] == signature and cached[1] == method:
            return cached[2]

        agent_cls = _AGENT_CLASSES.get(method)
        if agent_cls is None:
            raise RuntimeError(
                f"no inference agent registered for Deep RL method {method!r} (model {model_id!r})"
            )
        try:
            agent = agent_cls.from_checkpoint(str(path), device=self.device)
        except Exception as exc:
            reason = (
                f"failed to load checkpoint {path} for model {model_id!r} ({method}): "
                f"{type(exc).__name__}: {exc}"
            )
            self._load_failures[path] = (signature, reason)
            self._add_skipped(path, reason)
            raise RuntimeError(reason) from exc

        self._load_failures.pop(path, None)
        self._loaded[model_id] = (signature, method, agent)
        return agent

    def _skipped_model_error(self, model_id: str) -> str | None:
        """Explain a load failure when ``model_id`` names a skipped checkpoint."""
        for item in self.skipped:
            path = Path(item.get("path", ""))
            method = _method_from_path(path)
            if method is None:
                continue
            run_key = _run_key(path)
            candidate_ids = {method, f"{method}__{_sanitise_id(run_key)}"}
            if model_id in candidate_ids:
                reason = item.get("reason") or "unusable checkpoint"
                return (
                    f"failed to load model {model_id!r}: checkpoint {path} was skipped "
                    f"({reason})"
                )
        return None

    def select_model(self, model_id: str) -> dict[str, Any]:
        """Select ``model_id`` and lazily load its checkpoint weights.

        Returns the model descriptor (same dictionary shape as
        :meth:`list_models`).  Raises ``ValueError`` for an unknown id and
        ``RuntimeError`` if the checkpoint cannot be loaded; the previously
        selected model (if any) is kept when loading fails.  Requesting the id
        of a checkpoint that was skipped as unusable also raises
        ``RuntimeError`` with the skip reason (instead of a bare "unknown id").
        """
        with self._lock:
            models = self.list_models()
            by_id = {model["id"]: model for model in models}
            if not isinstance(model_id, str) or model_id not in by_id:
                if isinstance(model_id, str):
                    skipped_error = self._skipped_model_error(model_id)
                    if skipped_error is not None:
                        raise RuntimeError(skipped_error)
                available = ", ".join(by_id) if by_id else "<none>"
                raise ValueError(
                    f"unknown Deep RL model id {model_id!r}; available models: {available}"
                )
            model = by_id[model_id]
            self._load_agent(model)  # raises RuntimeError before touching selection
            self._selected_id = model_id
            self._selected_model = dict(model)
            return dict(model)

    @property
    def checkpoint_dir(self) -> Path:
        """Alias for :attr:`checkpoint_root` (matches ``RLModelProvider`` naming)."""
        return self.checkpoint_root

    @property
    def selected_id(self) -> str | None:
        """Id of the currently selected model (``None`` before selection)."""
        return self._selected_id

    @property
    def selected_model(self) -> dict[str, Any] | None:
        """Descriptor of the currently selected model, or ``None``."""
        return dict(self._selected_model) if self._selected_model is not None else None

    @property
    def loaded_ids(self) -> tuple[str, ...]:
        """Ids whose checkpoint weights are currently loaded (diagnostics/tests)."""
        return tuple(self._loaded)

    # -- acting ------------------------------------------------------------
    @staticmethod
    def _extract_board(game: Any) -> Any:
        """Return the board to evaluate from a live ``Game2048`` (or a ``Board``)."""
        board = getattr(game, "board", None)
        if board is None and hasattr(game, "to_exponents") and hasattr(game, "legal_actions"):
            board = game
        if board is None or not hasattr(board, "to_exponents"):
            raise TypeError(
                "choose_action expects a Game2048-like object with a .board attribute "
                f"(or a GAME Board), got {type(game).__name__}"
            )
        return board

    @staticmethod
    def _legal_actions(game: Any, board: Any) -> list[int]:
        """Read the legal action ids without mutating anything.

        Prefers ``game.legal_actions()`` when present (the live game is the
        authority on what can be played) and otherwise falls back to
        ``game.board.legal_actions()``.  ``GAME.game2048.Action`` is an
        ``IntEnum``, so ``int(action)`` is 0..3 in the existing UP/RIGHT/DOWN/LEFT
        order.
        """
        source = getattr(game, "legal_actions", None)
        if not callable(source):
            source = getattr(board, "legal_actions", None)
        if not callable(source):
            raise TypeError(
                "choose_action expects game.legal_actions() or board.legal_actions() to be callable"
            )
        raw = source()
        if raw is None:
            return []
        try:
            return [int(action) for action in raw]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"legal_actions() returned non-integer actions: {raw!r}") from exc

    def choose_action(self, game: Any) -> int:
        """Return the greedy integer action id for the current board of ``game``.

        The live game is only read: ``game.board`` -> ``BoardObservation`` and the
        legal action ids are passed to the selected agent's ``select_action``
        (epsilon = 0, seeded tie-break).  The result is validated against the
        legal set before it is returned.

        Raises
        ------
        RuntimeError
            No usable model exists, or the selected model failed / returned an
            action outside the legal set.
        ValueError
            The game has no legal actions (it is over).
        TypeError
            ``game`` does not look like a GAME ``Game2048`` / ``Board``.
        """
        with self._lock:
            if self._selected_id is None:
                models = self.list_models()
                if not models:
                    detail = ""
                    if self.skipped:
                        shown = "; ".join(
                            f"{Path(item['path']).name}: {item['reason']}"
                            for item in self.skipped[:3]
                        )
                        detail = f" (skipped: {shown})"
                    raise RuntimeError(
                        f"no usable Deep RL models available under {self.checkpoint_root}; "
                        f"train a model first or point --checkpoint-root at a directory with "
                        f"<method>/final.pt{detail}"
                    )
                # Auto-select the first available model without re-scanning the root.
                first = models[0]
                self._load_agent(first)
                self._selected_id = first["id"]
                self._selected_model = dict(first)

            model_id = self._selected_id
            loaded = self._loaded.get(model_id) if model_id is not None else None
            if loaded is None and model_id is not None and self._selected_model is not None:
                # Defensive: selected id without cached weights -> (re)load it.
                self._load_agent(self._selected_model)
                loaded = self._loaded.get(model_id)
            if loaded is None:
                raise RuntimeError(
                    f"model {model_id!r} is not loaded; call select_model() again"
                )
            agent = loaded[2]

            board = self._extract_board(game)
            legal = self._legal_actions(game, board)
            if not legal:
                raise ValueError("no legal actions available: the game is over")
            observation = BoardObservation.from_game_board(board)
            try:
                raw_action = agent.select_action(observation, legal)
            except Exception as exc:
                raise RuntimeError(
                    f"model {model_id!r} failed to choose an action: {type(exc).__name__}: {exc}"
                ) from exc
            try:
                action = int(raw_action)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"model {model_id!r} returned an invalid action {raw_action!r}"
                ) from exc
            if action not in set(legal):
                raise RuntimeError(
                    f"model {model_id!r} returned illegal action {action!r}; "
                    f"legal actions are {legal}"
                )
            return action

    def __repr__(self) -> str:
        return (
            f"DeepRLModelProvider(checkpoint_root={str(self.checkpoint_root)!r}, "
            f"device={self.device!r}, selected={self._selected_id!r}, "
            f"loaded={list(self._loaded)!r})"
        )


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def resolve_checkpoint_root(
    checkpoint_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the checkpoint root: explicit argument > env var > project default."""
    if checkpoint_root is not None and str(checkpoint_root).strip():
        return Path(checkpoint_root).expanduser().resolve()
    env_value = os.environ.get(CHECKPOINT_ROOT_ENV)
    if env_value is not None and env_value.strip():
        return Path(env_value.strip()).expanduser().resolve()
    return DEFAULT_CHECKPOINT_ROOT.resolve()


def create_provider(
    checkpoint_root: str | os.PathLike[str] | None = None,
    *,
    device: str = DEFAULT_DEVICE,
    logs_root: str | os.PathLike[str] | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> DeepRLModelProvider:
    """Create the :class:`DeepRLModelProvider` consumed by the GAME server.

    Usable as a zero-argument ``PolicyProvider`` factory::

        python main/play.py --provider src.deep_rl.ui_adapter:create_provider

    ``checkpoint_root`` (or its alias ``checkpoint_dir``) defaults to
    ``DEEP_RL_CHECKPOINT_ROOT`` when set, otherwise
    ``outputs/checkpoints/deep-rl`` under the project root.
    """
    return DeepRLModelProvider(
        checkpoint_root=checkpoint_root,
        device=device,
        logs_root=logs_root,
        checkpoint_dir=checkpoint_dir,
    )
