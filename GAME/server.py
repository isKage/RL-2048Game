"""Standard-library HTTP server for the standalone 2048 web UI.

Zero third-party dependencies: only ``http.server`` / ``json`` / ``threading``
plus the pure-Python game engine in :mod:`GAME.game2048`.  The server is a thin
HTTP shell around :class:`GameApplication`, which owns the game state, the
optional RL :class:`PolicyProvider` and the JSON API.

Standalone use (manual play only)::

    python GAME/run.py --port 8000

With an injected RL provider (the RL entrypoint, e.g. ``main/play.py``)::

    from GAME.server import create_app, run_server

    provider = MyPolicyProvider(...)          # duck-typed, see PolicyProvider
    run_server(provider=provider, host="127.0.0.1", port=8000, open_browser=True)

    # or, to embed / test the server yourself:
    server = create_app(provider=provider, host="127.0.0.1", port=0, seed=42)
    port = server.server_address[1]
    server.serve_forever()                    # call server.shutdown() to stop

HTTP API (all JSON, UTF-8; see README in the UI / ``GAME/tests`` for examples):

* ``GET  /api/health``       -> ``{ok, provider, service, version, game_id, static_ok}``
* ``GET  /api/state``        -> snapshot (top-level: board, tile_ids, score, moves,
                                won, over, max_tile, legal_actions, game_id, seed)
* ``POST /api/new``          -> snapshot; body ``{seed?: int}``
* ``POST /api/move``         -> snapshot fields + ``outcome`` + ``snapshot``; body
                                ``{action: "up"|"right"|"down"|"left"}``
* ``GET  /api/models``       -> ``{available, models: [...], selected: id|null}``
* ``POST /api/select-model`` -> ``{selected, model, models}``; body ``{model: id}``
* ``POST /api/auto/step``    -> move payload + ``{action, model, model_id}``; asks the
                                provider for one action, applies it and returns the
                                new state (the browser drives the auto loop at the
                                speed selected by the slider)

PolicyProvider (duck-typed protocol; only these three callables are used)::

    class MyProvider:
        def list_models(self) -> list[dict]: ...      # [{id, name, algorithm, trained_games, ...}, ...]
        def select_model(self, model_id: str) -> dict: ...  # select model; return its info
        def choose_action(self, game: Game2048) -> Action: ...  # pick a legal action (copy is passed)

``choose_action`` receives an isolated :meth:`Game2048.copy` of the live game, so
even a mutating provider cannot corrupt server state.  The server never calls
``choose_action`` on a finished game (it answers 409 ``game_over`` first).
"""

from __future__ import annotations

import json
import logging
import mimetypes
import random
import sys
import threading
import traceback
import webbrowser
from dataclasses import asdict, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
from urllib.parse import unquote, urlsplit

try:  # package import (normal) vs. direct script execution (python GAME/server.py)
    from .game2048 import Action, Game2048, MoveOutcome
except ImportError:  # pragma: no cover - direct execution fallback
    from game2048 import Action, Game2048, MoveOutcome  # type: ignore[no-redef]

__all__ = [
    "PolicyProvider",
    "ApiError",
    "GameApplication",
    "GameHTTPServer",
    "GameRequestHandler",
    "create_app",
    "run_server",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_STATIC_DIR",
    "SERVICE_NAME",
    "VERSION",
]

logger = logging.getLogger("game2048.server")

SERVICE_NAME = "RL-2048Game / GAME"
VERSION = "1.0.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 64 * 1024

#: JSON content type used for every API response.
JSON_CONTENT_TYPE = "application/json; charset=utf-8"


# --------------------------------------------------------------------------- #
# Provider protocol
# --------------------------------------------------------------------------- #


@runtime_checkable
class PolicyProvider(Protocol):
    """Duck-typed interface between the RL package and the GAME web server.

    Only these three methods are ever called by the server; providers may have
    any other attributes/methods.  See the module docstring for details.
    """

    def list_models(self) -> Sequence[Any]:
        """Return metadata for every available model (``id`` is required)."""
        ...

    def select_model(self, model_id: str) -> Any:
        """Select the model used by subsequent ``choose_action`` calls."""
        ...

    def choose_action(self, game: Game2048) -> Action:
        """Return the action to play from ``game`` (an isolated copy)."""
        ...


def _validate_provider(provider: Any) -> Any:
    """Return ``provider`` if it satisfies the protocol, else raise ``TypeError``."""
    if provider is None:
        return None
    missing = [
        name
        for name in ("list_models", "select_model", "choose_action")
        if not callable(getattr(provider, name, None))
    ]
    if missing:
        raise TypeError(
            "PolicyProvider must define callable " + ", ".join(missing)
            + f" (got {type(provider).__name__})",
        )
    return provider


# --------------------------------------------------------------------------- #
# Errors and JSON helpers
# --------------------------------------------------------------------------- #


class ApiError(Exception):
    """Structured error raised by :class:`GameApplication`; rendered as JSON."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *extra: dict[str, Any],
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message
        self.extra: dict[str, Any] = {}
        for item in extra:
            self.extra.update(item)

    def payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {"ok": False, "error": self.code, "message": self.message}
        data.update(self.extra)
        return data


def _json_default(value: Any) -> Any:
    """Best-effort conversion of provider/NumPy metadata to JSON-safe values."""
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:  # pragma: no cover - exotic objects
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:  # pragma: no cover
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def _json_dumps(payload: Any) -> bytes:
    """Serialise ``payload`` to compact UTF-8 JSON bytes."""
    return json.dumps(
        payload,
        ensure_ascii=False,
        default=_json_default,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


#: Aliases mapped onto canonical model fields (used for normalisation and merging).
_MODEL_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("label", "display_name"),
    "algorithm": ("method", "algorithm_name", "algo", "kind"),
    "trained_games": ("training_games", "games", "trained_episodes", "episodes"),
    "win_rate": ("winning_rate", "winrate", "winning_rate_mean"),
    "mean_score": ("total_score", "avg_score", "average_score", "mean_total_score"),
}


def _normalise_model(raw: Any, index: int = 0) -> dict[str, Any]:
    """Normalise one provider model description into a UI-friendly dict.

    Only ``id`` is mandatory; common aliases are mapped to the canonical fields
    ``id``, ``name``, ``algorithm``, ``trained_games``, ``win_rate``, ``mean_score``.
    Unknown extra keys are preserved so providers can expose additional metrics.
    """
    if isinstance(raw, Mapping):
        data = dict(raw)
    elif is_dataclass(raw) and not isinstance(raw, type):
        data = asdict(raw)
    else:
        to_dict = getattr(raw, "to_dict", None)
        model_dump = getattr(raw, "model_dump", None)
        if callable(to_dict):
            data = dict(to_dict())
        elif callable(model_dump):
            data = dict(model_dump())
        elif isinstance(raw, str):
            data = {"id": raw, "name": raw}
        else:
            data = {"id": getattr(raw, "id", None) or getattr(raw, "name", None) or f"model-{index}"}
    if not data.get("id"):
        for alias in ("model_id", "key", "name"):
            if data.get(alias):
                data["id"] = data[alias]
                break
        else:
            data["id"] = f"model-{index}"
    data["id"] = str(data["id"])
    if not data.get("name"):
        data["name"] = data["id"]
    data["name"] = str(data["name"])
    if data.get("algorithm") is None:
        for alias in ("method", "algorithm_name", "algo", "kind"):
            if data.get(alias):
                data["algorithm"] = data[alias]
                break
    if data.get("algorithm") is None:
        data["algorithm"] = ""
    data["algorithm"] = str(data["algorithm"])
    if "trained_games" not in data:
        for alias in ("training_games", "games", "trained_episodes", "episodes"):
            if alias in data:
                data["trained_games"] = data[alias]
                break
    data.setdefault("trained_games", None)
    if data.get("trained_games") is not None:
        try:
            data["trained_games"] = int(data["trained_games"])
        except (TypeError, ValueError):
            data["trained_games"] = None
    if "win_rate" not in data:
        for alias in ("winning_rate", "winrate", "winning_rate_mean"):
            if alias in data:
                data["win_rate"] = data[alias]
                break
    if "mean_score" not in data:
        for alias in ("total_score", "avg_score", "average_score", "mean_total_score"):
            if alias in data:
                data["mean_score"] = data[alias]
                break
    data.setdefault("win_rate", None)
    data.setdefault("mean_score", None)
    for key in ("win_rate", "mean_score"):
        value = data.get(key)
        if value is not None:
            try:
                data[key] = float(value)
            except (TypeError, ValueError):
                data[key] = None
    return data


def _model_is_available(model: Mapping[str, Any]) -> bool:
    """Whether a normalised model descriptor is selectable.

    Providers may flag a registered checkpoint as unavailable (missing file /
    failed load) with ``available: false`` plus an ``error`` reason.  Providers
    that do not send the optional field keep the legacy behaviour (available).
    """
    return model.get("available", True) is not False


# --------------------------------------------------------------------------- #
# Application layer (game state + provider orchestration)
# --------------------------------------------------------------------------- #


class GameApplication:
    """Stateful application behind the HTTP server.

    Keeps exactly one :class:`Game2048` game (single-player local UI), the
    optional RL provider and the currently selected model.  All public methods
    are thread-safe (guarded by an ``RLock``) and return JSON-ready dicts; they
    raise :class:`ApiError` for client/provider errors.  Useful directly in
    tests without starting a socket.
    """

    def __init__(
        self,
        provider: Any = None,
        *,
        static_dir: str | Path | None = None,
        seed: int | None = None,
        quiet: bool = False,
    ) -> None:
        self.lock = threading.RLock()
        self.quiet = bool(quiet)
        self.static_dir = (
            Path(static_dir).expanduser().resolve()
            if static_dir is not None
            else DEFAULT_STATIC_DIR.resolve()
        )
        self._base_seed: int | None = self._coerce_seed(seed, allow_none=True)
        self._master_rng: random.Random | None = (
            random.Random(self._base_seed) if self._base_seed is not None else None
        )
        self._game_index = 0
        self._game_id = 0
        self.provider: Any = None
        self.selected_model_id: str | None = None
        self.game: Game2048 = Game2048()  # replaced immediately by _start_game
        self._start_game(explicit_seed=self._base_seed)
        self.set_provider(provider)

    # -- seeding ------------------------------------------------------------- #

    @staticmethod
    def _coerce_seed(seed: Any, *, allow_none: bool = True) -> int | None:
        """Validate a seed value: ``None`` or an integer (booleans rejected)."""
        if seed is None:
            if allow_none:
                return None
            raise ApiError(400, "invalid_seed", "seed must be an integer")
        if isinstance(seed, bool):
            raise ApiError(400, "invalid_seed", f"seed must be an integer, got {seed!r}")
        if isinstance(seed, int):
            return int(seed)
        if isinstance(seed, float) and seed.is_integer():
            return int(seed)
        if isinstance(seed, str):
            try:
                return int(seed.strip())
            except ValueError:
                pass
        raise ApiError(400, "invalid_seed", f"seed must be an integer, got {seed!r}")

    def _next_game_seed(self, explicit_seed: int | None) -> int | None:
        """Seed for the next game: explicit > deterministic master stream > random."""
        if explicit_seed is not None:
            return explicit_seed
        if self._base_seed is None:
            return None
        if self._game_index == 0:
            return self._base_seed
        assert self._master_rng is not None  # guaranteed when _base_seed is set
        return self._master_rng.randrange(1, 2**31 - 1)

    def _start_game(self, explicit_seed: int | None = None) -> None:
        """Create a fresh game and advance the game counter (caller holds lock)."""
        game_seed = self._next_game_seed(explicit_seed)
        self.game = Game2048(seed=game_seed)
        self._game_index += 1
        self._game_id += 1

    # -- provider management ------------------------------------------------- #

    def set_provider(self, provider: Any) -> None:
        """Attach (or detach with ``None``) a :class:`PolicyProvider` at runtime."""
        validated = _validate_provider(provider)
        with self.lock:
            if validated is not self.provider:
                self.selected_model_id = None
            self.provider = validated
        if validated is not None:
            logger.info("policy provider attached: %s", type(validated).__name__)

    @property
    def has_provider(self) -> bool:
        return self.provider is not None

    def _list_models_locked(self) -> tuple[list[dict[str, Any]], str | None]:
        """Call ``provider.list_models()``; return (normalised models, error)."""
        provider = self.provider
        if provider is None:
            return [], None
        try:
            raw = provider.list_models()
        except Exception as exc:  # provider bug -> friendly message, not a crash
            logger.exception("provider.list_models() failed")
            return [], f"provider.list_models() failed: {exc}"
        if raw is None:
            raw = []
        try:
            models = [_normalise_model(item, index) for index, item in enumerate(raw)]
        except Exception as exc:
            logger.exception("failed to normalise provider models")
            return [], f"Could not interpret provider models: {exc}"
        # De-duplicate ids while keeping order.
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for model in models:
            if model["id"] in seen:
                continue
            seen.add(model["id"])
            unique.append(model)
        return unique, None

    @staticmethod
    def _merge_model_info(
        models: list[dict[str, Any]], model_id: str, info: Any
    ) -> None:
        """Merge metadata returned by ``select_model`` into the matching entry."""
        if info is None:
            return
        if not isinstance(info, Mapping):
            if is_dataclass(info) and not isinstance(info, type):
                info = asdict(info)
            elif hasattr(info, "to_dict") and callable(info.to_dict):
                info = info.to_dict()
            elif isinstance(info, str):
                info = {"id": info}
            else:
                return
        if not isinstance(info, Mapping):
            return
        raw = dict(info)
        raw["id"] = model_id
        normalised = _normalise_model(raw)
        present = set(raw)
        # Only overlay fields the provider actually returned (or their aliases);
        # otherwise normalisation defaults (None / id-as-name) would clobber the
        # richer metadata from list_models().
        overlay: dict[str, Any] = {"id": model_id}
        for key, value in normalised.items():
            if key == "id":
                continue
            if key in present or any(alias in present for alias in _MODEL_FIELD_ALIASES.get(key, ())):
                overlay[key] = value
        for index, model in enumerate(models):
            if model["id"] == model_id:
                merged = dict(model)
                merged.update(overlay)
                merged["id"] = model_id
                models[index] = merged
                return

    def _select_model_locked(self, model_id: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Validate + select a model, returning (models, selected info)."""
        provider = self.provider
        assert provider is not None
        models, error = self._list_models_locked()
        if error is not None:
            raise ApiError(500, "provider_error", error)
        ids = [model["id"] for model in models]
        if model_id not in ids:
            raise ApiError(
                404,
                "unknown_model",
                f"Unknown model {model_id!r}; available: {ids}",
                {"models": models, "selected": self.selected_model_id},
            )
        target = next(model for model in models if model["id"] == model_id)
        if not _model_is_available(target):
            reason = str(target.get("error") or "checkpoint missing or failed to load")
            raise ApiError(
                409,
                "model_unavailable",
                f"Model {model_id!r} is unavailable: {reason}",
                {"models": models, "selected": self.selected_model_id, "model": target},
            )
        try:
            info = provider.select_model(model_id)
        except Exception as exc:
            logger.exception("provider.select_model(%r) failed", model_id)
            raise ApiError(
                500, "provider_error", f"provider.select_model({model_id!r}) failed: {exc}"
            ) from exc
        self.selected_model_id = model_id
        self._merge_model_info(models, model_id, info)
        selected = next(model for model in models if model["id"] == model_id)
        return models, selected

    def _ensure_model_selected_locked(
        self, models: list[dict[str, Any]]
    ) -> tuple[str, dict[str, Any]]:
        """Make sure a valid, *available* model is selected.

        Models flagged ``available: false`` are skipped: auto-selection picks the
        first selectable entry, and if none is selectable an explicit 409
        ``no_models`` error is raised instead of falling back to an unavailable
        checkpoint.  A stale selection pointing at a now-unavailable model is
        treated as "not selected".
        """
        provider = self.provider
        assert provider is not None
        by_id = {model["id"]: model for model in models}
        available_ids = [model["id"] for model in models if _model_is_available(model)]
        if not available_ids:
            self.selected_model_id = None
            raise ApiError(
                409,
                "no_models",
                "The policy provider exposes no available models.",
                {"models": models, "selected": None},
            )
        if self.selected_model_id in available_ids:
            return self.selected_model_id, by_id[self.selected_model_id]
        first = available_ids[0]
        try:
            info = provider.select_model(first)
        except Exception as exc:
            logger.exception("provider.select_model(%r) failed", first)
            raise ApiError(
                500, "provider_error", f"provider.select_model({first!r}) failed: {exc}"
            ) from exc
        self.selected_model_id = first
        self._merge_model_info(models, first, info)
        return first, by_id[first]

    # -- snapshots ----------------------------------------------------------- #

    def _snapshot_locked(self) -> dict[str, Any]:
        snapshot = self.game.snapshot()
        snapshot["game_id"] = self._game_id
        return snapshot

    def snapshot(self) -> dict[str, Any]:
        """Current snapshot (top-level snapshot fields + ``game_id``)."""
        with self.lock:
            return self._snapshot_locked()

    def health_payload(self) -> dict[str, Any]:
        """Payload for ``GET /api/health``."""
        with self.lock:
            return {
                "ok": True,
                "service": SERVICE_NAME,
                "version": VERSION,
                "provider": self.provider is not None,
                "game_id": self._game_id,
                "static_ok": (self.static_dir / "index.html").is_file(),
            }

    def state_payload(self) -> dict[str, Any]:
        """Payload for ``GET /api/state``: snapshot fields + ``ok``."""
        with self.lock:
            payload = self._snapshot_locked()
            payload["ok"] = True
            return payload

    def models_payload(self) -> dict[str, Any]:
        """Payload for ``GET /api/models``."""
        with self.lock:
            provider = self.provider
            if provider is None:
                return {
                    "ok": True,
                    "available": False,
                    "provider": False,
                    "models": [],
                    "selected": None,
                    "message": "No RL policy provider is attached; manual play only.",
                }
            models, error = self._list_models_locked()
            if error is not None:
                return {
                    "ok": True,
                    "available": False,
                    "provider": True,
                    "models": [],
                    "selected": None,
                    "error": error,
                    "message": error,
                }
            if not models:
                self.selected_model_id = None
                return {
                    "ok": True,
                    "available": False,
                    "provider": True,
                    "models": [],
                    "selected": None,
                    "message": "The policy provider exposes no models yet.",
                }
            # `available` stays True whenever descriptors are listed (even if every
            # one is unavailable) so the UI can render the cards + reasons.  Auto-
            # selection only considers available models; with none selectable we
            # report selected=None plus a warning instead of raising.
            available_ids = [model["id"] for model in models if _model_is_available(model)]
            warning: str | None = None
            if self.selected_model_id not in available_ids:
                try:
                    self._ensure_model_selected_locked(models)
                except ApiError as exc:
                    self.selected_model_id = None
                    warning = exc.message
            return {
                "ok": True,
                "available": True,
                "provider": True,
                "models": models,
                "selected": self.selected_model_id,
                "warning": warning,
            }

    # -- actions ------------------------------------------------------------- #

    def new_game(self, seed: Any = None) -> dict[str, Any]:
        """Start a new game (``seed`` optional) and return the snapshot payload."""
        explicit = self._coerce_seed(seed) if seed is not None else None
        with self.lock:
            self._start_game(explicit_seed=explicit)
            payload = self._snapshot_locked()
            payload["ok"] = True
            return payload

    def _move_payload_locked(self, outcome: MoveOutcome) -> dict[str, Any]:
        """Snapshot + outcome payload shared by ``/api/move`` and ``/api/auto/step``."""
        snapshot = self._snapshot_locked()
        outcome_dict = outcome.to_dict()
        payload: dict[str, Any] = dict(snapshot)
        payload.update(
            {
                "ok": True,
                "snapshot": snapshot,
                "outcome": outcome_dict,
                # Convenience top-level aliases (match the DEV_SPEC wording).
                "action": outcome.action.label,
                "changed": outcome.moved,
                "moved": outcome.moved,
                "reward": outcome.reward,
                "won_now": outcome.won_now,
                "new_tile": outcome_dict["new_tile"],
                "merged": outcome_dict["merges"],
                "transitions": outcome_dict["transitions"],
            }
        )
        return payload

    def move(self, action: Any) -> dict[str, Any]:
        """Apply one manual move and return the move payload."""
        if action is None:
            raise ApiError(400, "invalid_action", "Missing required field: action")
        try:
            parsed = Action.from_label(action)
        except ValueError as exc:
            raise ApiError(
                400,
                "invalid_action",
                f"Unknown action {action!r}; expected one of: up, right, down, left",
            ) from exc
        with self.lock:
            outcome = self.game.move(parsed)
            return self._move_payload_locked(outcome)

    def select_model(self, model_id: Any) -> dict[str, Any]:
        """Select an RL model for auto play (``POST /api/select-model``)."""
        with self.lock:
            if self.provider is None:
                raise ApiError(
                    409,
                    "no_provider",
                    "No RL policy provider is attached; run with an injected provider.",
                )
            if not isinstance(model_id, str) or not model_id.strip():
                raise ApiError(400, "invalid_model", "Field 'model' must be a non-empty string.")
            model_id = model_id.strip()
            models, selected = self._select_model_locked(model_id)
            return {
                "ok": True,
                "selected": selected["id"],
                "model": selected,
                "models": models,
            }

    def auto_step(self) -> dict[str, Any]:
        """Ask the provider for one action, apply it, return move payload + model info."""
        with self.lock:
            if self.game.over:
                snapshot = self._snapshot_locked()
                raise ApiError(
                    409,
                    "game_over",
                    "The game is over; start a new game to keep playing.",
                    {"snapshot": snapshot},
                )
            provider = self.provider
            if provider is None:
                snapshot = self._snapshot_locked()
                raise ApiError(
                    409,
                    "no_provider",
                    "No RL policy provider is attached; switch to manual mode or inject a provider.",
                    {"snapshot": snapshot},
                )
            snapshot = self._snapshot_locked()
            models, error = self._list_models_locked()
            if error is not None:
                raise ApiError(500, "provider_error", error, {"snapshot": snapshot})
            if not models:
                raise ApiError(
                    409,
                    "no_models",
                    "The policy provider exposes no models.",
                    {"snapshot": snapshot},
                )
            try:
                model_id, model = self._ensure_model_selected_locked(models)
            except ApiError as exc:
                if "snapshot" not in exc.extra:
                    exc.extra["snapshot"] = snapshot
                if "models" not in exc.extra:
                    exc.extra["models"] = models
                raise
            legal = self.game.legal_actions()
            if not legal:
                self.game.over = True
                raise ApiError(
                    409,
                    "game_over",
                    "The game is over; start a new game to keep playing.",
                    {"snapshot": self._snapshot_locked()},
                )
            game_copy = self.game.copy()
            try:
                raw_action = provider.choose_action(game_copy)
            except Exception as exc:
                logger.exception("provider.choose_action() failed")
                raise ApiError(
                    500, "provider_error", f"provider.choose_action() failed: {exc}"
                ) from exc
            fallback = False
            requested_label: str | None = None
            try:
                if isinstance(raw_action, Action):
                    action = raw_action
                else:
                    action = Action.from_label(raw_action)
            except (ValueError, TypeError) as exc:
                raise ApiError(
                    500,
                    "provider_error",
                    f"provider.choose_action() returned an invalid action: {raw_action!r}",
                ) from exc
            requested_label = action.label
            if action not in legal:
                logger.warning(
                    "provider chose illegal action %r (legal: %s); falling back to %r",
                    action.label,
                    [a.label for a in legal],
                    legal[0].label,
                )
                action = legal[0]
                fallback = True
            outcome = self.game.move(action)
            payload = self._move_payload_locked(outcome)
            payload.update(
                {
                    "action": action.label,
                    "requested_action": requested_label,
                    "fallback": fallback,
                    "model": model,
                    "model_id": model_id,
                    "models": models,
                }
            )
            return payload

    def load_game(self, game: Game2048) -> dict[str, Any]:
        """Replace the current game with ``game`` (tests, demos, preloaded scenes).

        The incoming game is reused directly; its ``won``/``over`` flags are
        refreshed from the board so preloaded positions behave like real ones.
        Returns the new snapshot payload.
        """
        if not isinstance(game, Game2048):
            raise TypeError("load_game() expects a Game2048 instance")
        with self.lock:
            game.over = game.board.is_terminal()
            game.won = game.won or game.board.max_tile() >= 2048
            self.game = game
            self._game_id += 1
            self._game_index += 1
            payload = self._snapshot_locked()
            payload["ok"] = True
            return payload


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #

_STATIC_MIME_OVERRIDES = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}

_TEXTUAL_SUFFIXES = {".html", ".htm", ".css", ".js", ".mjs", ".json", ".svg", ".txt"}


class GameRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler delegating to the :class:`GameApplication` on the server."""

    protocol_version = "HTTP/1.1"
    server_version = "RL2048Game/1.0"
    sys_version = ""

    # -- helpers ------------------------------------------------------------- #

    @property
    def app(self) -> GameApplication:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib name)
        if getattr(self.server, "app", None) is not None and self.server.app.quiet:
            return
        sys.stderr.write("[game] %s - %s\n" % (self.address_string(), format % args))

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _send_json(self, status: int, payload: Any) -> None:
        try:
            body = _json_dumps(payload)
        except (TypeError, ValueError) as exc:
            logger.exception("failed to serialise JSON response")
            status = 500
            body = _json_dumps(
                {
                    "ok": False,
                    "error": "serialisation_error",
                    "message": f"Could not serialise response: {exc}",
                }
            )
        self._send_bytes(
            status,
            body,
            JSON_CONTENT_TYPE,
            {"Cache-Control": "no-store, max-age=0"},
        )

    def _send_error_json(
        self, status: int, code: str, message: str, extra: dict[str, Any] | None = None
    ) -> None:
        payload: dict[str, Any] = {"ok": False, "error": code, "message": message}
        if extra:
            payload.update(extra)
        self._send_json(status, payload)

    def _read_json_body(self) -> dict[str, Any]:
        """Read and parse a JSON object request body (empty body -> ``{}``)."""
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise ApiError(400, "bad_request", "Chunked request bodies are not supported.")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return {}
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            self.close_connection = True
            raise ApiError(400, "bad_request", "Invalid Content-Length header.")
        if length < 0:
            self.close_connection = True
            raise ApiError(400, "bad_request", "Invalid Content-Length header.")
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            raise ApiError(413, "payload_too_large", f"Request body exceeds {MAX_BODY_BYTES} bytes.")
        raw = self.rfile.read(length) if length else b""
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "invalid_json", f"Request body is not valid JSON: {exc}") from exc
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ApiError(400, "invalid_json", "Request body must be a JSON object.")
        return data

    def _serve_static(self, raw_path: str, *, head_only: bool = False) -> None:
        """Serve a file from the configured static directory (safe path join)."""
        app = self.app
        decoded = unquote(raw_path)
        rel = "index.html" if decoded in ("", "/") else decoded.lstrip("/")
        if "\x00" in rel or "\\" in rel:
            self._send_error_json(404, "not_found", "Not found")
            return
        parts = PurePosixPath(rel).parts
        if any(part in ("..", "") for part in parts) or PurePosixPath(rel).is_absolute():
            self._send_error_json(404, "not_found", "Not found")
            return
        static_root = app.static_dir
        target = (static_root / rel).resolve()
        try:
            target.relative_to(static_root)
        except ValueError:
            self._send_error_json(404, "not_found", "Not found")
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            self._send_error_json(404, "not_found", f"Static file not found: /{rel}")
            return
        try:
            body = target.read_bytes()
        except OSError as exc:
            logger.exception("failed to read static file %s", target)
            self._send_error_json(500, "static_error", f"Could not read static asset: {exc}")
            return
        suffix = target.suffix.lower()
        content_type = _STATIC_MIME_OVERRIDES.get(suffix)
        if content_type is None:
            guessed, _encoding = mimetypes.guess_type(str(target))
            content_type = guessed or "application/octet-stream"
            if suffix in _TEXTUAL_SUFFIXES and "charset" not in content_type:
                content_type = f"{content_type}; charset=utf-8"
        cache = "no-cache" if suffix in (".html", ".htm", ".js", ".mjs", ".css", ".json") else "public, max-age=3600"
        if head_only:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            return
        self._send_bytes(
            200,
            body,
            content_type,
            {
                "Cache-Control": cache,
                "Referrer-Policy": "no-referrer",
            },
        )

    def _dispatch_get(self, path: str) -> None:
        app = self.app
        if path == "/api/health":
            self._send_json(200, app.health_payload())
        elif path == "/api/state":
            self._send_json(200, app.state_payload())
        elif path == "/api/models":
            self._send_json(200, app.models_payload())
        elif path in ("/api/move", "/api/new", "/api/select-model", "/api/auto/step"):
            self._send_error_json(405, "method_not_allowed", f"Use POST for {path}.")
        elif path.startswith("/api/"):
            self._send_error_json(404, "not_found", f"Unknown API endpoint: {path}")
        else:
            self._serve_static(path)

    def _dispatch_post(self, path: str, data: dict[str, Any]) -> None:
        app = self.app
        if path == "/api/new":
            self._send_json(200, app.new_game(seed=data.get("seed")))
        elif path == "/api/move":
            if "action" not in data:
                raise ApiError(400, "invalid_action", "Missing required field: action")
            self._send_json(200, app.move(data.get("action")))
        elif path == "/api/select-model":
            model_id = data.get("model", data.get("model_id"))
            self._send_json(200, app.select_model(model_id))
        elif path == "/api/auto/step":
            self._send_json(200, app.auto_step())
        elif path in ("/api/health", "/api/state", "/api/models"):
            self._send_error_json(405, "method_not_allowed", f"Use GET for {path}.")
        elif path.startswith("/api/"):
            self._send_error_json(404, "not_found", f"Unknown API endpoint: {path}")
        else:
            self._send_error_json(404, "not_found", f"Unknown endpoint: {path}")

    def _handle(self, method: str) -> None:
        try:
            path = urlsplit(self.path).path or "/"
            if len(path) > 1:
                path = path.rstrip("/") or "/"
            if method == "GET":
                self._dispatch_get(path)
            elif method == "HEAD":
                if path == "/api/health":
                    body = _json_dumps(self.app.health_payload())
                    self.send_response(200)
                    self.send_header("Content-Type", JSON_CONTENT_TYPE)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                elif path.startswith("/api/"):
                    self._send_error_json(405, "method_not_allowed", f"Use GET/POST for {path}.")
                else:
                    self._serve_static(path, head_only=True)
            else:  # POST
                data = self._read_json_body()
                self._dispatch_post(path, data)
        except ApiError as exc:
            self._send_json(exc.status, exc.payload())
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception:
            logger.exception("unhandled error while handling %s %s", method, self.path)
            try:
                self._send_error_json(500, "internal_error", "Internal server error.")
            except Exception:  # pragma: no cover - connection already broken
                self.close_connection = True

    # -- HTTP verbs ---------------------------------------------------------- #

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        self._handle("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Allow", "GET, HEAD, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()


class GameHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the :class:`GameApplication` instance."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        app: GameApplication,
        handler: type[BaseHTTPRequestHandler] = GameRequestHandler,
    ) -> None:
        self.app = app
        super().__init__(server_address, handler)


# --------------------------------------------------------------------------- #
# Public factory / entry points
# --------------------------------------------------------------------------- #


def create_app(
    provider: Any = None,
    static_dir: str | Path | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    seed: int | None = None,
    quiet: bool = False,
) -> GameHTTPServer:
    """Build a ready-to-serve ``ThreadingHTTPServer`` bound to ``host:port``.

    Parameters
    ----------
    provider:
        Optional RL :class:`PolicyProvider` (duck-typed object with
        ``list_models``, ``select_model`` and ``choose_action``).  ``None`` starts
        the server in manual-only mode; the auto tab then shows a friendly
        "no RL models available" state.
    static_dir:
        Directory containing the frontend (defaults to ``GAME/static``).
    host, port:
        Bind address; pass ``port=0`` to let the OS pick a free port (read it
        back with ``server.server_address[1]``).
    seed:
        Optional deterministic seed.  The first game uses ``seed``; subsequent
        ``/api/new`` calls without an explicit seed derive deterministic seeds from
        a master RNG, so a whole test session is reproducible.
    quiet:
        Suppress per-request stderr logs.

    The returned server is not yet serving; call ``server.serve_forever()`` (and
    ``server.shutdown()`` from another thread to stop).  ``server.app`` is the
    :class:`GameApplication` if you want to drive it directly.
    """
    app = GameApplication(provider=provider, static_dir=static_dir, seed=seed, quiet=quiet)
    return GameHTTPServer((host, int(port)), app)


def _format_banner(server: GameHTTPServer, *, provider: Any, seed: int | None) -> str:
    host, port = server.server_address[0], server.server_address[1]
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{display_host}:{port}/"
    if provider is None:
        mode = "manual play only (no RL model provider attached)"
    else:
        mode = f"manual + auto play (provider: {type(provider).__name__})"
    if seed is None:
        seed_line = "random"
    else:
        seed_line = f"{seed} (deterministic games; /api/new continues this stream)"
    lines = [
        "",
        "  2048  ·  RL Playground",
        "  ----------------------------------------------",
        f"  Local URL : {url}",
        f"  Mode      : {mode}",
        f"  Seed      : {seed_line}",
        "  Stop      : Ctrl+C",
        "",
    ]
    return "\n".join(lines)


def run_server(
    provider: Any = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = False,
    *,
    seed: int | None = None,
    quiet: bool = False,
    static_dir: str | Path | None = None,
) -> int:
    """Create and serve the 2048 web UI until interrupted (blocking).

    ``provider`` is optional: with ``None`` the UI runs in manual-only mode.  Pass
    an RL :class:`PolicyProvider` to enable the auto-play tab, e.g.::

        run_server(provider=my_provider, host="127.0.0.1", port=8000, open_browser=True)

    Returns a process exit code (0 on normal shutdown / Ctrl+C).
    """
    server = create_app(
        provider=provider,
        static_dir=static_dir,
        host=host,
        port=port,
        seed=seed,
        quiet=quiet,
    )
    url_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{url_host}:{server.server_address[1]}/"
    if not quiet:
        print(_format_banner(server, provider=provider, seed=seed), flush=True)
    elif provider is not None or seed is not None:
        # Quiet mode still exposes the minimal facts needed by scripts.
        print(f"GAME server listening on {url}", flush=True)
    if open_browser:
        timer = threading.Timer(0.35, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nShutting down...", file=sys.stderr, flush=True)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover - convenience, prefer GAME/run.py
    raise SystemExit(run_server())
