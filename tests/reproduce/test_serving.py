"""Tests for the GAME-facing RL policy provider (src/reproduce/serving)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reproduce import config
from src.reproduce.agents import NtupleAgent, QValueFunctions
from src.common.envs import Game2048Env
from src.reproduce.models import NTupleNetwork, save_checkpoint
from src.reproduce.serving import RLModelProvider, get_provider

try:
    from GAME.game2048 import Action, Board, Game2048

    GAME_AVAILABLE = True
    GAME_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only when GAME is missing/broken
    GAME_AVAILABLE = False
    GAME_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from GAME.server import ApiError, GameApplication

    GAME_SERVER_AVAILABLE = True
    GAME_SERVER_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only when GAME.server is missing/broken
    GAME_SERVER_AVAILABLE = False
    GAME_SERVER_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

GAME_SKIP_REASON = f"GAME.game2048 is unavailable ({GAME_IMPORT_ERROR})"
GAME_SERVER_SKIP_REASON = (
    f"GAME.server is unavailable ({GAME_SERVER_IMPORT_ERROR or GAME_IMPORT_ERROR})"
)

#: Single 2-tile at the top-left: legal actions are RIGHT and DOWN (in that order).
SINGLE_TILE = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
#: Full board with no adjacent equals -> terminal.
TERMINAL_BOARD = [[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]]


def _afterstate_network(prefer=Action.DOWN) -> NTupleNetwork:
    """Network whose afterstate values favour ``prefer`` (RIGHT or DOWN)."""
    view = Game2048Env.from_board(Board.from_exponents(SINGLE_TILE))
    net = NTupleNetwork()
    for action in view.legal_actions():
        address = int(net.addresses(view.afterstate(action)[0])[0])
        net.weights[0, address] = 10.0 if action == prefer else 2.0
    return net


def _state_network(prefer=Action.DOWN) -> NTupleNetwork:
    """Network whose state expectation favours ``prefer`` (DOWN) over RIGHT."""
    net = NTupleNetwork()
    # Weight 3 on the all-zero row pattern: after DOWN the top row can stay zero
    # (random tile in rows 1-3), while after RIGHT the 2-tile occupies (0, 3), so
    # the top row is never all-zero.  EVALUATE(DOWN) > EVALUATE(RIGHT) = 0.
    net.weights[0, 0] = 3.0
    return net


def _q_network(prefer=Action.DOWN) -> QValueFunctions:
    """Four-network Q function that prefers ``prefer`` at S0."""
    q = QValueFunctions()
    address = int(q.addresses(SINGLE_TILE)[0])
    q.weights[int(prefer), 0, address] = 10.0
    q.weights[int(Action.RIGHT if prefer == Action.DOWN else Action.DOWN), 0, address] = 1.0
    return q


def _save_afterstate(directory, filename="td-afterstate", **metadata):
    meta = {
        "algorithm": "td-afterstate",
        "trained_games": 500_000,
        "win_rate": 0.9062,
        "mean_score": 51320.9,
        "std_score": 358.4,
        "max_tile": 16384,
        "eval_games": 1000,
        "cpu_time_seconds": 7967.5,
        "run": 0,
        "alpha": 0.0025,
        "seed": 20240614,
    }
    meta.update(metadata)
    return save_checkpoint(_afterstate_network(), Path(directory) / filename, meta)


class TestProviderDiscovery(unittest.TestCase):
    """Model discovery, metadata scanning, ordering, selection and robustness."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _write_three_models(self):
        save_checkpoint(
            _q_network(),
            self.tmp / "q-learning.npz",
            {
                "algorithm": "q-learning",
                "trained_games": 500_000,
                "win_rate": 0.4796,
                "mean_score": 20453.4,
                "std_score": 122.38,
                "max_tile": 8192,
                "eval_games": 1000,
                "cpu_time_seconds": 3136.8,
                "run": 0,
                "alpha": 0.0025,
                "seed": 20240614,
                "created_at": "2026-01-01T00:00:00+08:00",
            },
        )
        save_checkpoint(
            _state_network(),
            self.tmp / "td-state.npz",
            {
                "algorithm": "td-state",
                "trained_games": 500_000,
                "win_rate": 0.8672,
                "mean_score": 48929.6,
                "std_score": 702.5,
                "max_tile": 16384,
                "eval_games": 1000,
                "cpu_time_seconds": 24334.7,
                "run": 0,
            },
        )
        _save_afterstate(self.tmp)

    def test_empty_and_missing_directory(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        self.assertEqual(provider.list_models(), [])
        self.assertEqual(provider.skipped, [])
        missing = RLModelProvider(checkpoint_dir=self.tmp / "does-not-exist")
        self.assertEqual(missing.list_models(), [])
        with self.assertRaises(ValueError):
            missing.select_model("anything")
        with self.assertRaises(RuntimeError):
            missing.choose_action(object())
        # Default provider points at config.CHECKPOINT_DIR and never crashes.
        default = RLModelProvider()
        self.assertEqual(default.checkpoint_dir, Path(config.CHECKPOINT_DIR))
        self.assertIsInstance(default.list_models(), list)
        self.assertEqual(default.algorithms, tuple(config.ALGORITHMS))

    def test_list_models_order_fields_and_skipped_files(self):
        self._write_three_models()
        (self.tmp / "corrupt.npz").write_bytes(b"definitely not npz")
        save_checkpoint(NTupleNetwork(), self.tmp / "ppo.npz", {"algorithm": "ppo"})
        (self.tmp / "notes.txt").write_text("ignore", encoding="utf-8")
        (self.tmp / "cache").mkdir()
        save_checkpoint(NTupleNetwork(), self.tmp / "cache" / "cached.npz", {"algorithm": "td-afterstate"})

        provider = RLModelProvider(checkpoint_dir=self.tmp)
        models = provider.list_models()
        self.assertEqual([model["id"] for model in models], ["q-learning", "td-state", "td-afterstate"])
        self.assertEqual([model["algorithm"] for model in models], ["q-learning", "td-state", "td-afterstate"])
        self.assertEqual([model["name"] for model in models], ["Q-Learning", "TD-State", "TD-Afterstate"])
        self.assertEqual([model["label"] for model in models], ["Q-Learning", "TD-State", "TD-Afterstate"])
        self.assertEqual([model["algorithm_label"] for model in models], ["Q-Learning", "TD-State", "TD-Afterstate"])

        q_model, state_model, after_model = models
        self.assertEqual(q_model["win_rate"], 0.4796)
        self.assertEqual(q_model["mean_score"], 20453.4)
        self.assertEqual(q_model["std_score"], 122.38)
        self.assertEqual(q_model["max_tile"], 8192)
        self.assertEqual(q_model["trained_games"], 500_000)
        self.assertEqual(q_model["eval_games"], 1000)
        self.assertEqual(q_model["cpu_time_seconds"], 3136.8)
        self.assertEqual(q_model["run"], 0)
        self.assertEqual(q_model["alpha"], 0.0025)
        self.assertEqual(q_model["seed"], 20240614)
        self.assertEqual(q_model["created_at"], "2026-01-01T00:00:00+08:00")
        self.assertEqual(state_model["win_rate"], 0.8672)
        self.assertEqual(after_model["win_rate"], 0.9062)
        self.assertEqual(after_model["mean_score"], 51320.9)
        self.assertTrue(Path(q_model["path"]).exists())
        self.assertEqual(Path(q_model["path"]).name, "q-learning.npz")

        # Human-readable descriptions mention label, games, win rate and score.
        self.assertIn("Q-Learning n-tuple model", q_model["description"])
        self.assertIn("500,000 training games", q_model["description"])
        self.assertIn("win rate 47.96%", q_model["description"])
        self.assertIn("mean score 20,453.4", q_model["description"])
        self.assertIn("max tile 8,192", q_model["description"])
        self.assertIn("TD-Afterstate n-tuple model", after_model["description"])
        # Every value in a descriptor is JSON-serialisable.
        json.dumps(models)

        skipped = {Path(entry["path"]).name: entry["reason"] for entry in provider.skipped}
        self.assertEqual(set(skipped), {"corrupt.npz", "ppo.npz"})
        self.assertIn("CheckpointError", skipped["corrupt.npz"])
        self.assertIn("algorithm", skipped["ppo.npz"].lower())
        # Returning fresh dictionaries must not let callers corrupt provider state.
        models[0]["id"] = "mutated"
        self.assertEqual(provider.list_models()[0]["id"], "q-learning")

    def test_filename_fallback_for_missing_metadata(self):
        save_checkpoint(_afterstate_network(), self.tmp / "td-afterstate.npz", None)
        save_checkpoint(_state_network(), self.tmp / "td-state.npz", {})
        save_checkpoint(_q_network(), self.tmp / "q-learning.npz", None)
        save_checkpoint(NTupleNetwork(), self.tmp / "mystery.npz", None)
        # Multiple models for one algorithm are disambiguated by run/games.
        save_checkpoint(
            _afterstate_network(),
            self.tmp / "td-afterstate_run01.npz",
            {"algorithm": "td-afterstate", "run": 1, "trained_games": 250_000},
        )
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        models = provider.list_models()
        by_id = {model["id"]: model for model in models}
        self.assertEqual(set(by_id), {"q-learning", "td-state", "td-afterstate", "td-afterstate_run01"})
        self.assertEqual(by_id["q-learning"]["algorithm"], "q-learning")
        self.assertEqual(by_id["q-learning"]["name"], "Q-Learning")
        self.assertIsNone(by_id["q-learning"]["trained_games"])
        self.assertIsNone(by_id["q-learning"]["win_rate"])
        self.assertIsNone(by_id["q-learning"]["mean_score"])
        self.assertIsNone(by_id["q-learning"]["max_tile"])
        self.assertIsNone(by_id["q-learning"]["run"])
        # save_checkpoint always records a created_at timestamp; other metrics stay None.
        self.assertIsInstance(by_id["q-learning"]["created_at"], str)
        self.assertEqual(by_id["q-learning"]["description"], "Q-Learning n-tuple model")
        self.assertEqual(by_id["td-state"]["algorithm"], "td-state")
        self.assertEqual(by_id["td-afterstate"]["algorithm"], "td-afterstate")
        self.assertEqual(by_id["td-afterstate"]["name"], "TD-Afterstate (td-afterstate)")
        self.assertEqual(by_id["td-afterstate_run01"]["name"], "TD-Afterstate (run 01, 250,000 games)")
        self.assertEqual(by_id["td-afterstate_run01"]["trained_games"], 250_000)
        skipped_names = {Path(entry["path"]).name for entry in provider.skipped}
        self.assertEqual(skipped_names, {"mystery.npz"})

    def test_algorithms_filter(self):
        self._write_three_models()
        provider = RLModelProvider(checkpoint_dir=self.tmp, algorithms=["td-afterstate", "q-learning"])
        self.assertEqual(provider.algorithms, ("q-learning", "td-afterstate"))
        self.assertEqual([model["id"] for model in provider.list_models()], ["q-learning", "td-afterstate"])
        only_after = RLModelProvider(checkpoint_dir=self.tmp, algorithms=["td-afterstate"])
        self.assertEqual([model["id"] for model in only_after.list_models()], ["td-afterstate"])
        none = RLModelProvider(checkpoint_dir=self.tmp, algorithms=[])
        self.assertEqual(none.list_models(), [])
        with self.assertRaises(ValueError):
            RLModelProvider(checkpoint_dir=self.tmp, algorithms=["ppo"])

    def test_select_model_returns_descriptor_and_tracks_selection(self):
        self._write_three_models()
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        self.assertIsNone(provider.selected_id)
        self.assertIsNone(provider.selected_model)
        listed = {model["id"]: model for model in provider.list_models()}
        selected = provider.select_model("td-afterstate")
        self.assertEqual(selected, listed["td-afterstate"])
        self.assertEqual(provider.selected_id, "td-afterstate")
        self.assertEqual(provider.selected_model, listed["td-afterstate"])
        self.assertIsNot(provider.selected_model, selected)  # defensive copy
        # Selecting another model switches the selection.
        provider.select_model("q-learning")
        self.assertEqual(provider.selected_id, "q-learning")
        with self.assertRaises(ValueError) as ctx:
            provider.select_model("missing-model")
        message = str(ctx.exception)
        self.assertIn("missing-model", message)
        self.assertIn("q-learning", message)
        self.assertEqual(provider.selected_id, "q-learning")  # unchanged on failure
        with self.assertRaises(ValueError):
            provider.select_model("")

    def test_lazy_loading_metadata_first_and_clear_load_errors(self):
        # Valid metadata + broken weights: listing succeeds (metadata only),
        # selecting fails with a clear RuntimeError.
        metadata_json = json.dumps(
            {"algorithm": "td-afterstate", "trained_games": 500_000, "win_rate": 0.9, "format": "ntuple-v1"}
        )
        with open(self.tmp / "broken-weights.npz", "wb") as handle:
            np.savez(
                handle,
                weights=np.zeros((2, 3), dtype=np.float64),
                metadata=np.array(metadata_json),
            )
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        models = provider.list_models()
        self.assertEqual([model["id"] for model in models], ["broken-weights"])
        self.assertEqual(models[0]["trained_games"], 500_000)
        with self.assertRaises(RuntimeError) as ctx:
            provider.select_model("broken-weights")
        self.assertIn("broken-weights", str(ctx.exception))
        self.assertIsNone(provider.selected_id)

        # A model whose metadata JSON is corrupt is still usable when the file
        # name identifies the algorithm; its metadata fields are simply None.
        with open(self.tmp / "td-afterstate_badmeta.npz", "wb") as handle:
            np.savez(
                handle,
                weights=_afterstate_network().weights,
                tuple_cells=np.asarray(config.TUPLE_CELLS, dtype=np.int8),
                metadata=np.array("{not valid json"),
            )
        provider2 = RLModelProvider(checkpoint_dir=self.tmp)
        models2 = provider2.list_models()
        badmeta = next(model for model in models2 if model["id"] == "td-afterstate_badmeta")
        self.assertEqual(badmeta["algorithm"], "td-afterstate")
        self.assertIsNone(badmeta["win_rate"])
        selected = provider2.select_model("td-afterstate_badmeta")
        self.assertEqual(selected["id"], "td-afterstate_badmeta")
        self.assertEqual(provider2.selected_id, "td-afterstate_badmeta")

    def test_get_provider_factory(self):
        self._write_three_models()
        factory = get_provider(self.tmp)
        self.assertIsInstance(factory, RLModelProvider)
        self.assertEqual(factory.checkpoint_dir, self.tmp)
        self.assertEqual(factory.algorithms, tuple(config.ALGORITHMS))
        filtered = get_provider(self.tmp, algorithms=["td-state"])
        self.assertEqual([model["id"] for model in filtered.list_models()], ["td-state"])
        self.assertIn("RLModelProvider", repr(factory))
        self.assertIn("selected=None", repr(factory))
        factory.select_model("td-state")
        self.assertIn("selected='td-state'", repr(factory))


@unittest.skipUnless(GAME_AVAILABLE, GAME_SKIP_REASON)
class TestProviderActing(unittest.TestCase):
    """choose_action on live GAME games: all algorithms, no mutation, reloading."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        # Three models that all prefer DOWN on SINGLE_TILE.
        save_checkpoint(
            _afterstate_network(Action.DOWN),
            self.tmp / "td-afterstate.npz",
            {"algorithm": "td-afterstate", "trained_games": 500_000, "win_rate": 0.9, "mean_score": 50000.0, "max_tile": 16384, "run": 0},
        )
        save_checkpoint(
            _state_network(Action.DOWN),
            self.tmp / "td-state.npz",
            {"algorithm": "td-state", "trained_games": 500_000, "win_rate": 0.86, "mean_score": 48000.0, "max_tile": 16384, "run": 0},
        )
        save_checkpoint(
            _q_network(Action.DOWN),
            self.tmp / "q-learning.npz",
            {"algorithm": "q-learning", "trained_games": 500_000, "win_rate": 0.48, "mean_score": 20000.0, "max_tile": 8192, "run": 0},
        )

    @staticmethod
    def _game(exponents=SINGLE_TILE):
        return Game2048.from_board(Board.from_exponents(exponents), seed=42)

    def test_choose_action_all_modes_without_mutating_game(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        game = self._game()
        snapshot_before = game.snapshot()
        rng_before = game.rng.getstate()
        for model_id, mode in [
            ("q-learning", "q"),
            ("td-state", "state"),
            ("td-afterstate", "afterstate"),
        ]:
            provider.select_model(model_id)
            action = provider.choose_action(game.copy())  # server passes a clone
            self.assertIsInstance(action, Action)
            self.assertEqual(action, Action.DOWN, model_id)
            self.assertIn(action, game.legal_actions())
            # The provider must not mutate the game it was handed.
            self.assertEqual(game.snapshot(), snapshot_before, model_id)
            self.assertEqual(game.rng.getstate(), rng_before, model_id)
            # Repeated calls are deterministic and side-effect free.
            for _ in range(3):
                self.assertEqual(provider.choose_action(game), Action.DOWN)
            self.assertEqual(game.snapshot(), snapshot_before)
            # The provider agrees with the reference NtupleAgent on the same board.
            agent = NtupleAgent.from_checkpoint(self.tmp / f"{model_id}.npz", mode=mode)
            view = Game2048Env.from_board(game.board)
            self.assertEqual(agent.choose_action(view), action)
            self.assertEqual(agent.action_values(view)[action], agent.action_values(view)[agent.choose_action(view)])
        # A Board can be passed directly as well.
        provider.select_model("td-afterstate")
        self.assertEqual(provider.choose_action(Board.from_exponents(SINGLE_TILE)), Action.DOWN)
        # The snapshot before/after every provider call is unchanged.
        self.assertEqual(game.snapshot(), snapshot_before)
        self.assertEqual(game.rng.getstate(), rng_before)

    def test_state_mode_picks_action_using_expectation(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp, algorithms=["td-state"])
        provider.select_model("td-state")
        game = self._game()
        snapshot = game.snapshot()
        action = provider.choose_action(game)
        # _state_network favours DOWN (top row can remain empty -> V > 0) over RIGHT.
        self.assertEqual(action, Action.DOWN)
        self.assertEqual(game.snapshot(), snapshot)

    def test_auto_selection_and_error_paths(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp, algorithms=["td-afterstate"])
        self.assertIsNone(provider.selected_id)
        self.assertEqual(provider.choose_action(self._game()), Action.DOWN)
        self.assertEqual(provider.selected_id, "td-afterstate")

        empty = RLModelProvider(checkpoint_dir=self.tmp / "empty-dir")
        self.assertEqual(empty.list_models(), [])
        with self.assertRaises(RuntimeError) as ctx:
            empty.choose_action(self._game())
        self.assertIn("no RL models available", str(ctx.exception))

        only_corrupt = self.tmp / "corrupt-only"
        only_corrupt.mkdir()
        (only_corrupt / "bad.npz").write_bytes(b"garbage")
        corrupt_provider = RLModelProvider(checkpoint_dir=only_corrupt)
        self.assertEqual(corrupt_provider.list_models(), [])
        with self.assertRaises(RuntimeError):
            corrupt_provider.choose_action(self._game())

        # Terminal game: no legal actions -> ValueError, game untouched.
        terminal_game = self._game(TERMINAL_BOARD)
        terminal_snapshot = terminal_game.snapshot()
        with self.assertRaises(ValueError) as ctx:
            provider.choose_action(terminal_game)
        self.assertIn("no legal actions", str(ctx.exception))
        self.assertEqual(terminal_game.snapshot(), terminal_snapshot)

        with self.assertRaises(TypeError):
            provider.choose_action(object())

    def test_reloads_when_checkpoint_changes(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp, algorithms=["td-afterstate"])
        provider.select_model("td-afterstate")
        game = self._game()
        self.assertEqual(provider.choose_action(game), Action.DOWN)
        path = self.tmp / "td-afterstate.npz"
        old_mtime = path.stat().st_mtime_ns
        # Replace the checkpoint with one that prefers RIGHT instead of DOWN.
        save_checkpoint(
            _afterstate_network(Action.RIGHT),
            path,
            {"algorithm": "td-afterstate", "trained_games": 600_000, "win_rate": 0.91, "run": 1},
        )
        future_ns = max(old_mtime, time.time_ns()) + 1_000_000_000
        os.utime(path, ns=(future_ns, future_ns))
        # list_models reflects the new metadata; select_model reloads the weights.
        models = provider.list_models()
        self.assertEqual(models[0]["trained_games"], 600_000)
        self.assertEqual(models[0]["run"], 1)
        provider.select_model("td-afterstate")
        self.assertEqual(provider.choose_action(game), Action.RIGHT)
        self.assertEqual(game.snapshot()["board"], [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])

    def test_incompatible_checkpoint_is_rejected_clearly(self):
        bad = self.tmp / "mismatch"
        bad.mkdir()
        # Metadata claims td-state (single network) but weights are Q-shaped.
        save_checkpoint(
            _q_network(Action.DOWN),
            bad / "td-state.npz",
            {"algorithm": "td-state", "trained_games": 1000},
        )
        # Metadata claims q-learning but weights are single-network shaped.
        save_checkpoint(
            _afterstate_network(Action.DOWN),
            bad / "q-learning.npz",
            {"algorithm": "q-learning", "trained_games": 1000},
        )
        provider = RLModelProvider(checkpoint_dir=bad)
        models = provider.list_models()
        self.assertEqual([model["id"] for model in models], ["q-learning", "td-state"])
        for model_id in ("q-learning", "td-state"):
            with self.assertRaises(RuntimeError) as ctx:
                provider.select_model(model_id)
            self.assertIn(model_id, str(ctx.exception))
            self.assertIsNone(provider.selected_id)
        # A valid model in the same directory keeps working after the failures.
        valid_provider = RLModelProvider(checkpoint_dir=self.tmp)
        valid_provider.select_model("td-afterstate")
        self.assertEqual(valid_provider.selected_id, "td-afterstate")
        self.assertEqual(valid_provider.choose_action(self._game()), Action.DOWN)

    def test_filename_only_checkpoint_works(self):
        directory = self.tmp / "filename-only"
        directory.mkdir()
        save_checkpoint(_afterstate_network(Action.DOWN), directory / "td-afterstate.npz", None)
        provider = RLModelProvider(checkpoint_dir=directory)
        models = provider.list_models()
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["id"], "td-afterstate")
        self.assertEqual(models[0]["name"], "TD-Afterstate")
        self.assertIsNone(models[0]["win_rate"])
        self.assertEqual(provider.choose_action(self._game()), Action.DOWN)
        self.assertEqual(provider.selected_id, "td-afterstate")


@unittest.skipUnless(GAME_AVAILABLE and GAME_SERVER_AVAILABLE, GAME_SERVER_SKIP_REASON)
class TestGameServerIntegration(unittest.TestCase):
    """RLModelProvider injected into GAME.server.GameApplication (no sockets)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        _save_afterstate(self.tmp, "td-afterstate", win_rate=0.9062, mean_score=51320.9, max_tile=16384)

    def test_models_payload_and_auto_step(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        app = GameApplication(provider=provider, seed=42, quiet=True)
        payload = app.models_payload()
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["available"])
        models = payload["models"]
        self.assertEqual(len(models), 1)
        model = models[0]
        self.assertEqual(model["id"], "td-afterstate")
        self.assertEqual(model["name"], "TD-Afterstate")
        self.assertEqual(model["algorithm"], "td-afterstate")
        self.assertEqual(model["trained_games"], 500_000)
        self.assertEqual(model["win_rate"], 0.9062)
        self.assertEqual(model["mean_score"], 51320.9)
        self.assertIn("TD-Afterstate n-tuple model", model["description"])
        self.assertEqual(payload["selected"], "td-afterstate")
        self.assertEqual(provider.selected_id, "td-afterstate")

        # Load a crafted board and let the provider play one auto move.
        crafted = Game2048.from_board(Board.from_exponents(SINGLE_TILE), seed=7)
        app.load_game(crafted)
        result = app.auto_step()
        self.assertTrue(result["ok"])
        self.assertEqual(result["action"], "down")
        self.assertEqual(result["requested_action"], "down")
        self.assertFalse(result["fallback"])
        self.assertEqual(result["model_id"], "td-afterstate")
        self.assertEqual(result["model"]["id"], "td-afterstate")
        self.assertTrue(result["changed"])
        self.assertEqual(result["reward"], 0)
        self.assertEqual(app.game.moves, 1)
        # DOWN slid the 2-tile from (0, 0) to (3, 0); one random tile was spawned.
        self.assertEqual(app.game.board.grid[3][0], 2)
        self.assertIsNotNone(result["new_tile"])
        provider_snapshot = app.snapshot()
        self.assertEqual(provider_snapshot["moves"], 1)
        self.assertEqual(provider_snapshot["board"][3][0], 2)

        # Selecting explicitly through the app returns the same model.
        selected = app.select_model("td-afterstate")
        self.assertEqual(selected["selected"], "td-afterstate")
        self.assertEqual(selected["model"]["id"], "td-afterstate")

    def test_empty_provider_reports_unavailable(self):
        empty = RLModelProvider(checkpoint_dir=self.tmp / "empty")
        app = GameApplication(provider=empty, seed=1, quiet=True)
        payload = app.models_payload()
        self.assertTrue(payload["ok"])
        self.assertFalse(payload["available"])
        self.assertEqual(payload["models"], [])
        self.assertIsNone(payload["selected"])
        with self.assertRaises(ApiError) as ctx:
            app.auto_step()
        self.assertEqual(ctx.exception.code, "no_models")

    def test_server_handles_game_over_before_calling_provider(self):
        provider = RLModelProvider(checkpoint_dir=self.tmp)
        app = GameApplication(provider=provider, seed=1, quiet=True)
        app.load_game(Game2048.from_board(Board.from_exponents(TERMINAL_BOARD)))
        with self.assertRaises(ApiError) as ctx:
            app.auto_step()
        self.assertEqual(ctx.exception.code, "game_over")


if __name__ == "__main__":
    unittest.main()
