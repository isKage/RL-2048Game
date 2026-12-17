"""Unit tests for the Deep RL -> GAME web UI adapter and the Deep RL play entry.

Run with::

    python -m unittest tests.deep_rl.test_ui_adapter -v

No trained checkpoint is required: the tests build temporary ``final.pt`` files
with randomly initialised FC-CNN weights of the *real* architecture, so the real
``estimate -> select_action`` inference path is exercised.  The trained
artifacts under ``outputs/checkpoints/deep-rl`` are never read or modified.
"""

from __future__ import annotations

import ast
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from GAME.game2048 import Action, Board, Game2048  # noqa: E402
from GAME.server import ApiError, GameApplication  # noqa: E402
from src.deep_rl.checkpoint import save_checkpoint  # noqa: E402
from src.deep_rl.models import FCCNNGlobal  # noqa: E402
from src.deep_rl.ui_adapter import (  # noqa: E402
    CHECKPOINT_ROOT_ENV,
    DEFAULT_CHECKPOINT_ROOT,
    DeepRLModelProvider,
    create_provider,
)

METHOD_TD = "fc_cnn_td_afterstate"
METHOD_DDQN = "fc_cnn_double_dqn"
ALGORITHM_FOR = {METHOD_TD: "td_afterstate", METHOD_DDQN: "double_dqn"}
OUTPUT_DIM_FOR = {METHOD_TD: 1, METHOD_DDQN: 4}

#: Fixed terminal board: full, no adjacent equal tiles -> no legal action.
TERMINAL_GRID = [[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]
#: A full board that still has merges (all four actions legal).
FULL_MERGEABLE_GRID = [[2, 2, 4, 4], [2, 2, 4, 4], [2, 2, 4, 4], [2, 2, 4, 2]]

#: Boards with deliberately different legal-action sets (checked below):
#: {RIGHT, DOWN}, {DOWN}, {RIGHT, DOWN, LEFT}, all four, all four, {RIGHT, DOWN}.
NON_TERMINAL_BOARDS = [
    ("initial-like", [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    ("only-down", [[2, 4, 8, 16], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    ("three-legal", [[0, 2, 0, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    ("all-four", FULL_MERGEABLE_GRID),
    ("midgame", [[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 0, 0], [0, 0, 0, 2]]),
    ("after-2048", [[2048, 1024, 512, 256], [128, 64, 32, 16], [8, 4, 2, 0], [0, 0, 0, 0]]),
]

#: Canonical final run summaries (shape written by main/train_deep_rl.py).
TD_SUMMARY = {
    "method": METHOD_TD,
    "algorithm": "td_afterstate",
    "training_games": 500_000,
    "eval_games": 1_000,
    "n_train_runs": 1,
    "final_metrics": {
        "winning_rate": 0.912,
        "winning_rate_ci_low": 0.893,
        "winning_rate_ci_high": 0.928,
        "mean_total_score": 55_555.5,
        "mean_total_score_ci_low": 53_000.0,
        "mean_total_score_ci_high": 58_000.0,
        "std_total_score": 12_345.6,
        "max_tile": 16_384,
        "eval_games": 1_000,
    },
    "timing": {"training_cpu_time_s": 1.0, "training_wall_time_s": 2.0},
    "hardware": {"gpu": {"name": "test-gpu"}, "cpu_name": "test-cpu"},
    "final_checkpoint": "outputs/checkpoints/deep-rl/fc_cnn_td_afterstate/final.pt",
}
DDQN_SUMMARY = {
    "method": METHOD_DDQN,
    "algorithm": "double_dqn",
    "training_games": 500_000,
    "eval_games": 1_000,
    "n_train_runs": 1,
    "final_metrics": {
        "winning_rate": 0.845,
        "winning_rate_ci_low": 0.821,
        "winning_rate_ci_high": 0.866,
        "mean_total_score": 42_345.6,
        "mean_total_score_ci_low": 40_000.0,
        "mean_total_score_ci_high": 45_000.0,
        "std_total_score": 9_876.5,
        "max_tile": 8_192,
        "eval_games": 1_000,
    },
}

#: Run in a fresh interpreter: imports the adapter, runs a real inference step,
#: and asserts that no training-side module was imported.
_SUBPROCESS_IMPORT_CHECK = r"""
import sys

root = sys.argv[1]
forbidden = (
    "src.deep_rl.trainers",
    "src.deep_rl.buffers",
    "src.deep_rl.targets",
    "src.deep_rl.rollout",
    "src.deep_rl.env_adapter",
    "src.deep_rl.evaluation",
    "src.deep_rl.reporting",
)

from src.deep_rl.ui_adapter import create_provider
from GAME.game2048 import Game2048

provider = create_provider(root)
models = provider.list_models()
assert len(models) == 2, models
assert provider.loaded_ids == (), provider.loaded_ids
provider.select_model(models[0]["id"])
game = Game2048(seed=20261216)
action = provider.choose_action(game)
assert int(action) in [int(a) for a in game.legal_actions()], action
assert provider.loaded_ids == (models[0]["id"],), provider.loaded_ids
loaded = [name for name in sys.modules if name.startswith("src.deep_rl.")]
bad = [name for name in loaded if any(name == f or name.startswith(f + ".") for f in forbidden)]
assert not bad, bad
assert "src.deep_rl.agents" in sys.modules
print("OK")
"""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write_checkpoint(
    path: Path,
    method: str,
    *,
    training_games: int = 500_000,
    env_steps: int = 12_345_678,
    eval_games: int | None = None,
    final_metrics: dict | None = None,
    model_state: dict | None = None,
) -> Path:
    """Save a temporary FC-CNN checkpoint (random weights, real architecture)."""
    path = Path(path)
    state = model_state if model_state is not None else FCCNNGlobal(OUTPUT_DIM_FOR[method]).state_dict()
    payload: dict = {
        "method": method,
        "algorithm": ALGORITHM_FOR[method],
        "training_games": training_games,
        "env_steps": env_steps,
        "config": {
            "experiment": {
                "method": method,
                "training_games": training_games,
                "eval_games": 1_000,
            }
        },
        "model_state": state,
    }
    if eval_games is not None:
        payload["eval_games"] = eval_games
    if final_metrics is not None:
        payload["final_metrics"] = dict(final_metrics)
    save_checkpoint(path, payload)
    return path


def _write_summary(path: Path, summary: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _game_state(game: Game2048) -> tuple:
    """Complete observable state of a GAME game, used to prove read-only access."""
    return (
        tuple(tuple(row) for row in game.board.grid),
        game.score,
        game.moves,
        game.won,
        game.over,
        tuple(tuple(row) for row in game.tile_ids),
        game.rng.getstate(),
        game._next_tile_id,
    )


class _FakeGame:
    """Minimal Game2048-like object exposing only ``board`` and ``legal_actions``."""

    def __init__(self, board: Board, legal: list[int], *, score: int = 77, moves: int = 12) -> None:
        self.board = board
        # Mix IntEnum and plain ints to prove both are accepted and converted.
        self._legal = [Action(int(a)) if i % 2 == 0 else int(a) for i, a in enumerate(legal)]
        self.score = int(score)
        self.moves = int(moves)

    def legal_actions(self) -> list[Action | int]:
        return list(self._legal)

    def state(self) -> tuple:
        return (tuple(tuple(r) for r in self.board.grid), self.score, self.moves)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
class DeepRLUIAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="deep_rl_ui_adapter_")
        cls.tmp = Path(cls._tmpdir.name)
        cls.root = cls.tmp / "checkpoints" / "deep-rl"
        cls.td_path = cls.root / METHOD_TD / "final.pt"
        cls.ddqn_path = cls.root / METHOD_DDQN / "final.pt"

        # The TD checkpoint carries older / different metrics than its summary:
        # run_summary.json must take precedence.  The DDQN checkpoint has no
        # eval_games / final_metrics, so those fields must come from its summary.
        _write_checkpoint(
            cls.td_path,
            METHOD_TD,
            training_games=499_999,
            eval_games=900,
            final_metrics={"winning_rate": 0.111, "mean_total_score": 111.0},
        )
        _write_checkpoint(cls.ddqn_path, METHOD_DDQN, training_games=500_000)

        # TD: summary only in the canonical logs directory (derived from the
        # outputs/checkpoints/deep-rl layout).
        cls.td_summary_path = _write_summary(
            cls.tmp / "logs" / "deep-rl" / METHOD_TD / "run_summary.json", TD_SUMMARY
        )
        # DDQN: summary stored next to the checkpoint in the run directory.
        cls.ddqn_summary_path = _write_summary(cls.ddqn_path.parent / "run_summary.json", DDQN_SUMMARY)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def provider(self, root: Path | None = None) -> DeepRLModelProvider:
        return DeepRLModelProvider(self.root if root is None else root)

    # -- model discovery ---------------------------------------------------
    def test_list_models_returns_two_canonical_models_and_summary_metrics(self) -> None:
        provider = self.provider()
        models = provider.list_models()

        self.assertEqual([m["id"] for m in models], [METHOD_TD, METHOD_DDQN])
        self.assertEqual([m["name"] for m in models], ["FC-CNN+TD-Afterstate", "FC-CNN+Double DQN"])
        self.assertEqual([m["algorithm"] for m in models], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(provider.skipped, [])
        # Listing models is metadata-only: no weights have been loaded.
        self.assertEqual(provider.loaded_ids, ())

        required = {
            "id",
            "name",
            "algorithm",
            "trained_games",
            "eval_games",
            "win_rate",
            "mean_score",
            "description",
            "checkpoint",
        }
        for model in models:
            self.assertTrue(required.issubset(model.keys()), sorted(model.keys()))
            self.assertEqual(model["algorithm_label"], model["name"])
            self.assertEqual(Path(model["checkpoint"]), Path(model["path"]).resolve())
            self.assertTrue(Path(model["checkpoint"]).is_file())
            self.assertIsInstance(model["description"], str)
            self.assertTrue(model["description"])

        td, ddqn = models
        # The run summary wins over the older metrics stored inside the checkpoint.
        self.assertEqual(td["trained_games"], 500_000)
        self.assertEqual(td["eval_games"], 1_000)
        self.assertAlmostEqual(td["win_rate"], 0.912)
        self.assertAlmostEqual(td["mean_score"], 55_555.5)
        self.assertAlmostEqual(td["std_score"], 12_345.6)
        self.assertEqual(td["max_tile"], 16_384)
        self.assertAlmostEqual(td["win_rate_ci_low"], 0.893)
        self.assertAlmostEqual(td["win_rate_ci_high"], 0.928)
        self.assertAlmostEqual(td["mean_score_ci_low"], 53_000.0)
        self.assertAlmostEqual(td["mean_score_ci_high"], 58_000.0)
        self.assertEqual(td["n_train_runs"], 1)
        self.assertEqual(Path(td["summary_path"]), self.td_summary_path.resolve())
        self.assertIn("500,000 training games", td["description"])
        self.assertIn("91.20%", td["description"])
        self.assertIn("55,555.5", td["description"])
        self.assertIn("TD-afterstate", td["description"])

        self.assertEqual(ddqn["trained_games"], 500_000)
        self.assertEqual(ddqn["eval_games"], 1_000)
        self.assertAlmostEqual(ddqn["win_rate"], 0.845)
        self.assertAlmostEqual(ddqn["mean_score"], 42_345.6)
        self.assertAlmostEqual(ddqn["win_rate_ci_low"], 0.821)
        self.assertAlmostEqual(ddqn["win_rate_ci_high"], 0.866)
        self.assertEqual(Path(ddqn["summary_path"]), self.ddqn_summary_path.resolve())
        self.assertIn("Double DQN", ddqn["description"])
        self.assertIn("84.50%", ddqn["description"])

        # Callers get fresh dictionaries: mutating a returned card cannot poison the provider.
        models[0]["win_rate"] = 123.0
        models[0]["name"] = "mutated"
        self.assertAlmostEqual(provider.list_models()[0]["win_rate"], 0.912)
        self.assertEqual(provider.list_models()[0]["name"], "FC-CNN+TD-Afterstate")

    def test_list_models_reads_checkpoint_metadata_when_no_summary_exists(self) -> None:
        root = self.tmp / "cases" / "metadata_only"
        _write_checkpoint(
            root / METHOD_TD / "final.pt",
            METHOD_TD,
            training_games=4_321,
            env_steps=98_765,
            eval_games=777,
            final_metrics={"winning_rate": 0.5, "mean_total_score": 2_222.5},
        )
        _write_checkpoint(
            root / METHOD_DDQN / "final.pt",
            METHOD_DDQN,
            training_games=111,
            env_steps=222,
        )

        provider = self.provider(root)
        models = provider.list_models()
        self.assertEqual([m["id"] for m in models], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(provider.skipped, [])
        self.assertEqual(provider.loaded_ids, ())  # metadata is read, agents are not built

        td, ddqn = models
        self.assertEqual(td["trained_games"], 4_321)
        self.assertEqual(td["eval_games"], 777)
        self.assertEqual(td["env_steps"], 98_765)
        self.assertAlmostEqual(td["win_rate"], 0.5)
        self.assertAlmostEqual(td["mean_score"], 2_222.5)
        self.assertIsNone(td["summary_path"])

        # Missing fields are None (never fabricated from config / defaults) and do not fail listing.
        self.assertEqual(ddqn["trained_games"], 111)
        self.assertEqual(ddqn["env_steps"], 222)
        self.assertIsNone(ddqn["eval_games"])
        self.assertIsNone(ddqn["win_rate"])
        self.assertIsNone(ddqn["mean_score"])
        self.assertIsNone(ddqn["max_tile"])
        self.assertIsInstance(ddqn["description"], str)
        self.assertIn("111 training games", ddqn["description"])
        self.assertNotIn("%", ddqn["description"])

    def test_run_summary_aliases_and_broken_summary_fallback(self) -> None:
        base = self.tmp / "cases" / "aliases"
        root = base / "checkpoints" / "deep-rl"
        path = root / METHOD_TD / "final.pt"
        _write_checkpoint(
            path,
            METHOD_TD,
            training_games=99,
            final_metrics={"winning_rate": 0.2, "mean_total_score": 20.0},
        )
        # Alias keys at the top level plus metrics nested under "evaluation".
        _write_summary(
            base / "logs" / "deep-rl" / METHOD_TD / "run_summary.json",
            {
                "method": METHOD_TD,
                "win_rate": 0.75,
                "mean_score": 12_345.0,
                "evaluation_games": 500,
                "training_games": 100_000,
                "evaluation": {
                    "winning_rate": 0.75,
                    "mean_total_score": 12_345.0,
                    "eval_games": 500,
                },
            },
        )
        provider = self.provider(root)
        cards = provider.list_models()
        self.assertEqual(len(cards), 1)
        card = cards[0]
        self.assertEqual(card["trained_games"], 100_000)
        self.assertEqual(card["eval_games"], 500)
        self.assertAlmostEqual(card["win_rate"], 0.75)
        self.assertAlmostEqual(card["mean_score"], 12_345.0)
        self.assertEqual(provider.skipped, [])

        # A corrupt run_summary.json must not break model listing: fall back to
        # the checkpoint metadata and report nothing as skipped.
        broken_root = self.tmp / "cases" / "broken_summary"
        broken_path = broken_root / METHOD_TD / "final.pt"
        _write_checkpoint(
            broken_path,
            METHOD_TD,
            training_games=55,
            final_metrics={"winning_rate": 0.33, "mean_total_score": 333.0},
        )
        (broken_path.parent / "run_summary.json").write_text("{ not json", encoding="utf-8")
        broken = self.provider(broken_root)
        broken_models = broken.list_models()
        self.assertEqual(len(broken_models), 1)
        self.assertEqual(broken_models[0]["trained_games"], 55)
        self.assertAlmostEqual(broken_models[0]["win_rate"], 0.33)
        self.assertEqual(broken.skipped, [])

    def test_select_model_is_lazy_and_rejects_unknown_ids(self) -> None:
        provider = self.provider()
        self.assertEqual(len(provider.list_models()), 2)
        self.assertEqual(provider.loaded_ids, ())
        self.assertIsNone(provider.selected_id)
        self.assertIsNone(provider.selected_model)

        td = provider.select_model(METHOD_TD)
        self.assertEqual(td["id"], METHOD_TD)
        self.assertEqual(provider.selected_id, METHOD_TD)
        self.assertEqual(provider.selected_model["id"], METHOD_TD)
        self.assertEqual(provider.loaded_ids, (METHOD_TD,))

        # Selecting again reuses the cached agent; listing never loads the other one.
        self.assertEqual(provider.select_model(METHOD_TD)["id"], METHOD_TD)
        self.assertEqual(provider.loaded_ids, (METHOD_TD,))
        self.assertEqual([m["id"] for m in provider.list_models()], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(provider.loaded_ids, (METHOD_TD,))

        ddqn = provider.select_model(METHOD_DDQN)
        self.assertEqual(ddqn["id"], METHOD_DDQN)
        self.assertEqual(provider.selected_id, METHOD_DDQN)
        self.assertEqual(set(provider.loaded_ids), {METHOD_TD, METHOD_DDQN})

        with self.assertRaises(ValueError) as ctx:
            provider.select_model("no_such_model")
        message = str(ctx.exception)
        self.assertIn("no_such_model", message)
        self.assertIn("available models", message)
        self.assertIn(METHOD_TD, message)
        self.assertIn(METHOD_DDQN, message)
        # Unknown ids must not disturb the current selection.
        self.assertEqual(provider.selected_id, METHOD_DDQN)

        with self.assertRaises(ValueError):
            provider.select_model(None)  # type: ignore[arg-type]
        self.assertEqual(provider.selected_id, METHOD_DDQN)

        # Without an explicit selection, the first available model is auto-selected.
        fresh = self.provider()
        game = Game2048(seed=1234)
        action = fresh.choose_action(game)
        self.assertIn(action, [int(a) for a in game.legal_actions()])
        self.assertEqual(fresh.selected_id, METHOD_TD)
        self.assertEqual(fresh.loaded_ids, (METHOD_TD,))

    # -- acting ------------------------------------------------------------
    def test_choose_action_returns_legal_action_and_never_mutates_game(self) -> None:
        provider = self.provider()
        covered_legal_sets: set[tuple[int, ...]] = set()
        for model_id in (METHOD_TD, METHOD_DDQN):
            provider.select_model(model_id)
            for label, grid in NON_TERMINAL_BOARDS:
                with self.subTest(model=model_id, board=label):
                    game = Game2048.from_board(Board(grid), score=1234, moves=321, seed=99)
                    before_state = _game_state(game)
                    before_grid = tuple(tuple(row) for row in game.board.grid)
                    legal = [int(a) for a in game.legal_actions()]
                    self.assertTrue(legal)
                    self.assertEqual([int(a) for a in game.board.legal_actions()], legal)
                    covered_legal_sets.add(tuple(legal))

                    action = provider.choose_action(game)

                    self.assertIs(type(action), int)
                    self.assertIn(action, legal)
                    # Read-only: board, score, moves, flags, tile ids and RNG state are untouched.
                    self.assertEqual(_game_state(game), before_state)
                    self.assertEqual(tuple(tuple(row) for row in game.board.grid), before_grid)
                    # Greedy + seeded tie-break: the same board always yields the same action.
                    self.assertEqual(provider.choose_action(game), action)

        # The fixtures really covered one-action, three-action and all-four-action decisions.
        self.assertIn((Action.DOWN.value,), covered_legal_sets)
        self.assertIn((Action.RIGHT.value, Action.DOWN.value, Action.LEFT.value), covered_legal_sets)
        self.assertIn((0, 1, 2, 3), covered_legal_sets)

        # A board that has already reached 2048 is "won" but the game continues.
        after_2048 = next(grid for label, grid in NON_TERMINAL_BOARDS if label == "after-2048")
        game = Game2048.from_board(Board(after_2048), score=20_000, moves=1_000, seed=5)
        self.assertTrue(game.won)
        self.assertFalse(game.over)
        state = _game_state(game)
        action = provider.choose_action(game)
        self.assertIn(action, [int(a) for a in game.legal_actions()])
        self.assertEqual(_game_state(game), state)

        # A plain GAME Board is accepted as well as a Game2048.
        board = Board(NON_TERMINAL_BOARDS[2][1])
        board_before = tuple(tuple(row) for row in board.grid)
        action = provider.choose_action(board)
        self.assertIn(action, [int(a) for a in board.legal_actions()])
        self.assertEqual(tuple(tuple(row) for row in board.grid), board_before)

    def test_zero_weight_ties_are_resolved_deterministically_and_legally(self) -> None:
        """All scores tie: the seeded tie-break still yields legal, repeatable actions."""
        root = self.tmp / "cases" / "zero_weights"
        for method in (METHOD_TD, METHOD_DDQN):
            zero_state = {
                key: value * 0
                for key, value in FCCNNGlobal(OUTPUT_DIM_FOR[method]).state_dict().items()
            }
            _write_checkpoint(root / method / "final.pt", method, model_state=zero_state)

        provider = self.provider(root)
        for method in (METHOD_TD, METHOD_DDQN):
            provider.select_model(method)
            for label, grid in NON_TERMINAL_BOARDS:
                with self.subTest(model=method, board=label):
                    game = Game2048.from_board(Board(grid), score=5, moves=2, seed=1)
                    legal = [int(a) for a in game.legal_actions()]
                    before = _game_state(game)
                    first = provider.choose_action(game)
                    second = provider.choose_action(game)
                    self.assertIn(first, legal)
                    self.assertEqual(first, second)
                    self.assertEqual(_game_state(game), before)

    def test_choose_action_passes_restricted_legal_actions_to_agent(self) -> None:
        grid = [[0, 2, 0, 4], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        board_legal = [Action.RIGHT.value, Action.DOWN.value, Action.LEFT.value]
        provider = self.provider()

        for model_id in (METHOD_TD, METHOD_DDQN):
            provider.select_model(model_id)
            agent = provider._loaded[model_id][2]
            seen: list[list[int]] = []
            original = agent.select_action

            def recording(board, legal, _original=original, _seen=seen):  # type: ignore[no-untyped-def]
                _seen.append(list(legal))
                return _original(board, legal)

            agent.select_action = recording
            try:
                # Every non-empty subset of legal actions: the adapter must pass
                # exactly game.legal_actions() and only ever return one of them.
                for size in range(1, len(board_legal) + 1):
                    for subset in itertools.combinations(board_legal, size):
                        subset_list = list(subset)
                        game = _FakeGame(Board(grid), subset_list, score=77, moves=12)
                        before = game.state()
                        seen.clear()
                        action = provider.choose_action(game)
                        self.assertIs(type(action), int)
                        self.assertIn(action, subset_list)
                        self.assertEqual(seen, [subset_list])
                        self.assertEqual(game.state(), before)
                # Single-action subset: the only legal action is returned regardless of scores.
                for only in board_legal:
                    game = _FakeGame(Board(grid), [only])
                    seen.clear()
                    self.assertEqual(provider.choose_action(game), only)
                    self.assertEqual(seen, [[only]])
            finally:
                agent.select_action = original

    def test_terminal_games_raise_value_error_and_never_call_agent(self) -> None:
        provider = self.provider()
        provider.select_model(METHOD_TD)
        agent = provider._loaded[METHOD_TD][2]
        calls: list[int] = []
        original = agent.select_action

        def recording(board, legal):  # type: ignore[no-untyped-def]
            calls.append(1)
            return original(board, legal)

        agent.select_action = recording
        try:
            # A real finished GAME game: over=True, legal_actions() == [].
            game = Game2048.from_board(Board(TERMINAL_GRID), seed=1)
            self.assertTrue(game.over)
            self.assertEqual(game.legal_actions(), [])
            before = _game_state(game)
            with self.assertRaises(ValueError) as ctx:
                provider.choose_action(game)
            self.assertIn("no legal actions", str(ctx.exception))
            self.assertEqual(calls, [])
            self.assertEqual(_game_state(game), before)

            # A Game2048-like object whose legal_actions() is empty.
            fake = _FakeGame(Board(TERMINAL_GRID), [], score=88, moves=13)
            fake_before = fake.state()
            with self.assertRaises(ValueError) as ctx:
                provider.choose_action(fake)
            self.assertIn("no legal actions", str(ctx.exception))
            self.assertEqual(calls, [])
            self.assertEqual(fake.state(), fake_before)
        finally:
            agent.select_action = original

    # -- empty / missing roots, single file, factory ------------------------
    def test_missing_empty_roots_and_single_file_roots(self) -> None:
        missing = self.tmp / "cases" / "does_not_exist"
        provider = self.provider(missing)
        self.assertEqual(provider.checkpoint_root, missing.resolve())
        self.assertEqual(provider.list_models(), [])
        self.assertEqual(provider.skipped, [])
        with self.assertRaises(RuntimeError) as ctx:
            provider.choose_action(Game2048(seed=1))
        message = str(ctx.exception)
        self.assertIn("no usable Deep RL models", message)
        self.assertIn(str(missing.resolve()), message)
        with self.assertRaises(ValueError):
            provider.select_model(METHOD_TD)

        empty = self.tmp / "cases" / "empty_root"
        empty.mkdir(parents=True, exist_ok=True)
        empty_provider = self.provider(empty)
        self.assertEqual(empty_provider.list_models(), [])
        with self.assertRaises(RuntimeError):
            empty_provider.choose_action(Game2048(seed=1))

        # Root pointing at a non-existent .pt file behaves like an empty root.
        no_file = self.provider(self.tmp / "cases" / "no_such_file.pt")
        self.assertEqual(no_file.list_models(), [])
        with self.assertRaises(RuntimeError):
            no_file.choose_action(Game2048(seed=1))

        # A single .pt file can be passed directly (id = method, metadata from its summary).
        td_single = self.provider(self.td_path)
        td_models = td_single.list_models()
        self.assertEqual([m["id"] for m in td_models], [METHOD_TD])
        self.assertEqual(td_models[0]["name"], "FC-CNN+TD-Afterstate")
        self.assertEqual(Path(td_models[0]["checkpoint"]), self.td_path.resolve())
        self.assertAlmostEqual(td_models[0]["win_rate"], 0.912)
        self.assertEqual(td_single.loaded_ids, ())
        action = td_single.choose_action(Game2048(seed=3))
        self.assertIn(action, range(4))
        self.assertEqual(td_single.selected_id, METHOD_TD)

        # A run directory containing final.pt can be passed directly as well.
        run_dir = self.provider(self.ddqn_path.parent)
        run_models = run_dir.list_models()
        self.assertEqual([m["id"] for m in run_models], [METHOD_DDQN])
        self.assertEqual(run_models[0]["name"], "FC-CNN+Double DQN")
        self.assertAlmostEqual(run_models[0]["win_rate"], 0.845)
        self.assertEqual(run_dir.loaded_ids, ())
        self.assertEqual(run_dir.choose_action(Game2048(seed=4)), run_dir.choose_action(Game2048(seed=4)))

    def test_create_provider_factory_with_optional_root_and_env_override(self) -> None:
        explicit = create_provider(self.root)
        self.assertIsInstance(explicit, DeepRLModelProvider)
        self.assertEqual(explicit.checkpoint_root, self.root.resolve())
        self.assertEqual(explicit.checkpoint_dir, explicit.checkpoint_root)
        self.assertEqual([m["id"] for m in explicit.list_models()], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(explicit.loaded_ids, ())

        # ``checkpoint_dir`` is accepted as an alias for ``checkpoint_root``.
        alias = DeepRLModelProvider(checkpoint_dir=self.root)
        self.assertEqual(alias.checkpoint_root, self.root.resolve())
        self.assertEqual(alias.checkpoint_dir, alias.checkpoint_root)
        with self.assertRaises(ValueError):
            DeepRLModelProvider(checkpoint_root=self.root, checkpoint_dir=self.tmp)

        # Zero-argument factory honours DEEP_RL_CHECKPOINT_ROOT (used by main/play.py --provider).
        with mock.patch.dict(os.environ, {CHECKPOINT_ROOT_ENV: str(self.root)}, clear=False):
            from_env = create_provider()
        self.assertEqual(from_env.checkpoint_root, self.root.resolve())
        self.assertIsInstance(from_env, DeepRLModelProvider)

        # Explicit argument wins over the environment variable.
        with mock.patch.dict(os.environ, {CHECKPOINT_ROOT_ENV: str(self.tmp / "elsewhere")}, clear=False):
            explicit_wins = create_provider(self.root)
        self.assertEqual(explicit_wins.checkpoint_root, self.root.resolve())

        # With no argument and no env var: project-root relative default.
        env_without_override = {k: v for k, v in os.environ.items() if k != CHECKPOINT_ROOT_ENV}
        with mock.patch.dict(os.environ, env_without_override, clear=True):
            default_provider = create_provider()
        self.assertEqual(default_provider.checkpoint_root, DEFAULT_CHECKPOINT_ROOT.resolve())
        self.assertEqual(DEFAULT_CHECKPOINT_ROOT, PROJECT_ROOT / "outputs" / "checkpoints" / "deep-rl")
        self.assertEqual(default_provider.loaded_ids, ())

    # -- broken checkpoints -------------------------------------------------
    def test_corrupt_checkpoint_without_summary_is_skipped(self) -> None:
        root = self.tmp / "cases" / "corrupt_plain"
        bad_path = root / METHOD_TD / "final.pt"
        bad_path.parent.mkdir(parents=True, exist_ok=True)
        bad_path.write_bytes(b"this is not a torch checkpoint")

        provider = self.provider(root)
        self.assertEqual(provider.list_models(), [])
        self.assertEqual(len(provider.skipped), 1)
        self.assertEqual(Path(provider.skipped[0]["path"]), bad_path.resolve())
        self.assertIn("cannot read checkpoint metadata", provider.skipped[0]["reason"])

        with self.assertRaises(RuntimeError) as ctx:
            provider.choose_action(Game2048(seed=1))
        message = str(ctx.exception)
        self.assertIn("no usable Deep RL models", message)
        self.assertIn("skipped", message)
        # Requesting the skipped method's id reports the load problem (RuntimeError),
        # while a truly unknown id is a ValueError.
        with self.assertRaises(RuntimeError) as ctx:
            provider.select_model(METHOD_TD)
        self.assertIn("failed to load model", str(ctx.exception))
        self.assertIn("cannot read checkpoint metadata", str(ctx.exception))
        with self.assertRaises(ValueError):
            provider.select_model("completely_unknown_model")

    def test_corrupt_bytes_with_summary_are_skipped_by_the_container_check(self) -> None:
        root = self.tmp / "cases" / "corrupt_with_summary"
        bad_path = root / METHOD_TD / "final.pt"
        bad_path.parent.mkdir(parents=True, exist_ok=True)
        _write_summary(bad_path.parent / "run_summary.json", TD_SUMMARY)
        bad_path.write_bytes(b"corrupted after the summary was written")

        provider = self.provider(root)
        self.assertEqual(provider.list_models(), [])
        self.assertEqual(len(provider.skipped), 1)
        self.assertEqual(Path(provider.skipped[0]["path"]), bad_path.resolve())
        self.assertIn("not a readable torch checkpoint archive", provider.skipped[0]["reason"])
        with self.assertRaises(RuntimeError) as ctx:
            provider.choose_action(Game2048(seed=1))
        self.assertIn("no usable Deep RL models", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            provider.select_model(METHOD_TD)
        message = str(ctx.exception)
        self.assertIn("failed to load model", message)
        self.assertIn("not a readable torch checkpoint archive", message)

    def test_unloadable_checkpoint_with_summary_raises_clear_runtime_error_on_load(self) -> None:
        mixed = self.tmp / "cases" / "mixed" / "checkpoints" / "deep-rl"
        td_copy = mixed / METHOD_TD / "final.pt"
        ddqn_copy = mixed / METHOD_DDQN / "final.pt"
        td_copy.parent.mkdir(parents=True, exist_ok=True)
        ddqn_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.td_path, td_copy)
        # A structurally valid torch archive with a summary, but the weights are not
        # a matching state dict -> the real from_checkpoint load must fail clearly.
        _write_checkpoint(ddqn_copy, METHOD_DDQN, model_state={"bogus_weight": 1})
        _write_summary(ddqn_copy.parent / "run_summary.json", DDQN_SUMMARY)

        provider = self.provider(mixed)
        # Metadata comes from the summary; listing cannot know the weights are bad.
        self.assertEqual([m["id"] for m in provider.list_models()], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(provider.loaded_ids, ())

        provider.select_model(METHOD_TD)
        self.assertEqual(provider.selected_id, METHOD_TD)
        self.assertEqual(provider.loaded_ids, (METHOD_TD,))

        with self.assertRaises(RuntimeError) as ctx:
            provider.select_model(METHOD_DDQN)
        message = str(ctx.exception)
        self.assertIn("failed to load checkpoint", message)
        self.assertIn(str(ddqn_copy.resolve()), message)
        self.assertIn(METHOD_DDQN, message)
        # Never a silent random action: the previously selected model stays selected.
        self.assertEqual(provider.selected_id, METHOD_TD)
        self.assertEqual(provider.loaded_ids, (METHOD_TD,))
        self.assertTrue(
            any(
                Path(item["path"]) == ddqn_copy.resolve()
                and "failed to load checkpoint" in item["reason"]
                for item in provider.skipped
            ),
            provider.skipped,
        )

        action = provider.choose_action(Game2048(seed=123))
        self.assertIn(action, range(4))
        self.assertEqual(provider.selected_id, METHOD_TD)

        # After the failed load the broken checkpoint is excluded from model listings.
        remaining = provider.list_models()
        self.assertEqual([m["id"] for m in remaining], [METHOD_TD])
        self.assertTrue(
            any(Path(item["path"]) == ddqn_copy.resolve() for item in provider.skipped),
            provider.skipped,
        )

        # A fresh provider whose only model is unloadable+summarised: load error, then no usable model.
        only_bad = self.tmp / "cases" / "only_bad" / "checkpoints" / "deep-rl"
        bad_path = only_bad / METHOD_DDQN / "final.pt"
        _write_checkpoint(bad_path, METHOD_DDQN, model_state={"bogus_weight": 1})
        _write_summary(bad_path.parent / "run_summary.json", DDQN_SUMMARY)
        only = self.provider(only_bad)
        self.assertEqual([m["id"] for m in only.list_models()], [METHOD_DDQN])
        with self.assertRaises(RuntimeError):
            only.select_model(METHOD_DDQN)
        self.assertIsNone(only.selected_id)
        self.assertEqual(only.loaded_ids, ())
        with self.assertRaises(RuntimeError) as ctx:
            only.choose_action(Game2048(seed=1))
        self.assertIn("no usable Deep RL models", str(ctx.exception))
        self.assertEqual(only.list_models(), [])

    def test_mismatched_weights_and_missing_checkpoint_files_raise_clear_errors(self) -> None:
        # Valid torch file, declared Double DQN, but carries scalar-head (output_dim=1)
        # weights -> the real from_checkpoint path must reject it with a clear message.
        mismatch_root = self.tmp / "cases" / "mismatch"
        mismatch_path = mismatch_root / METHOD_DDQN / "final.pt"
        _write_checkpoint(mismatch_path, METHOD_DDQN, model_state=FCCNNGlobal(1).state_dict())
        mismatch = self.provider(mismatch_root)
        self.assertEqual([m["id"] for m in mismatch.list_models()], [METHOD_DDQN])
        with self.assertRaises(RuntimeError) as ctx:
            mismatch.select_model(METHOD_DDQN)
        message = str(ctx.exception)
        self.assertIn("failed to load checkpoint", message)
        self.assertIn(str(mismatch_path.resolve()), message)
        self.assertTrue(any("failed to load checkpoint" in item["reason"] for item in mismatch.skipped))
        self.assertEqual(mismatch.selected_id, None)
        self.assertEqual(mismatch.loaded_ids, ())

        # Checkpoint disappears between listing and selection: clear errors, no stale card.
        vanish_root = self.tmp / "cases" / "vanishing"
        vanish_path = vanish_root / METHOD_TD / "final.pt"
        vanish_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.td_path, vanish_path)
        vanish = self.provider(vanish_root)
        self.assertEqual([m["id"] for m in vanish.list_models()], [METHOD_TD])
        vanish_path.unlink()
        self.assertEqual(vanish.list_models(), [])
        with self.assertRaises(ValueError) as ctx:
            vanish.select_model(METHOD_TD)
        self.assertIn("unknown Deep RL model id", str(ctx.exception))
        with self.assertRaises(RuntimeError) as ctx:
            vanish.choose_action(Game2048(seed=2))
        self.assertIn("no usable Deep RL models", str(ctx.exception))

    # -- inference-only / training-module isolation --------------------------
    def test_inference_path_does_not_import_training_modules(self) -> None:
        source_path = PROJECT_ROOT / "src" / "deep_rl" / "ui_adapter.py"
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append("." * node.level + (node.module or ""))
        forbidden_tokens = (
            "trainers",
            "buffers",
            "targets",
            "rollout",
            "env_adapter",
            "evaluation",
            "reporting",
            "torch.optim",
            "matplotlib",
            "numba",
        )
        for token in forbidden_tokens:
            offending = [name for name in imported if token in name]
            self.assertEqual(
                offending, [], f"ui_adapter.py must not import {token!r}: {offending}"
            )
        # It must import torch only indirectly through the inference agents/checkpoint.
        self.assertNotIn("torch", imported)
        self.assertTrue(any(name.endswith("agents") for name in imported), imported)

        # Fresh interpreter: import + list + load + one inference step, then check sys.modules.
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        completed = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_IMPORT_CHECK, str(self.root)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            env=env,
        )
        self.assertEqual(
            completed.returncode,
            0,
            f"subprocess failed\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )
        self.assertIn("OK", completed.stdout)

    # -- real GAME server application wiring --------------------------------
    def test_game_server_application_uses_the_deep_rl_provider(self) -> None:
        provider = self.provider()
        app = GameApplication(provider=provider, seed=20261216, quiet=True)

        payload = app.models_payload()
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["available"])
        self.assertEqual([m["id"] for m in payload["models"]], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(payload["selected"], METHOD_TD)
        self.assertEqual(provider.selected_id, METHOD_TD)
        self.assertEqual(provider.loaded_ids, (METHOD_TD,))

        step = app.auto_step()
        self.assertTrue(step["ok"])
        self.assertFalse(step["fallback"])
        self.assertEqual(step["model_id"], METHOD_TD)
        self.assertEqual(step["requested_action"], step["action"])
        self.assertEqual(step["moves"], 1)

        selection = app.select_model(METHOD_DDQN)
        self.assertEqual(selection["selected"], METHOD_DDQN)
        self.assertEqual(provider.selected_id, METHOD_DDQN)
        step2 = app.auto_step()
        self.assertFalse(step2["fallback"])
        self.assertEqual(step2["model_id"], METHOD_DDQN)
        self.assertEqual(step2["moves"], 2)

        # The server itself must not call the provider for a finished game.
        app.load_game(Game2048.from_board(Board(TERMINAL_GRID), seed=1))
        calls: list[object] = []
        original = provider.choose_action

        def counting(game):  # type: ignore[no-untyped-def]
            calls.append(game)
            return original(game)

        provider.choose_action = counting  # type: ignore[method-assign]
        try:
            with self.assertRaises(ApiError) as ctx:
                app.auto_step()
        finally:
            provider.choose_action = original  # type: ignore[method-assign]
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(ctx.exception.code, "game_over")
        self.assertEqual(calls, [])

    # -- play entry point ----------------------------------------------------
    def test_play_deep_rl_help_lists_the_required_options(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main" / "play_deep_rl.py"), "--help"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for flag in (
            "--host",
            "--port",
            "--open-browser",
            "--seed",
            "--checkpoint-root",
            "--no-models",
            "--quiet",
        ):
            self.assertIn(flag, completed.stdout)
        self.assertIn("outputs/checkpoints/deep-rl", completed.stdout)

    def test_play_deep_rl_main_injects_provider_and_starts_the_existing_server(self) -> None:
        from main import play_deep_rl

        captured: dict = {}

        def fake_run_server(**kwargs):  # type: ignore[no-untyped-def]
            captured.clear()
            captured.update(kwargs)
            return 0

        out, err = io.StringIO(), io.StringIO()
        with mock.patch("GAME.server.run_server", new=fake_run_server):
            with redirect_stdout(out), redirect_stderr(err):
                code = play_deep_rl.main(
                    [
                        "--checkpoint-root",
                        str(self.root),
                        "--port",
                        "0",
                        "--open-browser",
                        "--seed",
                        "7",
                        "--quiet",
                    ]
                )
        self.assertEqual(code, 0, err.getvalue())
        provider = captured["provider"]
        self.assertIsInstance(provider, DeepRLModelProvider)
        self.assertEqual(provider.checkpoint_root, self.root.resolve())
        self.assertEqual(provider.loaded_ids, ())  # startup lists models only; weights stay lazy
        self.assertEqual([m["id"] for m in provider.list_models()], [METHOD_TD, METHOD_DDQN])
        self.assertEqual(captured["host"], "127.0.0.1")
        self.assertEqual(captured["port"], 0)
        self.assertIs(captured["open_browser"], True)
        self.assertEqual(captured["seed"], 7)
        self.assertIs(captured["quiet"], True)
        text = out.getvalue()
        self.assertIn("Deep RL models available", text)
        self.assertIn("FC-CNN+TD-Afterstate", text)
        self.assertIn("FC-CNN+Double DQN", text)

        # --no-models: manual play only, no provider injected, torch not needed.
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("GAME.server.run_server", new=fake_run_server):
            with redirect_stdout(out), redirect_stderr(err):
                code = play_deep_rl.main(["--no-models", "--port", "8123"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertIsNone(captured["provider"])
        self.assertEqual(captured["port"], 8123)
        self.assertIn("manual play only", out.getvalue())

        # Missing checkpoint root: friendly message, provider still injected, server still starts.
        empty = self.tmp / "cases" / "entry_empty_root"
        empty.mkdir(parents=True, exist_ok=True)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("GAME.server.run_server", new=fake_run_server):
            with redirect_stdout(out), redirect_stderr(err):
                code = play_deep_rl.main(["--checkpoint-root", str(empty), "--port", "0"])
        self.assertEqual(code, 0, err.getvalue())
        provider = captured["provider"]
        self.assertIsInstance(provider, DeepRLModelProvider)
        self.assertEqual(provider.list_models(), [])
        merged = out.getvalue() + err.getvalue()
        self.assertIn("no Deep RL models found", merged)
        self.assertIn("manual play still works", merged)

    def test_existing_main_play_can_load_the_create_provider_factory(self) -> None:
        from main.play import _load_provider

        env_without_override = {k: v for k, v in os.environ.items() if k != CHECKPOINT_ROOT_ENV}
        with mock.patch.dict(os.environ, env_without_override, clear=True):
            provider = _load_provider("src.deep_rl.ui_adapter:create_provider")
        self.assertIsInstance(provider, DeepRLModelProvider)
        self.assertEqual(provider.checkpoint_root, DEFAULT_CHECKPOINT_ROOT.resolve())
        self.assertEqual(provider.loaded_ids, ())
        self.assertTrue(callable(provider.list_models))
        self.assertTrue(callable(provider.select_model))
        self.assertTrue(callable(provider.choose_action))


if __name__ == "__main__":
    unittest.main(verbosity=2)
