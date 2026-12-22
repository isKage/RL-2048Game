"""Tests for the standalone post_decision GAME PolicyProvider (serving.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.post_decision import config
from src.post_decision.checkpoint import load_checkpoint, save_checkpoint


class BoardPackingTests(unittest.TestCase):
    def test_board_to_int_roundtrip(self):
        from src.post_decision.serving import board_to_int

        grid = [[1, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [4, 0, 0, 5]]
        value = board_to_int(grid)
        got = [(value >> (4 * i)) & 0xF for i in range(16)]
        self.assertEqual(
            got,
            [1, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 4, 0, 0, 5],
        )

    def test_board_to_int_from_board_object(self):
        from src.post_decision.serving import board_to_int

        try:
            from GAME.game2048 import Board
        except Exception:  # pragma: no cover
            self.skipTest("GAME unavailable")
        board = Board.from_exponents([[1, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 0], [4, 0, 0, 5]])
        value = board_to_int(board)
        self.assertEqual(value, board_to_int(board.to_exponents()))


def _tiny_checkpoint(root: Path, method: str) -> Path:
    cfg = config.get_config(method)
    rng = np.random.default_rng(7)
    path = root / config.LATEST_CHECKPOINT_NAMES[method]
    metadata = {
        "schema": "post-decision-ntuple-v1",
        "method": method,
        "label": cfg.label,
        "trained_games": 123,
        "eval_games": 10,
        "win_rate": 0.5,
        "mean_score": 1234.5,
        "std_score": 100.0,
        "max_tile": 2048,
        "mean_moves": 500.0,
        "cpu_time_seconds": 1.0,
        "alpha": 0.0025,
        "epsilon": 0.0,
    }
    if method == "td_afterstate":
        save_checkpoint(
            path,
            method,
            weights=rng.normal(0.0, 1e-4, cfg.total_weights),
            metadata=metadata,
            tuple_cells=np.asarray(cfg.tuple_cells, dtype=np.int64),
        )
    else:
        save_checkpoint(
            path,
            method,
            v_weights=rng.normal(0.0, 1e-4, cfg.total_weights),
            u_weights=rng.normal(0.0, 1e-4, cfg.total_weights),
            metadata=metadata,
            tuple_cells=np.asarray(cfg.tuple_cells, dtype=np.int64),
        )
    return path


class ProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pd_serving_")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = {m: _tiny_checkpoint(root, m) for m in config.METHODS}
        from src.post_decision.serving import PostDecisionModelProvider

        self.provider = PostDecisionModelProvider(checkpoint_paths=self.paths)

    def test_list_models_groups_and_metadata(self):
        models = self.provider.list_models()
        self.assertEqual(len(models), 2)
        self.assertEqual([m["method"] for m in models], list(config.METHODS))
        self.assertEqual([m["group"] for m in models], ["Post-Decision TD (500k)"] * 2)
        self.assertTrue(all(m["available"] for m in models))
        self.assertEqual(models[0]["id"], "post_decision_td_afterstate")
        self.assertEqual(models[1]["id"], "post_decision_td_coupled_dual")
        self.assertEqual(models[0]["trained_games"], 123)
        self.assertEqual(models[0]["win_rate"], 0.5)
        self.assertEqual(self.provider.skipped, [])

    def test_select_model_loads_and_reports_selection(self):
        desc = self.provider.select_model("post_decision_td_coupled_dual")
        self.assertEqual(desc["method"], "td_coupled_dual")
        self.assertEqual(self.provider.selected_id, "post_decision_td_coupled_dual")
        self.assertEqual(self.provider.selected_model["id"], "post_decision_td_coupled_dual")
        with self.assertRaises(ValueError):
            self.provider.select_model("no-such-model")

    def test_missing_checkpoint_is_unavailable_with_reason(self):
        from src.post_decision.serving import PostDecisionModelProvider

        empty = Path(self.tmp.name) / "missing"
        provider = PostDecisionModelProvider(
            checkpoint_paths={m: empty / f"{m}.npz" for m in config.METHODS}
        )
        models = provider.list_models()
        self.assertFalse(any(m["available"] for m in models))
        self.assertTrue(all("checkpoint not found" in m["error"] for m in models))
        self.assertEqual(len(provider.skipped), 2)
        with self.assertRaises(RuntimeError):
            provider.select_model("post_decision_td_afterstate")

    def test_choose_action_is_legal_and_greedy_on_game(self):
        try:
            from GAME.game2048 import Game2048
        except Exception:  # pragma: no cover
            self.skipTest("GAME unavailable")
        from src.post_decision.serving import _greedy_action_from_u, board_to_int

        self.provider.select_model("post_decision_td_afterstate")
        game = Game2048(seed=42)
        for _ in range(15):
            if game.is_terminal():
                break
            before = game.board.to_exponents()
            action = self.provider.choose_action(game)
            self.assertIn(action, game.legal_actions())
            # The chosen action equals a direct greedy evaluation of the U table.
            u = self.provider._u_flat["td_afterstate"]
            expected = _greedy_action_from_u(board_to_int(before), u)
            self.assertEqual(int(action), expected)
            game.move(action)
        # The provider must not mutate the game: choose_action on a copy leaves
        # both snapshots identical.
        if not game.is_terminal():
            snapshot = game.snapshot()
            self.provider.choose_action(game)
            self.assertEqual(game.snapshot(), snapshot)

    def test_choose_action_auto_selects_first_available_model(self):
        from src.post_decision.serving import PostDecisionModelProvider

        provider = PostDecisionModelProvider(checkpoint_paths=self.paths)
        self.assertIsNone(provider.selected_id)
        try:
            from GAME.game2048 import Game2048

            action = provider.choose_action(Game2048(seed=1))
            self.assertIn(action, Game2048(seed=1).legal_actions())
            self.assertEqual(provider.selected_id, "post_decision_td_afterstate")
        except ImportError:  # pragma: no cover
            self.skipTest("GAME unavailable")

    def test_create_provider_factory(self):
        from src.post_decision.serving import create_provider

        provider = create_provider()
        self.assertEqual(len(provider.list_models()), 2)


if __name__ == "__main__":
    unittest.main()
