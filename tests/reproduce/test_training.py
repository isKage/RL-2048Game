"""Tests for the Numba training/evaluation backend, tables, trainer and CLI.

The Numba kernels are the performance-critical path used for the 500,000-game
experiments.  They are checked here against:

* the isolated ``GAME`` engine (board moves, rewards, terminal detection),
* the pure-Python ``src.reproduce.models`` networks (tuple addressing / evaluation),
* the ``src.reproduce.agents`` greedy agents (action selection for all three methods),
* :mod:`tests.reproduce.reference_slow` (a literal, slow implementation of paper
  Figs. 4-6 with the same SplitMix64 stream: games, scores and weights must
  match exactly),
* end-to-end training/resume/promotion and the ``RLModelProvider`` UI bridge.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.reproduce import config
from src.reproduce.training import kernels
from src.reproduce.training.tables import build_tables, get_tables, zero_lut, zero_q_lut
from tests.reproduce import reference_slow as slow


def _flat_from_u64(value: int) -> tuple[int, ...]:
    return tuple(int((int(value) >> (4 * index)) & 0xF) for index in range(16))


def _u64_from_flat(flat: tuple[int, ...] | list[int]) -> np.uint64:
    value = 0
    for index, cell in enumerate(flat):
        value |= (int(cell) & 0xF) << (4 * index)
    return np.uint64(value)


def _grid_from_flat(flat: tuple[int, ...] | list[int]) -> list[list[int]]:
    return [[(1 << int(flat[row * 4 + col])) if int(flat[row * 4 + col]) > 0 else 0 for col in range(4)] for row in range(4)]


def _flat_from_grid(grid: list[list[int]]) -> tuple[int, ...]:
    return tuple(0 if int(value) == 0 else int(value).bit_length() - 1 for row in grid for value in row)


class KernelTableTests(unittest.TestCase):
    """Lookup tables and board primitives against the GAME engine."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = get_tables()
        from GAME.game2048 import Action, Board

        cls.Action = Action
        cls.Board = Board

    def test_config_layout(self) -> None:
        cells = config.TUPLE_CELLS
        self.assertEqual(len(cells), config.NUM_TUPLES)
        self.assertEqual(len(cells), 17)
        self.assertTrue(all(len(tuple_) == 4 for tuple_ in cells))
        self.assertEqual(len(set(cells)), 17)
        self.assertEqual(len({cell for tuple_ in cells for cell in tuple_}), 16)
        self.assertEqual(config.TOTAL_WEIGHTS, 17 * 15 ** 4)
        self.assertEqual(config.TOTAL_WEIGHTS, 860_625)
        # 4 rows, 4 columns, 9 squares in canonical order.
        self.assertEqual(cells[:4], tuple(tuple(range(row * 4, row * 4 + 4)) for row in range(4)))
        self.assertEqual(cells[4:8], tuple((col, col + 4, col + 8, col + 12) for col in range(4)))

    def test_tables_values(self) -> None:
        tables = self.tables
        self.assertEqual(tables["row_left"].shape, (65536,))
        self.assertEqual(tables["square_index"].shape, (65536,))
        rng = np.random.default_rng(3)
        for code in rng.integers(0, 65536, size=500).tolist():
            values = [(code >> (4 * index)) & 0xF for index in range(4)]
            left, reward = slow.move_row(values)
            packed = int(tables["row_left"][code])
            self.assertEqual(int(packed & 0xFFFF), left[0] | (left[1] << 4) | (left[2] << 8) | (left[3] << 12))
            self.assertEqual(int(packed >> 20), reward)
            self.assertEqual(int(tables["empty_count"][code]), sum(1 for value in values if value == 0))
            clamped = [min(value, 14) for value in values]
            self.assertEqual(int(tables["row_index"][code]), clamped[0] * 3375 + clamped[1] * 225 + clamped[2] * 15 + clamped[3])
            self.assertEqual(bool(tables["row_adjacent_equal"][code]), any(values[i] != 0 and values[i] == values[i + 1] for i in range(3)))

    def test_moves_and_terminal_match_game(self) -> None:
        rng = np.random.default_rng(11)
        for _ in range(300):
            exponents = [int(value) for value in rng.integers(0, 12, size=16)]
            board = self.Board(_grid_from_flat(exponents))
            board_u64 = _u64_from_flat(exponents)
            for action in self.Action:
                after, reward = board.afterstate(action)
                new_u64, new_reward = kernels.apply_move_nb(
                    board_u64, int(action), self.tables["row_left"], self.tables["row_right"]
                )
                self.assertEqual(_flat_from_u64(new_u64), _flat_from_grid(after.grid))
                self.assertEqual(int(new_reward), int(reward))
            terminal_nb = bool(kernels.is_terminal_nb(board_u64, self.tables["empty_count"], self.tables["row_adjacent_equal"]))
            self.assertEqual(terminal_nb, bool(board.is_terminal()))
            self.assertEqual(int(kernels.max_exponent(board_u64)), max(exponents))

    def test_full_board_terminal_detection(self) -> None:
        rng = np.random.default_rng(19)
        for _ in range(500):
            exponents = [int(value) for value in rng.integers(1, 12, size=16)]
            board_u64 = _u64_from_flat(exponents)
            terminal_nb = bool(kernels.is_terminal_nb(board_u64, self.tables["empty_count"], self.tables["row_adjacent_equal"]))
            self.assertEqual(terminal_nb, slow.is_terminal(tuple(exponents)))


class NetworkParityTests(unittest.TestCase):
    """Fast kernel evaluation matches the pure-Python n-tuple networks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = get_tables()

    def test_single_network_evaluation(self) -> None:
        from src.reproduce.models import NTupleNetwork

        rng = np.random.default_rng(23)
        weights = rng.normal(0.0, 1.0, size=(config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        network = NTupleNetwork(weights=weights)
        flat = np.ascontiguousarray(weights, dtype=np.float64).ravel()
        for _ in range(20):
            exponents = [int(value) for value in rng.integers(0, 15, size=16)]
            board_u64 = _u64_from_flat(exponents)
            addrs = np.empty(config.NUM_TUPLES, dtype=np.int64)
            kernels._fill_addrs(board_u64, self.tables["row_index"], self.tables["square_index"], addrs)
            value_nb = float(kernels._eval_addrs(flat, addrs))
            exponents_grid = np.asarray(exponents, dtype=np.int64).reshape(4, 4)
            self.assertAlmostEqual(value_nb, network.evaluate(exponents_grid), places=9)

    def test_q_network_evaluation(self) -> None:
        from src.reproduce.models import QValueFunctions

        rng = np.random.default_rng(29)
        weights = rng.normal(0.0, 1.0, size=(4, config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        network = QValueFunctions(weights=weights)
        flat = np.ascontiguousarray(weights, dtype=np.float64).ravel()
        for _ in range(20):
            exponents = [int(value) for value in rng.integers(0, 15, size=16)]
            board_u64 = _u64_from_flat(exponents)
            addrs = np.empty(config.NUM_TUPLES, dtype=np.int64)
            kernels._fill_addrs(board_u64, self.tables["row_index"], self.tables["square_index"], addrs)
            exponents_grid = np.asarray(exponents, dtype=np.int64).reshape(4, 4)
            expected = network.evaluate(exponents_grid)
            for action in range(4):
                value_nb = float(kernels._eval_addrs_net(flat, action * kernels.Q_STRIDE, addrs))
                self.assertAlmostEqual(value_nb, float(expected[action]), places=9)

    def test_agent_policy_matches_reference(self) -> None:
        from GAME.game2048 import Action
        from src.reproduce.agents.ntuple_agent import NtupleAgent
        from src.common.envs import Game2048Env
        from src.reproduce.models import NTupleNetwork, QValueFunctions

        rng = np.random.default_rng(31)
        base_weights = rng.normal(0.0, 1.0, size=(config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        q_weights = rng.normal(0.0, 1.0, size=(4, config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        for mode, algorithm in (("afterstate", "td-afterstate"), ("state", "td-state"), ("q", "q-learning")):
            if mode == "q":
                value_fn = QValueFunctions(weights=q_weights)
                flat = np.ascontiguousarray(q_weights, dtype=np.float64).ravel()
            else:
                value_fn = NTupleNetwork(weights=base_weights)
                flat = np.ascontiguousarray(base_weights, dtype=np.float64).ravel()
            agent = NtupleAgent(value_fn, mode=mode)
            env = Game2048Env(seed=777)
            for _ in range(25):
                if env.is_terminal():
                    break
                board = tuple(int(value) for value in env.board_exponents().ravel())
                reference_action = _reference_action(algorithm, flat, board)
                chosen = int(agent.choose_action(env))
                self.assertEqual(chosen, reference_action, f"policy mismatch for {algorithm} on {board}")
                env.step(Action(chosen))


def _reference_action(algorithm: str, flat: np.ndarray, board: tuple[int, ...]) -> int:
    """Greedy action of the slow reference for a non-terminal board."""
    if algorithm == "td-afterstate":
        action, _after, _reward, _value = slow._greedy_afterstate(flat, board)
        return action
    if algorithm == "q-learning":
        best_action, best_value = -1, -1e300
        for action, _after, _reward in slow.legal_actions(board):
            value = slow.eval_net(flat, action * slow.Q_STRIDE, board)
            if value > best_value:
                best_action, best_value = action, value
        return best_action
    best_action, best_value = -1, -1e300
    for action, _after, _reward in slow.legal_actions(board):
        value, _after, _reward = slow._td_action_value(flat, board, action)
        if value > best_value:
            best_action, best_value = action, value
    return best_action


class KernelReferenceTests(unittest.TestCase):
    """Fast kernels reproduce the literal reference exactly (same RNG stream)."""

    def setUp(self) -> None:
        self.tables = get_tables()
        self.kwargs = dict(
            row_left=self.tables["row_left"],
            row_right=self.tables["row_right"],
            empty_count=self.tables["empty_count"],
            row_index=self.tables["row_index"],
            square_index=self.tables["square_index"],
            row_adjacent_equal=self.tables["row_adjacent_equal"],
            tuple_cells=self.tables["tuple_cells"],
            tuple_powers=self.tables["tuple_powers"],
        )
        self.rng = np.random.default_rng(37)
        self.alpha = 0.0025
        self.seed = 123456789

    def _run_kernel_train(self, algorithm: str, weights: np.ndarray, chunks: list[int]) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        weights = np.ascontiguousarray(weights, dtype=np.float64).copy()
        rng = np.array([self.seed], dtype=np.uint64)
        outcomes: list[tuple[int, int, int]] = []
        for count in chunks:
            scores = np.empty(count, dtype=np.int64)
            max_exponents = np.empty(count, dtype=np.int64)
            moves = np.empty(count, dtype=np.int64)
            if algorithm == "td-afterstate":
                kernels.train_afterstate_batch(weights, self.alpha, rng, count, scores, max_exponents, moves, **self.kwargs)
            elif algorithm == "q-learning":
                kernels.train_q_batch(weights, self.alpha, rng, count, scores, max_exponents, moves, **self.kwargs)
            else:
                kernels.train_tdstate_batch(weights, self.alpha, rng, count, scores, max_exponents, moves, **self.kwargs)
            outcomes.extend(zip(scores.tolist(), max_exponents.tolist(), moves.tolist()))
        return weights, outcomes

    def _run_kernel_eval(self, algorithm: str, weights: np.ndarray, count: int) -> list[tuple[int, int, int]]:
        flat = np.ascontiguousarray(weights, dtype=np.float64)
        rng = np.array([self.seed + 999], dtype=np.uint64)
        scores = np.empty(count, dtype=np.int64)
        max_exponents = np.empty(count, dtype=np.int64)
        moves = np.empty(count, dtype=np.int64)
        if algorithm == "td-afterstate":
            kernels.eval_afterstate_batch(flat, rng, count, scores, max_exponents, moves, **self.kwargs)
        elif algorithm == "q-learning":
            kernels.eval_q_batch(flat, rng, count, scores, max_exponents, moves, **self.kwargs)
        else:
            kernels.eval_tdstate_batch(flat, rng, count, scores, max_exponents, moves, **self.kwargs)
        return list(zip(scores.tolist(), max_exponents.tolist(), moves.tolist()))

    def test_training_matches_reference(self) -> None:
        for algorithm, shape in (
            ("td-afterstate", (config.NUM_TUPLES, config.TUPLE_WEIGHTS)),
            ("q-learning", (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS)),
            ("td-state", (config.NUM_TUPLES, config.TUPLE_WEIGHTS)),
        ):
            with self.subTest(algorithm=algorithm):
                base = np.ascontiguousarray(self.rng.normal(0.0, 1.0, size=shape).ravel(), dtype=np.float64)
                reference_weights = base.copy()
                reference_outcomes = slow.train(algorithm, reference_weights, self.alpha, self.seed, 2)
                single_weights, single_outcomes = self._run_kernel_train(algorithm, base, [2])
                chunked_weights, chunked_outcomes = self._run_kernel_train(algorithm, base, [1, 1])
                self.assertEqual(single_outcomes, reference_outcomes)
                self.assertEqual(chunked_outcomes, reference_outcomes)
                np.testing.assert_allclose(single_weights, reference_weights, rtol=0.0, atol=1e-11)
                np.testing.assert_allclose(chunked_weights, reference_weights, rtol=0.0, atol=1e-11)
                np.testing.assert_allclose(chunked_weights, single_weights, rtol=0.0, atol=1e-13)

    def test_td_state_terminal_successors_contribute_zero(self) -> None:
        """A terminal successor state in EVALUATE(s,a) must contribute V = 0."""
        # After LEFT the board has a single empty cell at the bottom-right;
        # adding a 2-tile there yields a full, terminal board, while adding a
        # 4-tile leaves a mergeable pair (non-terminal).
        board = (1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 0, 2)
        board_u64 = _u64_from_flat(board)
        weights = np.ascontiguousarray(self.rng.normal(0.0, 1.0, size=(config.NUM_TUPLES, config.TUPLE_WEIGHTS)).ravel(), dtype=np.float64)
        q_val = np.empty(4, dtype=np.float64)
        q_ok = np.empty(4, dtype=np.bool_)
        q_after = np.empty(4, dtype=np.uint64)
        q_after_rw = np.empty(4, dtype=np.int64)
        kernels._td_fill_candidates(
            weights, board_u64,
            self.tables["row_left"], self.tables["row_right"], self.tables["empty_count"],
            self.tables["row_index"], self.tables["square_index"],
            self.tables["tuple_cells"], self.tables["tuple_powers"],
            q_val, q_ok, q_after, q_after_rw,
        )
        reference_value, after, reward = slow._td_action_value(weights, board, 3)
        self.assertEqual(after[15], 0)
        self.assertFalse(slow.is_terminal(after))
        terminal_board = list(after); terminal_board[15] = 1
        other_board = list(after); other_board[15] = 2
        self.assertTrue(slow.is_terminal(tuple(terminal_board)))
        self.assertFalse(slow.is_terminal(tuple(other_board)))
        self.assertAlmostEqual(float(q_val[3]), float(reference_value), places=10)
        # The terminal-inclusive (wrong) value differs by 0.9 * V(terminal).
        terminal_value = slow.eval_net(weights, 0, tuple(terminal_board))
        self.assertGreater(abs(terminal_value), 1e-6)
        self.assertAlmostEqual(
            float(q_val[3]),
            float(reward) + 0.1 * slow.eval_net(weights, 0, tuple(other_board)),
            places=10,
        )

    def test_td_state_seeds_match_reference(self) -> None:
        """Regression: TD-state matches the reference on seeds that expose terminal successors."""
        for seed in (1, 42, 20240614):
            with self.subTest(seed=seed):
                reference_weights = np.zeros(config.TOTAL_WEIGHTS, dtype=np.float64)
                reference_outcomes = slow.train("td-state", reference_weights, self.alpha, seed, 1)
                kernel_weights, kernel_outcomes = self._run_kernel_train_with_seed(
                    "td-state", np.zeros(config.TOTAL_WEIGHTS, dtype=np.float64), [1], seed
                )
                self.assertEqual(kernel_outcomes, reference_outcomes)
                np.testing.assert_allclose(kernel_weights, reference_weights, rtol=0.0, atol=1e-11)

    def _run_kernel_train_with_seed(self, algorithm: str, weights: np.ndarray, chunks: list[int], seed: int) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        weights = np.ascontiguousarray(weights, dtype=np.float64).copy()
        rng = np.array([seed], dtype=np.uint64)
        outcomes: list[tuple[int, int, int]] = []
        for count in chunks:
            scores = np.empty(count, dtype=np.int64)
            max_exponents = np.empty(count, dtype=np.int64)
            moves = np.empty(count, dtype=np.int64)
            if algorithm == "td-afterstate":
                kernels.train_afterstate_batch(weights, self.alpha, rng, count, scores, max_exponents, moves, **self.kwargs)
            elif algorithm == "q-learning":
                kernels.train_q_batch(weights, self.alpha, rng, count, scores, max_exponents, moves, **self.kwargs)
            else:
                kernels.train_tdstate_batch(weights, self.alpha, rng, count, scores, max_exponents, moves, **self.kwargs)
            outcomes.extend(zip(scores.tolist(), max_exponents.tolist(), moves.tolist()))
        return weights, outcomes

    def test_evaluation_matches_reference(self) -> None:
        for algorithm, shape in (
            ("td-afterstate", (config.NUM_TUPLES, config.TUPLE_WEIGHTS)),
            ("q-learning", (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS)),
            ("td-state", (config.NUM_TUPLES, config.TUPLE_WEIGHTS)),
        ):
            with self.subTest(algorithm=algorithm):
                weights = np.ascontiguousarray(self.rng.normal(0.0, 1.0, size=shape).ravel(), dtype=np.float64)
                reference = slow.evaluate(algorithm, weights.copy(), self.seed + 999, 2)
                kernel = self._run_kernel_eval(algorithm, weights, 2)
                self.assertEqual(kernel, reference)


class TrainerIntegrationTests(unittest.TestCase):
    """End-to-end FastTrainer, checkpoint format, resume and UI provider."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rl2048_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _config(self, algorithm: str = "td-afterstate", run: int = 0, games: int = 600, **overrides):
        from src.reproduce.training.trainer import TrainConfig

        options = dict(
            algorithm=algorithm,
            run=run,
            games=games,
            alpha=config.ALPHA,
            eval_interval=200,
            curve_eval_games=10,
            final_eval_games=20,
            save_every=200,
            chunk_games=100,
            seed=987654321,
            checkpoint_dir=self.tmp / "checkpoints",
            log_dir=self.tmp / "logs",
            quiet=True,
        )
        options.update(overrides)
        return TrainConfig(**options)

    def test_trainer_writes_logs_checkpoints_and_promotes(self) -> None:
        from src.reproduce.models.serialization import load_checkpoint
        from src.reproduce.training.trainer import FastTrainer, evaluate_checkpoint

        summary = FastTrainer(self._config(promote=True)).run()
        self.assertEqual(summary["trained_games"], 600)
        self.assertEqual(len(summary["history"]), 3)
        self.assertEqual([row["trained_games"] for row in summary["history"]], [200, 400, 600])
        self.assertEqual(summary["history"][-1]["eval_games"], 20)
        self.assertTrue(Path(summary["checkpoint_final"]).exists())
        self.assertTrue(Path(summary["checkpoint_latest"]).exists())
        self.assertTrue(Path(summary["promoted"]).exists())
        # Checkpoint format is readable by the src.reproduce.models loader.
        value_fn, metadata = load_checkpoint(summary["checkpoint_final"])
        self.assertEqual(metadata["algorithm"], "td-afterstate")
        self.assertEqual(metadata["trained_games"], 600)
        self.assertEqual(value_fn.weights.shape, (config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        self.assertIn("win_rate", metadata)
        # CSV log header/rows and JSON log.
        csv_path = self.tmp / "logs" / "td-afterstate_run00.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["trained_games", "win_rate", "mean_score", "std_score", "max_tile", "eval_games", "cpu_time_seconds"])
        self.assertEqual(len(rows), 4)
        json_path = self.tmp / "logs" / "td-afterstate_run00.json"
        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["algorithm"], "td-afterstate")
        self.assertEqual(len(data["evaluations"]), 3)
        # Evaluation entry point reads the checkpoint.
        metrics, meta = evaluate_checkpoint(summary["checkpoint_final"], 10, seed=42)
        self.assertEqual(metrics.num_games, 10)
        self.assertEqual(meta["algorithm"], "td-afterstate")
        self.assertGreaterEqual(metrics.win_rate, 0.0)
        self.assertLessEqual(metrics.win_rate, 1.0)

    def test_resume_is_idempotent_and_matches_uninterrupted_run(self) -> None:
        from src.reproduce.training.trainer import FastTrainer

        full = FastTrainer(self._config(run=1, games=600)).run()
        partial = FastTrainer(self._config(run=2, games=200, eval_interval=200)).run()
        self.assertEqual(partial["trained_games"], 200)
        resumed = FastTrainer(self._config(run=2, games=600, eval_interval=200, resume=True)).run()
        self.assertEqual(resumed["trained_games"], 600)
        self.assertEqual(len(resumed["history"]), 3)
        full_final = full["history"][-1]
        resumed_final = resumed["history"][-1]
        self.assertAlmostEqual(full_final["win_rate"], resumed_final["win_rate"], places=12)
        self.assertAlmostEqual(full_final["mean_score"], resumed_final["mean_score"], places=6)
        self.assertAlmostEqual(full_final["std_score"], resumed_final["std_score"], places=6)
        # Second resume is a no-op.
        again = FastTrainer(self._config(run=2, games=600, eval_interval=200, resume=True)).run()
        self.assertAlmostEqual(again["history"][-1]["mean_score"], resumed_final["mean_score"], places=6)
        # CSV has exactly one row per evaluation point (no duplicates after resume).
        csv_path = self.tmp / "logs" / "td-afterstate_run02.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(len(rows), 4)

    def test_q_learning_checkpoint_and_provider_integration(self) -> None:
        from GAME.game2048 import Action, Game2048
        from src.reproduce.models.serialization import load_checkpoint
        from src.reproduce.serving.policy_provider import RLModelProvider
        from src.reproduce.training.trainer import FastTrainer

        summary = FastTrainer(self._config(algorithm="q-learning", run=0, games=400, promote=True)).run()
        value_fn, metadata = load_checkpoint(summary["checkpoint_final"])
        self.assertEqual(value_fn.weights.shape, (4, config.NUM_TUPLES, config.TUPLE_WEIGHTS))
        self.assertEqual(metadata["algorithm"], "q-learning")
        provider = RLModelProvider(checkpoint_dir=self.tmp / "checkpoints")
        models = provider.list_models()
        self.assertEqual([model["id"] for model in models], ["q-learning"])
        selected = provider.select_model("q-learning")
        self.assertEqual(selected["id"], "q-learning")
        game = Game2048(seed=5)
        before = [row[:] for row in game.board.grid]
        action = provider.choose_action(game)
        self.assertIsInstance(action, Action)
        self.assertEqual([row[:] for row in game.board.grid], before, "provider must not mutate the game")
        self.assertIn(action, game.board.legal_actions())

    def test_td_state_and_promotion(self) -> None:
        from src.reproduce.models.serialization import read_checkpoint_metadata
        from src.reproduce.training.trainer import FastTrainer

        summary = FastTrainer(self._config(algorithm="td-state", run=0, games=400, promote=True)).run()
        self.assertEqual(summary["trained_games"], 400)
        meta = read_checkpoint_metadata(summary["promoted"])
        self.assertEqual(meta["algorithm"], "td-state")
        self.assertEqual(meta["selection"], "single-run")
        self.assertIn("win_rate", meta)

    def test_epsilon_is_rejected_for_fast_backend(self) -> None:
        from src.reproduce.training.trainer import TrainConfig

        with self.assertRaises(NotImplementedError):
            TrainConfig(algorithm="td-afterstate", epsilon=0.1).validate()


if __name__ == "__main__":
    unittest.main()