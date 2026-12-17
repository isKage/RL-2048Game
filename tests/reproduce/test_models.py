"""Tests for the n-tuple models and checkpoint serialization (src/reproduce/models)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reproduce import config
from src.reproduce.models import (
    CHECKPOINT_FORMAT,
    NTupleNetwork,
    QValueFunctions,
    TupleLayout,
    CheckpointError,
    create_value_function,
    encode_exponents,
    list_checkpoints,
    load_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
    standard_layout,
    tuple_address,
)

#: Hand-checked board used throughout the addressing tests (row-major exponents).
EXAMPLE_BOARD = [
    [1, 2, 3, 4],
    [0, 0, 0, 0],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
]
#: Hand-computed addresses for EXAMPLE_BOARD, in config.TUPLE_CELLS order:
#: 4 rows (3874, 0, 18338, 32802), 4 columns (3459, 6850, 10241, 13632),
#: 9 squares (3825, 7425, 11025, 81, 97, 113, 18370, 21986, 25602).
EXAMPLE_ADDRESSES = [
    3874, 0, 18338, 32802,
    3459, 6850, 10241, 13632,
    3825, 7425, 11025, 81, 97, 113, 18370, 21986, 25602,
]


class _BoardStub:
    """Minimal board-like object exposing ``to_exponents()``."""

    def __init__(self, exponents):
        self._exponents = [list(row) for row in exponents]

    def to_exponents(self):
        return [row[:] for row in self._exponents]


class TestTupleLayout(unittest.TestCase):
    """Tuple geometry, pattern encoding and base-15 addressing."""

    def test_standard_layout_matches_config(self):
        layout = standard_layout()
        self.assertEqual(layout.num_tuples, 17)
        self.assertEqual(layout.tuple_length, 4)
        self.assertEqual(layout.num_values, 15)
        self.assertEqual(layout.tuple_weights, 50_625)
        self.assertEqual(layout.num_weights, 860_625)
        self.assertEqual(layout.position_weights, (3375, 225, 15, 1))
        self.assertEqual(layout.position_weights, config.POSITION_WEIGHTS)
        np.testing.assert_array_equal(layout.tuple_cells, np.asarray(config.TUPLE_CELLS, dtype=np.int8))
        self.assertEqual(layout.tuple_cells.dtype, np.int8)
        self.assertEqual(layout.tuple_cells.shape, (17, 4))
        # Rows -> columns -> 2x2 squares, cells ascending.
        self.assertEqual(tuple(layout.tuple_cells[0]), (0, 1, 2, 3))
        self.assertEqual(tuple(layout.tuple_cells[4]), (0, 4, 8, 12))
        self.assertEqual(tuple(layout.tuple_cells[8]), (0, 1, 4, 5))
        self.assertEqual(tuple(layout.tuple_cells[16]), (10, 11, 14, 15))

    def test_tuple_address_hand_computed(self):
        # (1,2,3,4) -> 1*3375 + 2*225 + 3*15 + 4 = 3874
        self.assertEqual(tuple_address([1, 2, 3, 4]), 3874)
        # (0,1,3,0) -> 0 + 225 + 45 + 0 = 270
        self.assertEqual(tuple_address([0, 1, 3, 0]), 270)
        # (14,14,14,14) is the largest address.
        self.assertEqual(tuple_address([14, 14, 14, 14]), 50_624)
        # Values are clamped into [0, 14]: (15,-1,20,0) behaves as (14,0,14,0).
        self.assertEqual(tuple_address([15, -1, 20, 0]), tuple_address([14, 0, 14, 0]))
        self.assertEqual(tuple_address([14, 0, 14, 0]), 14 * 3375 + 14 * 15)

    def test_addresses_match_hand_computed_values(self):
        layout = standard_layout()
        addresses = layout.addresses(EXAMPLE_BOARD)
        self.assertEqual(addresses.dtype, np.intp)
        self.assertEqual(addresses.shape, (17,))
        self.assertEqual(addresses.tolist(), EXAMPLE_ADDRESSES)
        # Flat 16-element input and board-like objects give identical addresses.
        flat = [value for row in EXAMPLE_BOARD for value in row]
        np.testing.assert_array_equal(layout.addresses(flat), addresses)
        np.testing.assert_array_equal(layout.addresses(np.asarray(EXAMPLE_BOARD, dtype=np.int64)), addresses)
        np.testing.assert_array_equal(layout.addresses(_BoardStub(EXAMPLE_BOARD)), addresses)

    def test_patterns_are_clamped(self):
        layout = standard_layout()
        board = [
            [15, 20, -1, 2],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        patterns = layout.patterns(board)
        self.assertEqual(patterns.shape, (17, 4))
        self.assertEqual(patterns[0].tolist(), [14, 14, 0, 2])
        # Row 0 address uses clamped values.
        self.assertEqual(int(layout.addresses(board)[0]), tuple_address([14, 14, 0, 2]))

    def test_encode_exponents_clamps_and_flattens(self):
        encoded = encode_exponents([[15, 2, 20, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(encoded.shape, (16,))
        self.assertEqual(encoded[:4].tolist(), [14, 2, 14, 0])
        self.assertEqual(encoded[4:].tolist(), [0] * 12)
        flat = [value for row in EXAMPLE_BOARD for value in row]
        np.testing.assert_array_equal(encode_exponents(flat), encode_exponents(EXAMPLE_BOARD))
        self.assertEqual(encode_exponents(EXAMPLE_BOARD, num_values=4)[:4].tolist(), [1, 2, 3, 3])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            encode_exponents([[1, 2, 3]])
        with self.assertRaises(ValueError):
            encode_exponents([[1, 2, 3, 4]] * 5)
        with self.assertRaises(ValueError):
            encode_exponents(EXAMPLE_BOARD, num_values=1)
        with self.assertRaises(ValueError):
            TupleLayout(np.asarray([[0, 1, 2, 16]], dtype=np.int8))
        with self.assertRaises(ValueError):
            TupleLayout(np.asarray([0, 1, 2, 3], dtype=np.int8))
        with self.assertRaises(ValueError):
            tuple_address([1, 2, 3, 4], num_values=1)

    def test_custom_small_layout(self):
        layout = TupleLayout(np.asarray([[0, 1], [2, 3]], dtype=np.int8), num_values=3)
        self.assertEqual(layout.num_tuples, 2)
        self.assertEqual(layout.tuple_length, 2)
        self.assertEqual(layout.tuple_weights, 9)
        self.assertEqual(layout.num_weights, 18)
        self.assertEqual(layout.position_weights, (3, 1))
        board = [[2, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        # Tuple 0 = cells (0,1) -> (2,1) -> 2*3+1 = 7; tuple 1 = cells (2,3) -> 0.
        self.assertEqual(layout.addresses(board).tolist(), [7, 0])


class TestNTupleNetwork(unittest.TestCase):
    """Value evaluation, LUT update math, clamping and copying."""

    def test_initial_state_zero_weights(self):
        network = NTupleNetwork(seed=7)
        self.assertEqual(network.weights.shape, (17, 50_625))
        self.assertEqual(network.weights.dtype, np.float64)
        self.assertEqual(network.num_weights, 860_625)
        self.assertEqual(network.num_tuples, 17)
        self.assertEqual(network.tuple_length, 4)
        self.assertEqual(network.num_values, 15)
        self.assertEqual(network.seed, 7)
        self.assertFalse(network.weights.any())
        self.assertEqual(network.evaluate(EXAMPLE_BOARD), 0.0)
        self.assertIn("weights=17x50625=860,625", network.describe())

    def test_evaluate_sums_addressed_weights_only(self):
        network = NTupleNetwork()
        addresses = network.addresses(EXAMPLE_BOARD)
        for index, address in enumerate(addresses):
            network.weights[index, address] = float(index + 1)
        # 1 + 2 + ... + 17 = 153
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 153.0, places=12)
        # Weights at unaddressed entries must not affect the value.
        network.weights[0, 50_624] = 12_345.0  # pattern (14,14,14,14) is not on the board
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 153.0, places=12)
        # Changing one addressed entry changes the value by exactly that amount.
        network.weights[0, addresses[0]] += 5.0
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 158.0, places=12)

    def test_evaluate_uses_each_tuples_own_address(self):
        network = NTupleNetwork()
        network.weights[:, 0] = 1.0  # only the all-zero pattern has weight 1
        board = [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        # 3 tuples cover cell 0 (row 0, column 0, top-left square) and read a
        # non-zero pattern; the remaining 14 tuples read the all-zero pattern.
        non_zero = [int(address) for index, address in enumerate(network.addresses(board)) if address != 0]
        self.assertEqual(len(non_zero), 3)
        self.assertAlmostEqual(network.evaluate(board), 14.0, places=12)

    def test_update_single_step_hand_computed(self):
        network = NTupleNetwork()
        addresses = network.addresses(EXAMPLE_BOARD)
        alpha, target = 0.1, 1.0
        delta = network.update(EXAMPLE_BOARD, target, alpha)
        # V(s) was 0 -> delta = 0.1 * (1.0 - 0) = 0.1
        self.assertAlmostEqual(delta, 0.1, places=15)
        # The same delta is added to every tuple LUT at its address.
        for index, address in enumerate(addresses):
            self.assertAlmostEqual(network.weights[index, address], 0.1, places=15)
        # All other weights remain zero.
        total = float(network.weights.sum())
        self.assertAlmostEqual(total, 17 * 0.1, places=12)
        # f(s) changed by 17 * delta: 0 -> 1.7.
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 1.7, places=12)
        # Second update: delta = 0.1 * (1.0 - 1.7) = -0.07, weights become 0.03.
        delta2 = network.update(EXAMPLE_BOARD, target, alpha)
        self.assertAlmostEqual(delta2, -0.07, places=15)
        for index, address in enumerate(addresses):
            self.assertAlmostEqual(network.weights[index, address], 0.03, places=15)
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 0.51, places=12)

    def test_update_with_nonzero_existing_weights(self):
        network = NTupleNetwork()
        addresses = network.addresses(EXAMPLE_BOARD)
        for index, address in enumerate(addresses):
            network.weights[index, address] = float(index)  # V(s) = 0+1+...+16 = 136
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 136.0, places=12)
        alpha, target = 0.0025, 200.0
        delta = network.update(EXAMPLE_BOARD, target, alpha)
        # delta = 0.0025 * (200 - 136) = 0.16
        self.assertAlmostEqual(delta, 0.16, places=15)
        for index, address in enumerate(addresses):
            self.assertAlmostEqual(network.weights[index, address], index + 0.16, places=15)
        # V(s) <- V(s) + 17 * delta = 136 + 2.72 = 138.72
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 138.72, places=12)

    def test_value_and_update_returns_old_value_and_delta(self):
        network = NTupleNetwork()
        addresses = network.addresses(EXAMPLE_BOARD)
        for index, address in enumerate(addresses):
            network.weights[index, address] = 1.0  # V(s) = 17
        old_value, delta = network.value_and_update(EXAMPLE_BOARD, target=0.0, alpha=0.01)
        self.assertAlmostEqual(old_value, 17.0, places=12)
        self.assertAlmostEqual(delta, 0.01 * (0.0 - 17.0), places=15)
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 17.0 + 17 * delta, places=12)

    def test_update_clamps_large_exponents(self):
        network = NTupleNetwork()
        clamped_board = [[14, 2, 14, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        large_board = [[15, 2, 20, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        np.testing.assert_array_equal(network.addresses(large_board), network.addresses(clamped_board))
        network.update(large_board, target=1.0, alpha=0.5)
        expected_addresses = network.addresses(clamped_board)
        for index, address in enumerate(expected_addresses):
            self.assertAlmostEqual(network.weights[index, address], 0.5, places=15)
        self.assertAlmostEqual(network.evaluate(clamped_board), 17 * 0.5, places=12)

    def test_copy_is_independent(self):
        network = NTupleNetwork()
        network.update(EXAMPLE_BOARD, 1.0, 0.1)
        clone = network.copy()
        np.testing.assert_array_equal(clone.weights, network.weights)
        clone.update(EXAMPLE_BOARD, 10.0, 0.5)
        self.assertNotAlmostEqual(clone.evaluate(EXAMPLE_BOARD), network.evaluate(EXAMPLE_BOARD))
        self.assertAlmostEqual(network.evaluate(EXAMPLE_BOARD), 1.7, places=12)

    def test_custom_layout_network(self):
        layout = TupleLayout(np.asarray([[0, 1], [2, 3]], dtype=np.int8), num_values=3)
        network = NTupleNetwork(layout=layout)
        self.assertEqual(network.weights.shape, (2, 9))
        self.assertEqual(network.num_weights, 18)
        board = [[2, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        # Tuple 0 pattern (2,1) -> address 7; tuple 1 pattern (0,0) -> address 0.
        network.weights[0, 7] = 4.0
        network.weights[1, 0] = -1.0
        self.assertAlmostEqual(network.evaluate(board), 3.0, places=12)
        delta = network.update(board, target=5.0, alpha=0.5)
        # V=3 -> delta = 0.5*(5-3) = 1.0; tuple 0 address 7 -> 5; tuple 1 address 0 -> 0.
        self.assertAlmostEqual(delta, 1.0, places=15)
        self.assertAlmostEqual(network.weights[0, 7], 5.0, places=15)
        self.assertAlmostEqual(network.weights[1, 0], 0.0, places=15)


class TestQValueFunctions(unittest.TestCase):
    """Four-network action-value wrapper (Q-learning)."""

    def test_initial_state(self):
        q = QValueFunctions()
        self.assertEqual(q.weights.shape, (4, 17, 50_625))
        self.assertEqual(q.weights.dtype, np.float64)
        self.assertEqual(q.num_weights, 4 * 860_625)
        self.assertEqual(q.num_actions, 4)
        self.assertFalse(q.weights.any())
        values = q.evaluate(EXAMPLE_BOARD)
        self.assertEqual(values.shape, (4,))
        np.testing.assert_array_equal(values, np.zeros(4))
        self.assertIn("weights=4x17x50625=3,442,500", q.describe())

    def test_evaluate_per_action(self):
        q = QValueFunctions()
        addresses = q.addresses(EXAMPLE_BOARD)
        for action_index in range(4):
            for tuple_index, address in enumerate(addresses):
                q.weights[action_index, tuple_index, address] = 10.0 * (action_index + 1)
        # V_a(s) = 17 * 10 * (a+1) = 170, 340, 510, 680
        np.testing.assert_allclose(q.evaluate(EXAMPLE_BOARD), [170.0, 340.0, 510.0, 680.0])
        for action_index in range(4):
            self.assertAlmostEqual(q.evaluate_action(action_index, EXAMPLE_BOARD), 170.0 * (action_index + 1))
        self.assertAlmostEqual(q.evaluate_action("LEFT", EXAMPLE_BOARD), 680.0)
        self.assertAlmostEqual(q.evaluate_action("down", EXAMPLE_BOARD), 510.0)

    def test_update_only_chosen_action(self):
        q = QValueFunctions()
        addresses = q.addresses(EXAMPLE_BOARD)
        alpha, target = 0.5, 3.0
        delta = q.update(2, EXAMPLE_BOARD, target, alpha)  # DOWN
        # old V_DOWN = 0 -> delta = 0.5 * 3 = 1.5
        self.assertAlmostEqual(delta, 1.5, places=15)
        for tuple_index, address in enumerate(addresses):
            self.assertAlmostEqual(q.weights[2, tuple_index, address], 1.5, places=15)
        self.assertAlmostEqual(q.weights[0].sum(), 0.0)
        self.assertAlmostEqual(q.weights[1].sum(), 0.0)
        self.assertAlmostEqual(q.weights[3].sum(), 0.0)
        # V_DOWN(s) = 17 * 1.5 = 25.5; other actions unchanged.
        np.testing.assert_allclose(q.evaluate(EXAMPLE_BOARD), [0.0, 0.0, 25.5, 0.0])
        # Second update uses the current value 25.5: delta = 0.5*(3 - 25.5) = -11.25.
        old_value, delta2 = q.value_and_update(2, EXAMPLE_BOARD, target, alpha)
        self.assertAlmostEqual(old_value, 25.5, places=12)
        self.assertAlmostEqual(delta2, 0.5 * (3.0 - 25.5), places=12)
        self.assertAlmostEqual(q.weights[2, 0, addresses[0]], 1.5 + delta2, places=12)

    def test_copy_independent(self):
        q = QValueFunctions()
        q.update(1, EXAMPLE_BOARD, 2.0, 0.25)
        clone = q.copy()
        np.testing.assert_array_equal(clone.weights, q.weights)
        clone.update(1, EXAMPLE_BOARD, 100.0, 0.5)
        self.assertNotAlmostEqual(clone.evaluate(EXAMPLE_BOARD)[1], q.evaluate(EXAMPLE_BOARD)[1])
        self.assertAlmostEqual(q.evaluate(EXAMPLE_BOARD)[1], 17 * 0.5, places=12)

    def test_invalid_action_raises(self):
        q = QValueFunctions()
        with self.assertRaises(ValueError):
            q.evaluate_action(4, EXAMPLE_BOARD)
        with self.assertRaises(ValueError):
            q.evaluate_action("sideways", EXAMPLE_BOARD)
        with self.assertRaises(ValueError):
            q.update(-1, EXAMPLE_BOARD, 1.0, 0.1)


class TestCheckpointSerialization(unittest.TestCase):
    """Round-trips, npz layout, tolerant loading, listing and error handling."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    @staticmethod
    def _sample_network() -> NTupleNetwork:
        network = NTupleNetwork()
        network.weights[:] = (np.arange(network.num_weights, dtype=np.float64).reshape(17, 50_625) % 997) / 1000.0
        return network

    @staticmethod
    def _sample_q() -> QValueFunctions:
        q = QValueFunctions()
        q.weights[:] = (np.arange(q.num_weights, dtype=np.float64).reshape(4, 17, 50_625) % 991) / 1000.0
        return q

    def test_save_load_single_network_roundtrip_and_format(self):
        network = self._sample_network()
        metadata = {
            "algorithm": "td-afterstate",
            "network": "standard",
            "alpha": 0.0025,
            "epsilon": 0.0,
            "seed": 20_240_614,
            "run": 0,
            "trained_games": 500_000,
            "eval_games": 1000,
            "win_rate": 0.9062,
            "mean_score": 51_320.9,
            "std_score": 358.4,
            "max_tile": 16_384,
            "cpu_time_seconds": 7967.5,
        }
        path = save_checkpoint(network, self.tmp / "td-afterstate", metadata)
        self.assertEqual(path, (self.tmp / "td-afterstate.npz").resolve())
        self.assertTrue(path.exists())
        # No temporary files left behind.
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["td-afterstate.npz"])

        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(
                set(archive.files),
                {"weights", "tuple_cells", "num_values", "tuple_length", "num_tuples", "metadata"},
            )
            self.assertEqual(archive["weights"].shape, (17, 50_625))
            self.assertEqual(archive["weights"].dtype, np.float64)
            self.assertEqual(archive["tuple_cells"].shape, (17, 4))
            self.assertEqual(archive["tuple_cells"].dtype, np.int8)
            np.testing.assert_array_equal(archive["tuple_cells"], np.asarray(config.TUPLE_CELLS, dtype=np.int8))
            self.assertEqual(int(archive["num_values"]), 15)
            self.assertEqual(int(archive["tuple_length"]), 4)
            self.assertEqual(int(archive["num_tuples"]), 17)
            self.assertEqual(int(archive["num_values"].dtype.itemsize), 4)
            self.assertEqual(archive["metadata"].ndim, 0)
            self.assertEqual(archive["metadata"].dtype.kind, "U")
            stored_meta = json.loads(str(archive["metadata"].item()))
            for key, value in metadata.items():
                self.assertEqual(stored_meta[key], value)
            self.assertEqual(stored_meta["format"], CHECKPOINT_FORMAT)
            self.assertIn("created_at", stored_meta)
            self.assertIn("version", stored_meta)

        loaded, loaded_meta = load_checkpoint(path)
        self.assertIsInstance(loaded, NTupleNetwork)
        np.testing.assert_array_equal(loaded.weights, network.weights)
        self.assertEqual(loaded_meta["algorithm"], "td-afterstate")
        self.assertEqual(loaded_meta["trained_games"], 500_000)
        self.assertEqual(loaded_meta["win_rate"], 0.9062)
        self.assertAlmostEqual(loaded.evaluate(EXAMPLE_BOARD), network.evaluate(EXAMPLE_BOARD))

    def test_load_accepts_missing_suffix_and_nested_dirs(self):
        network = NTupleNetwork()
        network.update(EXAMPLE_BOARD, 1.0, 0.5)
        path = network.save(self.tmp / "nested" / "dir" / "td-state", {"algorithm": "td-state"})
        self.assertEqual(path.name, "td-state.npz")
        for candidate in (path, path.with_suffix(""), str(path.with_suffix("")), self.tmp / "nested" / "dir" / "td-state"):
            loaded, meta = load_checkpoint(candidate)
            np.testing.assert_array_equal(loaded.weights, network.weights)
            self.assertEqual(meta["algorithm"], "td-state")
        self.assertEqual([p.name for p in list_checkpoints(self.tmp / "nested" / "dir")], ["td-state.npz"])

    def test_save_load_q_roundtrip(self):
        q = self._sample_q()
        path = q.save(self.tmp / "q-learning.npz", {"algorithm": "q-learning", "win_rate": 0.4796})
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(archive["weights"].shape, (4, 17, 50_625))
            self.assertEqual(archive["weights"].dtype, np.float64)
        loaded, meta = load_checkpoint(path)
        self.assertIsInstance(loaded, QValueFunctions)
        np.testing.assert_array_equal(loaded.weights, q.weights)
        np.testing.assert_array_equal(loaded.evaluate(EXAMPLE_BOARD), q.evaluate(EXAMPLE_BOARD))
        self.assertEqual(meta["algorithm"], "q-learning")
        # Typed loaders reject the wrong network kind.
        with self.assertRaises(ValueError):
            NTupleNetwork.load(path)
        single_path = self._sample_network().save(self.tmp / "td-state", {"algorithm": "td-state"})
        with self.assertRaises(ValueError):
            QValueFunctions.load(single_path)

    def test_class_load_helpers(self):
        network = self._sample_network()
        path = network.save(self.tmp / "td-afterstate", {"algorithm": "td-afterstate"})
        loaded = NTupleNetwork.load(path)
        self.assertIsInstance(loaded, NTupleNetwork)
        np.testing.assert_array_equal(loaded.weights, network.weights)
        q = self._sample_q()
        qpath = q.save(self.tmp / "q-learning", {"algorithm": "q-learning"})
        qloaded = QValueFunctions.load(qpath)
        self.assertIsInstance(qloaded, QValueFunctions)
        np.testing.assert_array_equal(qloaded.weights, q.weights)

    def test_raw_weights_save_and_load(self):
        weights = self._sample_network().weights.copy()
        path = save_checkpoint(weights, self.tmp / "raw-single", {"algorithm": "td-state"})
        loaded, meta = load_checkpoint(path)
        self.assertIsInstance(loaded, NTupleNetwork)
        np.testing.assert_array_equal(loaded.weights, weights)
        self.assertEqual(meta["algorithm"], "td-state")

        qweights = self._sample_q().weights.copy()
        qpath = save_checkpoint(qweights, self.tmp / "raw-q", {"algorithm": "q-learning"})
        qloaded, _ = load_checkpoint(qpath)
        self.assertIsInstance(qloaded, QValueFunctions)
        np.testing.assert_array_equal(qloaded.weights, qweights)

    def test_metadata_conversion_and_defaults(self):
        network = NTupleNetwork()
        meta = {
            "algorithm": "td-state",
            "seed": np.int64(42),
            "alpha": np.float64(0.0025),
            "win_rate": None,
            "path": self.tmp / "x",
            "nested": {"values": [np.int32(1), np.float64(2.5)]},
        }
        path = network.save(self.tmp / "td-state", meta)
        loaded_meta = read_checkpoint_metadata(path)
        self.assertEqual(loaded_meta["seed"], 42)
        self.assertEqual(loaded_meta["alpha"], 0.0025)
        self.assertIsNone(loaded_meta["win_rate"])
        self.assertEqual(loaded_meta["path"], str(self.tmp / "x"))
        self.assertEqual(loaded_meta["nested"], {"values": [1, 2.5]})
        self.assertEqual(loaded_meta["format"], CHECKPOINT_FORMAT)
        self.assertEqual(loaded_meta["network"], "standard")
        self.assertEqual(loaded_meta["version"], "1.0.0")
        self.assertIn("created_at", loaded_meta)
        # An explicit created_at is preserved.
        path2 = network.save(self.tmp / "td-state2", {"created_at": "2024-01-01T00:00:00+00:00"})
        self.assertEqual(read_checkpoint_metadata(path2)["created_at"], "2024-01-01T00:00:00+00:00")

    def test_load_tolerant_of_missing_arrays_and_metadata(self):
        weights = np.zeros((17, 50_625), dtype=np.float64)
        weights[0, 3874] = 1.5
        # weights + tuple_cells only (no scalars, no metadata).
        path = self.tmp / "minimal.npz"
        with open(path, "wb") as handle:
            np.savez(handle, weights=weights, tuple_cells=np.asarray(config.TUPLE_CELLS, dtype=np.int8))
        loaded, meta = load_checkpoint(path)
        self.assertEqual(meta, {})
        np.testing.assert_array_equal(loaded.weights, weights)
        self.assertAlmostEqual(loaded.evaluate(EXAMPLE_BOARD), 1.5)
        # weights only -> standard layout inferred.
        path2 = self.tmp / "weights-only.npz"
        with open(path2, "wb") as handle:
            np.savez(handle, weights=weights)
        loaded2, meta2 = load_checkpoint(path2)
        self.assertEqual(meta2, {})
        np.testing.assert_array_equal(loaded2.tuple_cells, np.asarray(config.TUPLE_CELLS, dtype=np.int8))
        # Invalid metadata JSON is tolerated and reported in a private key.
        path3 = self.tmp / "bad-meta.npz"
        with open(path3, "wb") as handle:
            np.savez(
                handle,
                weights=weights,
                tuple_cells=np.asarray(config.TUPLE_CELLS, dtype=np.int8),
                metadata=np.array("{not json"),
            )
        loaded3, meta3 = load_checkpoint(path3)
        self.assertIn("_metadata_error", meta3)
        self.assertIn("_raw_metadata", meta3)
        self.assertAlmostEqual(loaded3.evaluate(EXAMPLE_BOARD), 1.5)
        # num_values missing -> inferred from 15**4 = 50625.
        path4 = self.tmp / "no-num-values.npz"
        with open(path4, "wb") as handle:
            np.savez(handle, weights=weights, tuple_cells=np.asarray(config.TUPLE_CELLS, dtype=np.int8))
        loaded4, _ = load_checkpoint(path4)
        self.assertEqual(loaded4.num_values, 15)

    def test_custom_layout_roundtrip(self):
        layout = TupleLayout(np.asarray([[0, 1, 2, 3], [12, 13, 14, 15]], dtype=np.int8), num_values=3)
        network = NTupleNetwork(layout=layout)
        network.update(EXAMPLE_BOARD, 2.0, 0.5)
        path = network.save(self.tmp / "custom", {"algorithm": "td-afterstate"})
        loaded, _ = load_checkpoint(path)
        self.assertEqual(loaded.weights.shape, (2, 81))
        self.assertEqual(loaded.num_values, 3)
        np.testing.assert_array_equal(loaded.tuple_cells, layout.tuple_cells)
        np.testing.assert_array_equal(loaded.weights, network.weights)
        np.testing.assert_array_equal(loaded.addresses(EXAMPLE_BOARD), network.addresses(EXAMPLE_BOARD))

    def test_load_errors_are_clear(self):
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.tmp / "missing.npz")
        corrupt = self.tmp / "corrupt.npz"
        corrupt.write_bytes(b"definitely not an npz file")
        with self.assertRaises(CheckpointError) as ctx:
            load_checkpoint(corrupt)
        self.assertIn("corrupt.npz", str(ctx.exception))
        no_weights = self.tmp / "no-weights.npz"
        with open(no_weights, "wb") as handle:
            np.savez(handle, metadata=np.array("{}"))
        with self.assertRaises(CheckpointError) as ctx:
            load_checkpoint(no_weights)
        self.assertIn("weights", str(ctx.exception))
        bad_shape = self.tmp / "bad-shape.npz"
        with open(bad_shape, "wb") as handle:
            np.savez(handle, weights=np.zeros((17, 100)))
        with self.assertRaises(CheckpointError):
            load_checkpoint(bad_shape)
        bad_q = self.tmp / "bad-q.npz"
        with open(bad_q, "wb") as handle:
            np.savez(handle, weights=np.zeros((5, 17, 50_625)))
        with self.assertRaises(CheckpointError):
            load_checkpoint(bad_q)
        with self.assertRaises(CheckpointError):
            load_checkpoint(self.tmp)
        with self.assertRaises(CheckpointError):
            save_checkpoint(NTupleNetwork(), self.tmp)  # destination is a directory
        with self.assertRaises(CheckpointError):
            save_checkpoint(np.zeros((2, 2, 2, 2)), self.tmp / "weird")

    def test_list_checkpoints_and_metadata_reader(self):
        self.assertEqual(list_checkpoints(self.tmp), [])
        self.assertEqual(list_checkpoints(self.tmp / "does-not-exist"), [])
        first = self._sample_network().save(self.tmp / "b-model", {"algorithm": "td-state"})
        second = self._sample_q().save(self.tmp / "a-model", {"algorithm": "q-learning"})
        (self.tmp / "notes.txt").write_text("ignore me", encoding="utf-8")
        (self.tmp / "cache").mkdir()
        self._sample_network().save(self.tmp / "cache" / "cached", {"algorithm": "td-afterstate"})
        (self.tmp / "corrupt.npz").write_bytes(b"junk")
        listed = list_checkpoints(self.tmp)
        self.assertEqual([p.name for p in listed], ["a-model.npz", "b-model.npz", "corrupt.npz"])
        self.assertEqual(read_checkpoint_metadata(second)["algorithm"], "q-learning")
        self.assertEqual(read_checkpoint_metadata(first)["algorithm"], "td-state")
        with self.assertRaises(CheckpointError):
            read_checkpoint_metadata(self.tmp / "corrupt.npz")
        # A valid npz without weights is not a usable checkpoint.
        not_ckpt = self.tmp / "other.npz"
        with open(not_ckpt, "wb") as handle:
            np.savez(handle, something=np.zeros(3))
        with self.assertRaises(CheckpointError):
            read_checkpoint_metadata(not_ckpt)
        # Weights without metadata: readable as a checkpoint with empty metadata.
        bare = self.tmp / "bare.npz"
        with open(bare, "wb") as handle:
            np.savez(handle, weights=np.zeros((17, 50_625)))
        self.assertEqual(read_checkpoint_metadata(bare), {})
        with self.assertRaises(NotADirectoryError):
            list_checkpoints(first)


class TestCreateValueFunction(unittest.TestCase):
    """Factory used by training/evaluation entry points."""

    def test_ntuple_standard(self):
        network = create_value_function("ntuple-standard")
        self.assertIsInstance(network, NTupleNetwork)
        self.assertEqual(network.weights.shape, (17, 50_625))
        self.assertEqual(network.num_values, 15)
        self.assertFalse(network.weights.any())
        for alias in ("standard", "ntuple", "NTuple-Standard"):
            self.assertIsInstance(create_value_function(alias), NTupleNetwork)

    def test_q_learning(self):
        q = create_value_function("q-learning")
        self.assertIsInstance(q, QValueFunctions)
        self.assertEqual(q.weights.shape, (4, 17, 50_625))
        self.assertFalse(q.weights.any())
        self.assertIsInstance(create_value_function("q"), QValueFunctions)

    def test_num_values_and_seed(self):
        small = create_value_function("ntuple-standard", num_values=4, seed=3)
        self.assertEqual(small.weights.shape, (17, 4 ** 4))
        self.assertEqual(small.num_values, 4)
        self.assertEqual(small.seed, 3)
        self.assertFalse(small.weights.any())  # zero-initialised regardless of seed
        q_small = create_value_function("q-learning", num_values=4)
        self.assertEqual(q_small.weights.shape, (4, 17, 256))

    def test_errors(self):
        with self.assertRaises(ValueError):
            create_value_function("unknown-network")
        with self.assertRaises(TypeError):
            create_value_function("ntuple-standard", bogus=1)
        with self.assertRaises(TypeError):
            create_value_function(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
