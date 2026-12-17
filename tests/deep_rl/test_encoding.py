"""Tests for the FC-CNN one-hot state encoding (src.deep_rl.encoding).

The FC-CNN Global Embedding network consumes two discrete tensors:

* ``value``    ``(B, 16, 4, 4)``: channel 0 = empty, channel k = tile ``2**k``
  for k = 1..15 (tile 32768); tiles larger than 32768 saturate into channel 15
  *without modifying the raw exponent array*;
* ``position`` ``(B, 8, 4, 4)``: 4 row one-hot channels + 4 column channels.

The numpy (replay sampling) and Numba (batched rollout) encoders must agree
element-for-element; both paths are checked here.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl import encoding
from src.deep_rl.encoding import (
    POSITION_SHAPE,
    VALUE_SHAPE,
    count_saturated,
    decode_value_channels,
    encode_exponent_grid,
    encode_exponents_batch,
    encode_exponents_flat,
    encode_observations,
    position_channels,
    position_channels_template,
    saturate_exponent,
    tile_to_channel,
    value_channels_from_exponents,
)
from src.deep_rl.interfaces import (
    BoardObservation,
    MAX_REPRESENTABLE_EXPONENT,
    NUM_POSITION_CHANNELS,
    NUM_VALUE_CHANNELS,
)

try:  # the Numba encoder lives in rollout.py; guard in case it is unavailable
    from src.deep_rl import rollout as rollout_module

    ROLLOUT_AVAILABLE = True
    ROLLOUT_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - only when rollout.py is absent/broken
    rollout_module = None
    ROLLOUT_AVAILABLE = False
    ROLLOUT_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

ROLLOUT_SKIP_REASON = f"src.deep_rl.rollout is unavailable ({ROLLOUT_IMPORT_ERROR})"


def _obs(exps):
    """BoardObservation from a nested 4x4 exponent grid."""
    return BoardObservation(tuple(tuple(int(v) for v in row) for row in exps))


class TestConstants(unittest.TestCase):
    def test_channel_constants(self):
        self.assertEqual(NUM_VALUE_CHANNELS, 16)
        self.assertEqual(NUM_POSITION_CHANNELS, 8)
        self.assertEqual(MAX_REPRESENTABLE_EXPONENT, 15)
        self.assertEqual(VALUE_SHAPE, (16, 4, 4))
        self.assertEqual(POSITION_SHAPE, (8, 4, 4))


class TestValueChannels(unittest.TestCase):
    """value (B,16,4,4): empty -> channel 0, tile 2^k -> channel k, saturation."""

    def test_tile_to_channel_mapping(self):
        expected = {0: 0}
        for exponent in range(1, 16):
            expected[1 << exponent] = exponent
        for tile, channel in expected.items():
            with self.subTest(tile=tile):
                self.assertEqual(tile_to_channel(tile), channel)
        # anything above 32768 saturates into the last channel (15)
        for tile in (65536, 131072, 1 << 20, 1 << 40):
            with self.subTest(tile=tile):
                self.assertEqual(tile_to_channel(tile), 15)
        self.assertEqual(saturate_exponent(0), 0)
        self.assertEqual(saturate_exponent(15), 15)
        self.assertEqual(saturate_exponent(16), 15)
        self.assertEqual(saturate_exponent(30), 15)
        self.assertEqual(saturate_exponent(10_000), 15)

    def test_invalid_tile_values_raise(self):
        for bad in (3, 6, 100, -2, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tile_to_channel(bad)

    def test_single_grid_shape_and_one_hot_semantics(self):
        exps = np.array(
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
            dtype=np.int64,
        )
        value = value_channels_from_exponents(exps)
        self.assertEqual(value.shape, (16, 4, 4))
        self.assertEqual(value.shape, VALUE_SHAPE)
        self.assertEqual(value.dtype, np.float32)
        # one-hot: exactly one channel is 1 at every cell
        np.testing.assert_array_equal(value.sum(axis=0), np.ones((4, 4), dtype=np.float32))
        self.assertTrue(np.all((value == 0.0) | (value == 1.0)))
        for r in range(4):
            for c in range(4):
                channel = int(exps[r, c])
                expected = np.zeros(16, dtype=np.float32)
                expected[channel] = 1.0
                np.testing.assert_array_equal(value[:, r, c], expected)
        # argmax roundtrip (decode_value_channels takes a batch (B,16,4,4))
        np.testing.assert_array_equal(
            decode_value_channels(value[None])[0], exps.astype(np.int8)
        )

    def test_tile_values_to_channels(self):
        # 16 cells holding empty + one cell per tile value 2^0 .. 2^14
        exps = np.array(
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
            dtype=np.int64,
        )
        value = value_channels_from_exponents(exps)
        for r in range(4):
            for c in range(4):
                tile = 0 if exps[r, c] == 0 else 1 << int(exps[r, c])
                self.assertEqual(int(np.argmax(value[:, r, c])), tile_to_channel(tile))

    def test_empty_board_uses_channel_zero(self):
        value = value_channels_from_exponents(np.zeros((4, 4), dtype=np.int64))
        self.assertEqual(value.shape, (16, 4, 4))
        np.testing.assert_array_equal(value[0], np.ones((4, 4), dtype=np.float32))
        np.testing.assert_array_equal(value[1:], np.zeros((15, 4, 4), dtype=np.float32))
        decoded = decode_value_channels(value[None])[0]
        np.testing.assert_array_equal(decoded, np.zeros((4, 4), dtype=np.int8))

    def test_batch_shape_and_per_sample_consistency(self):
        rng = np.random.default_rng(20261216)
        exps = rng.integers(0, 16, size=(7, 4, 4)).astype(np.int64)
        value = value_channels_from_exponents(exps)
        self.assertEqual(value.shape, (7, 16, 4, 4))
        self.assertEqual(value.dtype, np.float32)
        for i in range(exps.shape[0]):
            np.testing.assert_array_equal(
                value[i], value_channels_from_exponents(exps[i])
            )
        np.testing.assert_array_equal(value.sum(axis=1), np.ones((7, 4, 4), dtype=np.float32))

    def test_saturation_into_channel_15_does_not_modify_input(self):
        exps = np.array(
            [
                [16, 20, 15, 31],
                [0, 17, 100, 14],
                [1, 2, 3, 4],
                [5, 6, 7, 32768],
            ],
            dtype=np.int64,
        )
        original = exps.copy()
        value = value_channels_from_exponents(exps)
        # the raw exponent array is untouched (no in-place clipping)
        np.testing.assert_array_equal(exps, original)

        saturated_cells = [(0, 0), (0, 1), (0, 3), (1, 1), (1, 2), (3, 3)]
        for r, c in saturated_cells:
            self.assertEqual(int(np.argmax(value[:, r, c])), 15, msg=(r, c))
            self.assertEqual(float(value[15, r, c]), 1.0)
            self.assertEqual(float(value[:, r, c].sum()), 1.0)
        # exponent 15 (tile 32768) is NOT saturated: it naturally uses channel 15
        self.assertEqual(int(np.argmax(value[:, 0, 2])), 15)
        self.assertEqual(int(np.argmax(value[:, 1, 3])), 14)
        self.assertEqual(int(np.argmax(value[:, 0, 0])), 15)  # 16 -> saturate

        self.assertEqual(count_saturated(exps), len(saturated_cells))
        self.assertEqual(count_saturated(exps[:3, :3]), 4)  # 16, 20, 17, 100
        self.assertEqual(count_saturated(np.zeros((4, 4), dtype=np.int64)), 0)

    def test_saturation_with_int8_input(self):
        exps = np.array(
            [[16, 20, 15, 16], [0, 17, 15, 15], [1, 2, 3, 4], [5, 6, 7, 16]],
            dtype=np.int8,
        )
        original = exps.copy()
        value = value_channels_from_exponents(exps)
        np.testing.assert_array_equal(exps, original)
        self.assertEqual(value.shape, (16, 4, 4))
        for r, c in [(0, 0), (0, 1), (0, 3), (1, 1), (3, 3)]:
            self.assertEqual(int(np.argmax(value[:, r, c])), 15, msg=(r, c))
            self.assertEqual(float(value[15, r, c]), 1.0)
        decoded = decode_value_channels(value[None])[0]
        np.testing.assert_array_equal(decoded, np.clip(exps, 0, 15).astype(np.int8))

    def test_decode_roundtrip_and_saturation(self):
        in_range = np.arange(16, dtype=np.int64).reshape(4, 4)
        decoded = decode_value_channels(value_channels_from_exponents(in_range)[None])[0]
        self.assertEqual(decoded.shape, (4, 4))
        self.assertEqual(decoded.dtype, np.int8)
        np.testing.assert_array_equal(decoded, in_range.astype(np.int8))

        over = np.arange(16, 32, dtype=np.int64).reshape(4, 4)
        value = value_channels_from_exponents(over)
        decoded = decode_value_channels(value[None])[0]
        np.testing.assert_array_equal(decoded, np.full((4, 4), 15, dtype=np.int8))

        batch = np.stack([in_range, over], axis=0)
        value_batch = value_channels_from_exponents(batch)
        decoded_batch = decode_value_channels(value_batch)
        self.assertEqual(decoded_batch.shape, (2, 4, 4))
        self.assertEqual(decoded_batch.dtype, np.int8)
        np.testing.assert_array_equal(decoded_batch[0], in_range.astype(np.int8))
        np.testing.assert_array_equal(decoded_batch[1], np.full((4, 4), 15, dtype=np.int8))

    def test_invalid_shapes_raise(self):
        for bad_shape in [(4, 5), (2, 3, 4), (2, 4, 4, 1), (16,)]:
            with self.subTest(shape=bad_shape):
                with self.assertRaises(ValueError):
                    value_channels_from_exponents(np.zeros(bad_shape, dtype=np.int64))

    def test_empty_batch(self):
        exps = np.zeros((0, 4, 4), dtype=np.int64)
        value = value_channels_from_exponents(exps)
        self.assertEqual(value.shape, (0, 16, 4, 4))
        self.assertEqual(value.dtype, np.float32)


class TestPositionChannels(unittest.TestCase):
    """position (B,8,4,4): channels 0..3 row one-hot, channels 4..7 column one-hot."""

    def test_template_semantics(self):
        pos = position_channels_template()
        self.assertEqual(pos.shape, (8, 4, 4))
        self.assertEqual(pos.shape, POSITION_SHAPE)
        self.assertEqual(pos.dtype, np.float32)
        for r in range(4):
            for c in range(4):
                expected = np.zeros(8, dtype=np.float32)
                expected[r] = 1.0
                expected[4 + c] = 1.0
                np.testing.assert_array_equal(pos[:, r, c], expected)
                self.assertEqual(float(pos[:, r, c].sum()), 2.0)
        self.assertEqual(float(pos.sum()), 32.0)
        # every row channel is a full row, every column channel is a full column
        for r in range(4):
            np.testing.assert_array_equal(pos[r], np.tile(np.eye(4, dtype=np.float32)[r][:, None], (1, 4)))
        for c in range(4):
            np.testing.assert_array_equal(pos[4 + c], np.tile(np.eye(4, dtype=np.float32)[c][None, :], (4, 1)))
        self.assertFalse(pos.flags.writeable)

    def test_returns_independent_batches(self):
        pos = position_channels(5)
        self.assertEqual(pos.shape, (5, 8, 4, 4))
        template = position_channels_template()
        for i in range(5):
            np.testing.assert_array_equal(pos[i], template)
        pos[0, 0, 0, 0] = 99.0
        np.testing.assert_array_equal(pos[1], template)
        np.testing.assert_array_equal(position_channels_template(), template)
        np.testing.assert_array_equal(position_channels(1)[0], template)

    def test_encode_exponent_grid(self):
        exps = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]])
        value, position = encode_exponent_grid(exps)
        self.assertEqual(value.shape, (16, 4, 4))
        self.assertEqual(position.shape, (8, 4, 4))
        np.testing.assert_array_equal(value, value_channels_from_exponents(exps))
        np.testing.assert_array_equal(position, position_channels_template())
        # the returned position tensor is a copy, not the shared read-only template
        self.assertTrue(position.flags.writeable)
        position[0, 0, 0] = 0.0
        np.testing.assert_array_equal(position_channels_template(), position_channels_template())
        self.assertEqual(float(position_channels_template()[0, 0, 0]), 1.0)


class TestBatchEncoding(unittest.TestCase):
    def test_encode_exponents_batch(self):
        rng = np.random.default_rng(11)
        exps = rng.integers(0, 16, size=(6, 4, 4)).astype(np.int64)
        value, position = encode_exponents_batch(exps)
        self.assertEqual(value.shape, (6, 16, 4, 4))
        self.assertEqual(position.shape, (6, 8, 4, 4))
        np.testing.assert_array_equal(value, value_channels_from_exponents(exps))
        template = position_channels_template()
        for i in range(6):
            np.testing.assert_array_equal(position[i], template)

    def test_encode_exponents_batch_requires_4x4_grids(self):
        with self.assertRaises(ValueError):
            encode_exponents_batch(np.zeros((2, 16), dtype=np.int64))

    def test_encode_exponents_flat(self):
        rng = np.random.default_rng(12)
        flat = rng.integers(0, 16, size=(5, 16)).astype(np.int64)
        # raw exponents above 15 must saturate exactly like the grid path
        flat[0, 0] = 20
        flat[3, 7] = 31
        value, position = encode_exponents_flat(flat)
        expected_value, expected_position = encode_exponents_batch(flat.reshape(5, 4, 4))
        self.assertEqual(value.shape, (5, 16, 4, 4))
        self.assertEqual(position.shape, (5, 8, 4, 4))
        np.testing.assert_array_equal(value, expected_value)
        np.testing.assert_array_equal(position, expected_position)
        self.assertEqual(int(np.argmax(value[0, :, 0, 0])), 15)
        self.assertEqual(int(np.argmax(value[3, :, 1, 3])), 15)

    def test_encode_observations_matches_batch_path(self):
        rng = np.random.default_rng(13)
        raw = rng.integers(0, 16, size=(4, 4, 4)).astype(np.int64)
        raw[0, 0, 0] = 18  # saturation via BoardObservation (raw exponents preserved)
        boards = [_obs(grid) for grid in raw]
        boards.insert(0, BoardObservation.empty())
        value, position = encode_observations(boards)
        self.assertEqual(value.shape, (len(boards), 16, 4, 4))
        self.assertEqual(position.shape, (len(boards), 8, 4, 4))
        self.assertEqual(value.dtype, np.float32)
        stack = np.stack([np.asarray(b.exponents, dtype=np.int64) for b in boards], axis=0)
        expected_value, expected_position = encode_exponents_batch(stack)
        np.testing.assert_array_equal(value, expected_value)
        np.testing.assert_array_equal(position, expected_position)
        # empty board (first sample) -> channel 0
        np.testing.assert_array_equal(value[0, 0], np.ones((4, 4), dtype=np.float32))
        np.testing.assert_array_equal(value[0, 1:], np.zeros((15, 4, 4), dtype=np.float32))
        # saturated exponent in raw board 0 (index 1 now after inserting empty)
        self.assertEqual(int(np.argmax(value[1, :, 0, 0])), 15)
        np.testing.assert_array_equal(decode_value_channels(value)[1], np.clip(raw[0], 0, 15).astype(np.int8))

    def test_encode_observations_empty_list(self):
        value, position = encode_observations([])
        self.assertEqual(value.shape, (0, 16, 4, 4))
        self.assertEqual(position.shape, (0, 8, 4, 4))

    def test_encoding_paths_agree(self):
        rng = np.random.default_rng(14)
        raw = rng.integers(0, 16, size=(3, 4, 4)).astype(np.int64)
        v_grid, p_grid = encode_exponents_batch(raw)
        v_flat, p_flat = encode_exponents_flat(raw.reshape(3, 16))
        v_obs, p_obs = encode_observations([_obs(grid) for grid in raw])
        for other_v in (v_flat, v_obs):
            np.testing.assert_array_equal(v_grid, other_v)
        for other_p in (p_flat, p_obs):
            np.testing.assert_array_equal(p_grid, other_p)

    def test_encoding_module_exports_expected_names(self):
        for name in (
            "value_channels_from_exponents",
            "position_channels",
            "encode_observations",
            "encode_exponents_batch",
            "encode_exponents_flat",
            "decode_value_channels",
        ):
            self.assertTrue(hasattr(encoding, name), msg=name)


@unittest.skipUnless(ROLLOUT_AVAILABLE, ROLLOUT_SKIP_REASON)
class TestNumbaEncoding(unittest.TestCase):
    """Numba rollout encoder == numpy reference (incl. saturation and empty board)."""

    def _boards(self):
        rng = np.random.default_rng(123)
        grids = rng.integers(0, 16, size=(40, 4, 4)).astype(np.int64)
        grids[0] = 0  # empty board
        grids[1] = 15  # every cell at 32768 -> channel 15 (saturated tile)
        grids[2] = np.arange(16).reshape(4, 4)
        grids[3] = np.full((4, 4), 15, dtype=np.int64)
        grids[3, 0, 0] = 0
        grids[4] = 0
        grids[4, 3, 2] = 14
        flat = grids.reshape(-1, 16)
        packed = np.zeros(grids.shape[0], dtype=np.uint64)
        for i in range(flat.shape[0]):
            board = np.uint64(0)
            for cell in range(16):
                board |= np.uint64(int(flat[i, cell])) << np.uint64(4 * cell)
            packed[i] = board
        return grids, packed

    def test_encode_all_boards_matches_numpy_reference(self):
        grids, packed = self._boards()
        reference = value_channels_from_exponents(grids)
        out = np.zeros((grids.shape[0], 16, 4, 4), dtype=np.float32)
        rollout_module.encode_all_boards(packed, out.reshape(-1))
        np.testing.assert_array_equal(out, reference)
        # empty board -> channel 0
        np.testing.assert_array_equal(out[0, 0], np.ones((4, 4), dtype=np.float32))
        np.testing.assert_array_equal(out[0, 1:], np.zeros((15, 4, 4), dtype=np.float32))
        # nibble 15 (tile 32768) -> saturated channel 15
        np.testing.assert_array_equal(out[1, 15], np.ones((4, 4), dtype=np.float32))
        np.testing.assert_array_equal(out[1, :15], np.zeros((15, 4, 4), dtype=np.float32))
        self.assertEqual(int(np.argmax(out[4, :, 3, 2])), 14)

    def test_encode_boards_into_handles_prefix_only(self):
        grids, packed = self._boards()
        reference = value_channels_from_exponents(grids)
        total = grids.shape[0]
        out = np.full((total, 16, 4, 4), -7.0, dtype=np.float32)
        n = 17
        rollout_module.encode_boards_into(packed, n, out.reshape(-1))
        np.testing.assert_array_equal(out[:n], reference[:n])
        # rows beyond n must be left untouched
        np.testing.assert_array_equal(
            out[n:], np.full((total - n, 16, 4, 4), -7.0, dtype=np.float32)
        )

        out_full = np.zeros((total, 16, 4, 4), dtype=np.float32)
        rollout_module.encode_boards_into(packed, total, out_full.reshape(-1))
        np.testing.assert_array_equal(out_full, reference)

        out_zero = np.full((total, 16, 4, 4), 3.0, dtype=np.float32)
        rollout_module.encode_boards_into(packed, 0, out_zero.reshape(-1))
        np.testing.assert_array_equal(
            out_zero, np.full((total, 16, 4, 4), 3.0, dtype=np.float32)
        )

    def test_encode_boards_into_accepts_flat_view_and_writes_float32(self):
        grids, packed = self._boards()
        reference = value_channels_from_exponents(grids)
        out = np.empty((grids.shape[0], 16, 4, 4), dtype=np.float32)
        flat_view = out.reshape(-1)
        self.assertTrue(flat_view.flags.c_contiguous)
        rollout_module.encode_boards_into(packed, grids.shape[0], flat_view)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, reference)

    def test_board_exponents_row_matches_packed_nibbles(self):
        _, packed = self._boards()
        row = np.empty(16, dtype=np.uint8)
        for i in range(packed.shape[0]):
            rollout_module.board_exponents_row(packed[i], row)
            expected = [
                (int(packed[i]) >> (4 * cell)) & 15 for cell in range(16)
            ]
            self.assertEqual(row.tolist(), expected, msg=i)


if __name__ == "__main__":
    unittest.main()
