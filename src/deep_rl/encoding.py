"""Discrete one-hot input encoding for the FC-CNN Global Embedding network.

Wang & Matsuzaki (2022) feed the network *discrete* tile/position one-hot
tensors rather than raw tile values:

* ``value``    ``(B, 16, 4, 4)``: channel ``0`` = empty cell, channel ``k`` =
  tile ``2**k`` (``k = 1 .. 15``; channel 15 = 32768).  Tiles larger than
  32768 saturate into the last channel *for the model input only* - the board,
  score and game rules are never modified.
* ``position`` ``(B, 8, 4, 4)``: channels ``0..3`` are the row one-hot and
  channels ``4..7`` the column one-hot of every cell.  The position tensor is
  identical for every board in the batch.

Both numpy (reference / replay sampling) and Numba (per-round rollout) paths
implement exactly the same mapping; the tests cross-check them.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

from .interfaces import (
    BOARD_SIZE,
    BoardObservation,
    MAX_REPRESENTABLE_EXPONENT,
    NUM_CELLS,
    NUM_POSITION_CHANNELS,
    NUM_VALUE_CHANNELS,
)

VALUE_SHAPE = (NUM_VALUE_CHANNELS, BOARD_SIZE, BOARD_SIZE)
POSITION_SHAPE = (NUM_POSITION_CHANNELS, BOARD_SIZE, BOARD_SIZE)


def saturate_exponent(exponent: int) -> int:
    """Map a raw tile exponent to the model's channel index (0..15)."""
    return int(min(max(int(exponent), 0), MAX_REPRESENTABLE_EXPONENT))


def tile_to_channel(value: int) -> int:
    """Map a raw tile value (0 or a power of two) to its one-hot channel."""
    value = int(value)
    if value == 0:
        return 0
    if value < 0 or (value & (value - 1)):
        raise ValueError(f"tile value must be 0 or a power of two, got {value}")
    return saturate_exponent(value.bit_length() - 1)


@lru_cache(maxsize=1)
def position_channels_template() -> np.ndarray:
    """Return the constant ``(8, 4, 4)`` position one-hot tensor."""
    pos = np.zeros(POSITION_SHAPE, dtype=np.float32)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            pos[row, row, col] = 1.0
            pos[BOARD_SIZE + col, row, col] = 1.0
    pos.setflags(write=False)
    return pos


def position_channels(batch_size: int) -> np.ndarray:
    """Return a ``(B, 8, 4, 4)`` position tensor for ``batch_size`` samples."""
    template = position_channels_template()
    return np.broadcast_to(template, (int(batch_size),) + POSITION_SHAPE).copy()


def value_channels_from_exponents(exponents: np.ndarray) -> np.ndarray:
    """Encode ``(..., 4, 4)`` raw exponents into ``(..., 16, 4, 4)`` float32.

    Accepts a single ``(4, 4)`` grid or a batch ``(B, 4, 4)``.  Exponents above
    15 saturate into channel 15 (the board itself is not altered).
    """
    arr = np.asarray(exponents)
    single = arr.ndim == 2
    if single:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (BOARD_SIZE, BOARD_SIZE):
        raise ValueError(f"expected (B, 4, 4) exponents, got shape {arr.shape}")
    clipped = np.clip(arr.astype(np.int64), 0, MAX_REPRESENTABLE_EXPONENT)
    out = np.zeros((arr.shape[0], NUM_VALUE_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    b_idx = np.arange(arr.shape[0], dtype=np.int64)[:, None, None]
    r_idx = np.arange(BOARD_SIZE, dtype=np.int64)[None, :, None]
    c_idx = np.arange(BOARD_SIZE, dtype=np.int64)[None, None, :]
    out[b_idx, clipped, r_idx, c_idx] = 1.0
    return out[0] if single else out


def encode_exponent_grid(exponents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(value (16,4,4), position (8,4,4))`` for one exponent grid."""
    return value_channels_from_exponents(exponents), position_channels_template().copy()


def encode_observations(boards: Iterable[BoardObservation]) -> tuple[np.ndarray, np.ndarray]:
    """Encode a sequence of :class:`BoardObservation` into ``(value, position)``."""
    items = list(boards)
    exps = np.stack([board.to_numpy() for board in items], axis=0) if items else np.zeros(
        (0, BOARD_SIZE, BOARD_SIZE), dtype=np.int8
    )
    return value_channels_from_exponents(exps), position_channels(len(items))


def encode_exponents_batch(exponents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode a ``(B, 4, 4)`` exponent batch into ``(value, position)``."""
    arr = np.asarray(exponents)
    return value_channels_from_exponents(arr), position_channels(arr.shape[0])


def encode_exponents_flat(exponents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode a ``(B, 16)`` row-major exponent batch into ``(value, position)``."""
    arr = np.asarray(exponents).reshape(-1, BOARD_SIZE, BOARD_SIZE)
    return encode_exponents_batch(arr)


def count_saturated(exponents: np.ndarray) -> int:
    """Number of cells whose exponent exceeds the model's 16-channel range."""
    arr = np.asarray(exponents)
    return int(np.count_nonzero(arr > MAX_REPRESENTABLE_EXPONENT))


def decode_value_channels(value: np.ndarray) -> np.ndarray:
    """Inverse of :func:`value_channels_from_exponents` (``(B,16,4,4)``)."""
    arr = np.asarray(value)
    return np.argmax(arr, axis=1).astype(np.int8)


__all__ = [
    "POSITION_SHAPE",
    "VALUE_SHAPE",
    "count_saturated",
    "decode_value_channels",
    "encode_exponent_grid",
    "encode_exponents_batch",
    "encode_exponents_flat",
    "encode_observations",
    "position_channels",
    "position_channels_template",
    "saturate_exponent",
    "tile_to_channel",
    "value_channels_from_exponents",
]
