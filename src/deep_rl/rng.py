"""Deterministic RNG primitives for the Deep RL experiments.

The 2014 training/evaluation kernels use SplitMix64 (``src/common/game_rules.py``).
The Deep RL rollouts deliberately use the *same* generator so that the spawn
behaviour of the new methods matches the existing 2014 protocol; this module
provides the pure-Python reference (cross-checked against the Numba kernel in
the tests) plus small helpers for seeding deterministic sub-streams.

Every RNG state in this project is a single ``uint64`` integer advanced by
``splitmix64_next``.  Sub-streams (worker streams, tie-break streams, policy
streams, evaluation seeds) are derived by hashing integers with SplitMix64 so
that they are reproducible and independent of Python's salted ``hash()``.
"""

from __future__ import annotations

from typing import Iterable

MASK64 = 0xFFFFFFFFFFFFFFFF
GOLDEN = 0x9E3779B97F4A7C15
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB


def u64(value: int) -> int:
    """Wrap an integer to an unsigned 64-bit value."""
    return int(value) & MASK64


def splitmix64_next(state: int) -> tuple[int, int]:
    """Advance SplitMix64: return ``(new_state, random_uint64)``.

    Identical to the ``_next_rand`` kernel of the 2014 implementation.
    """
    state = u64(int(state) + GOLDEN)
    z = state
    z = u64((z ^ (z >> 30)) * MIX1)
    z = u64((z ^ (z >> 27)) * MIX2)
    z = u64(z ^ (z >> 31))
    return state, z


def mix_seed(*parts: int) -> int:
    """Derive a well-mixed 64-bit seed from arbitrary integer components."""
    state = 0x1234ABCD5678EF90
    for index, part in enumerate(parts):
        state = u64(state ^ u64(int(part) + GOLDEN * (index + 1)))
        state, _ = splitmix64_next(state)
        state, _ = splitmix64_next(state)
    return state


def worker_stream_seeds(train_seed: int, num_workers: int) -> list[int]:
    """Deterministic, independent SplitMix64 stream seed per generator worker."""
    return [mix_seed(train_seed, 0x57EAD, worker, 0xC0FFEE) for worker in range(int(num_workers))]


def uniform_unit_float(rnd: int) -> float:
    """Map a uint64 random draw to a uniform float in ``[0, 1)``."""
    return float(int(rnd) >> 11) * (1.0 / (1 << 53))


def derive_from_seed(seed: int, *parts: int) -> int:
    """Derive a deterministic sub-stream seed (e.g. tie-break stream)."""
    return mix_seed(seed, *parts)


def seeds_for_evaluation(base_seed: int, num_games: int) -> list[int]:
    """Fixed per-episode evaluation seed list.

    The 2014 baseline stored only a single RNG stream seed (21240617); this
    project's Deep RL evaluation uses the fixed list ``base_seed + i`` for
    ``i = 0 .. num_games-1``, identical for both new methods.
    """
    return [int(base_seed) + index for index in range(int(num_games))]


__all__ = [
    "GOLDEN",
    "MASK64",
    "derive_from_seed",
    "mix_seed",
    "seeds_for_evaluation",
    "splitmix64_next",
    "u64",
    "uniform_unit_float",
    "worker_stream_seeds",
]
