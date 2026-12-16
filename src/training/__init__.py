"""Numba-accelerated training/evaluation backend for the 500k-game experiments."""

from .tables import get_tables, zero_lut, zero_q_lut

__all__ = ["get_tables", "zero_lut", "zero_q_lut"]
