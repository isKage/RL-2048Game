"""Value-function models and checkpoint (de)serialisation for the n-tuple RL agents.

Public API
----------
- :class:`NTupleNetwork` -- single 17x4-tuple network ``V(s)`` (TD-state /
  TD-afterstate).
- :class:`QValueFunctions` -- four networks ``V_a(s)`` (Q-learning).
- :func:`create_value_function` -- factory used by training/evaluation entry points.
- :func:`save_checkpoint` / :func:`load_checkpoint` / :func:`list_checkpoints` --
  ``ntuple-v1`` ``.npz`` persistence.
"""

from __future__ import annotations

from typing import Any

from src.reproduce import config

from .ntuple import (
    ExponentsLike,
    NTupleNetwork,
    TupleLayout,
    as_exponent_grid,
    encode_exponents,
    standard_layout,
    tuple_address,
)
from .q_functions import (
    ACTION_NAMES,
    NUM_ACTIONS,
    QValueFunctions,
    normalize_action,
)
from .serialization import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_SUFFIX,
    DEFAULT_VERSION,
    CheckpointError,
    list_checkpoints,
    load_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
)

#: Names accepted by :func:`create_value_function` for a single n-tuple network.
NTUPLE_NETWORK_NAMES: tuple[str, ...] = ("ntuple-standard", "standard", "ntuple")
#: Names accepted by :func:`create_value_function` for the four Q networks.
Q_NETWORK_NAMES: tuple[str, ...] = ("q-learning", "q", "ntuple-q", "q-ntuple")


def create_value_function(
    network: str = "ntuple-standard",
    num_values: int = config.NUM_VALUES,
    seed: int | None = None,
    **kwargs: Any,
) -> NTupleNetwork | QValueFunctions:
    """Create a zero-initialised n-tuple value function.

    Parameters
    ----------
    network:
        ``"ntuple-standard"`` (aliases ``"standard"``, ``"ntuple"``) returns a
        single :class:`NTupleNetwork` for TD-state / TD-afterstate;
        ``"q-learning"`` (aliases ``"q"``) returns :class:`QValueFunctions`
        with four action networks.
    num_values:
        Number of per-cell exponent values ``c`` (15 in the paper).
    seed:
        Recorded on the network for provenance.  As in the paper, weights are
        initialised to zero regardless of the seed.
    **kwargs:
        Reserved for forward compatibility; an unexpected keyword raises
        ``TypeError``.

    Returns
    -------
    NTupleNetwork | QValueFunctions
        The freshly created value function.
    """
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"create_value_function() got unexpected keyword argument(s): {unexpected}")
    if not isinstance(network, str):
        raise TypeError(f"network must be a string, got {type(network).__name__}")
    name = network.strip().lower().replace("_", "-")
    layout = standard_layout(int(num_values))
    if name in NTUPLE_NETWORK_NAMES:
        return NTupleNetwork(layout=layout, seed=seed)
    if name in Q_NETWORK_NAMES:
        return QValueFunctions(layout=layout, seed=seed)
    supported = ", ".join(NTUPLE_NETWORK_NAMES + Q_NETWORK_NAMES)
    raise ValueError(f"unknown network {network!r}; supported: {supported}")


__all__ = [
    "ACTION_NAMES",
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_SUFFIX",
    "DEFAULT_VERSION",
    "NUM_ACTIONS",
    "CheckpointError",
    "ExponentsLike",
    "NTupleNetwork",
    "QValueFunctions",
    "TupleLayout",
    "as_exponent_grid",
    "create_value_function",
    "encode_exponents",
    "list_checkpoints",
    "load_checkpoint",
    "normalize_action",
    "read_checkpoint_metadata",
    "save_checkpoint",
    "standard_layout",
    "tuple_address",
]
