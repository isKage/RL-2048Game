"""FC-CNN with Global Embedding (Wang & Matsuzaki, 2022).

Architecture (exactly the configuration of the task specification):

    value    (B, 16, 4, 4)  one-hot tile channels
    position (B, 8, 4, 4)   row one-hot (0..3) + column one-hot (4..7)
        |
        +-- concat -> (B, 24, 4, 4) -> flatten (B, 384)
        |       Linear(384, 32) + ReLU
        |       Linear(32, 128) + Sigmoid
        |       reshape -> global embedding (B, 8, 4, 4)
        |       concat with the original value tensor -> CNN input (B, 24, 4, 4)
        |
        +-- Conv2d(24, 256, 2, stride 1, padding 0) + ReLU   -> (B, 256, 3, 3)
            Conv2d(256, 512, 2, stride 1, padding 0) + ReLU  -> (B, 512, 2, 2)
            flatten                                          -> (B, 2048)
            Linear(2048, 1024) + ReLU                        -> (B, 1024)
            Linear(1024, 256) + ReLU                         -> (B, 256)
            Head: Linear(256, output_dim)                    -> (B, output_dim)

``output_dim=1`` is the scalar afterstate value network V(z); ``output_dim=4``
is the shared action-value head ``[Q(s,UP), Q(s,RIGHT), Q(s,DOWN), Q(s,LEFT)]``.

Parameter counts (verified by tests): 2,927,009 for the scalar head and
2,927,780 for the four-action head (difference 771 = 768 weights + 3 biases).

Initialisation follows the 2048 value-network CNN22 convention adopted by the
FC-CNN paper: Normal(0, 0.1^2), truncated at +/- 2 sigma, applied consistently
to every new FC-CNN layer (weights and biases).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn

from ..interfaces import NUM_POSITION_CHANNELS, NUM_VALUE_CHANNELS

VALID_OUTPUT_DIMS = (1, 4)


def initialize_truncated_normal(
    module: nn.Module,
    mean: float = 0.0,
    std: float = 0.1,
    truncate_sigma: float = 2.0,
) -> None:
    """In-place Normal(mean, std^2) initialisation truncated at +/- sigma*std."""
    if std <= 0:
        raise ValueError("std must be positive")
    if truncate_sigma <= 0:
        raise ValueError("truncate_sigma must be positive")
    lower = mean - truncate_sigma * std
    upper = mean + truncate_sigma * std
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.trunc_normal_(m.weight, mean=mean, std=std, a=lower, b=upper)
            if m.bias is not None:
                nn.init.trunc_normal_(m.bias, mean=mean, std=std, a=lower, b=upper)


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """Number of scalar parameters in ``model``."""
    return int(
        sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))
    )


class FCCNNGlobal(nn.Module):
    """FC-CNN + Global Embedding network with a configurable output head."""

    def __init__(
        self,
        output_dim: int = 1,
        *,
        tile_channels: int = NUM_VALUE_CHANNELS,
        position_channels: int = NUM_POSITION_CHANNELS,
        global_fc_dims: Sequence[int] = (32, 128),
        conv_channels: Sequence[int] = (256, 512),
        dense_dims: Sequence[int] = (1024, 256),
        init_mean: float = 0.0,
        init_std: float = 0.1,
        init_truncate_sigma: float = 2.0,
    ) -> None:
        super().__init__()
        if int(output_dim) not in VALID_OUTPUT_DIMS:
            raise ValueError(f"output_dim must be one of {VALID_OUTPUT_DIMS}, got {output_dim!r}")
        if tile_channels != 16 or position_channels != 8:
            raise ValueError("FC-CNN Global Embedding expects 16 tile + 8 position channels")
        if len(global_fc_dims) != 2 or len(conv_channels) != 2 or len(dense_dims) != 2:
            raise ValueError("FC-CNN expects 2 global FC dims, 2 conv channels and 2 dense dims")
        self.output_dim = int(output_dim)
        self.tile_channels = int(tile_channels)
        self.position_channels = int(position_channels)
        self.global_fc_dims = tuple(int(v) for v in global_fc_dims)
        self.conv_channels = tuple(int(v) for v in conv_channels)
        self.dense_dims = tuple(int(v) for v in dense_dims)

        input_channels = self.tile_channels + self.position_channels  # 24
        flat_dim = input_channels * 4 * 4  # 384
        g1, g2 = self.global_fc_dims
        c1, c2 = self.conv_channels
        d1, d2 = self.dense_dims

        # -- global embedding branch ---------------------------------------
        self.global_fc1 = nn.Linear(flat_dim, g1)
        self.global_fc2 = nn.Linear(g1, g2)
        self.reshape = nn.Unflatten(1, (g2 // 16, 4, 4))  # (B, 8, 4, 4) for g2 = 128

        # -- CNN22 backbone -------------------------------------------------
        self.conv1 = nn.Conv2d(input_channels, c1, kernel_size=2, stride=1, padding=0)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=2, stride=1, padding=0)
        self.dense1 = nn.Linear(c2 * 2 * 2, d1)
        self.dense2 = nn.Linear(d1, d2)
        self.head = nn.Linear(d2, self.output_dim)

        self.reset_parameters(mean=init_mean, std=init_std, truncate_sigma=init_truncate_sigma)

    # -- initialisation ---------------------------------------------------- #
    def reset_parameters(
        self, mean: float = 0.0, std: float = 0.1, truncate_sigma: float = 2.0
    ) -> None:
        initialize_truncated_normal(self, mean=mean, std=std, truncate_sigma=truncate_sigma)

    # -- forward ----------------------------------------------------------- #
    def forward(self, value: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        """Map ``value (B,16,4,4)`` + ``position (B,8,4,4)`` to ``(B, output_dim)``."""
        if value.ndim != 4 or position.ndim != 4:
            raise ValueError(
                f"expected 4D value/position tensors, got {tuple(value.shape)} / {tuple(position.shape)}"
            )
        if value.shape[1] != self.tile_channels or position.shape[1] != self.position_channels:
            raise ValueError(
                f"expected {self.tile_channels}+{self.position_channels} channels, "
                f"got {value.shape[1]}+{position.shape[1]}"
            )
        if value.shape[0] != position.shape[0]:
            raise ValueError("value and position batch sizes differ")

        stacked = torch.cat([value, position], dim=1)  # (B, 24, 4, 4)
        flat = stacked.flatten(1)  # (B, 384)
        hidden = torch.relu(self.global_fc1(flat))
        global_embedding = self.reshape(torch.sigmoid(self.global_fc2(hidden)))  # (B, 8, 4, 4)
        cnn_input = torch.cat([value, global_embedding], dim=1)  # (B, 24, 4, 4)
        features = torch.relu(self.conv1(cnn_input))  # (B, 256, 3, 3)
        features = torch.relu(self.conv2(features))  # (B, 512, 2, 2)
        features = features.flatten(1)  # (B, 2048)
        features = torch.relu(self.dense1(features))  # (B, 1024)
        features = torch.relu(self.dense2(features))  # (B, 256)
        return self.head(features)  # (B, output_dim)

    # -- introspection ------------------------------------------------------ #
    def parameter_breakdown(self) -> dict[str, int]:
        """Parameter count per named sub-module (weights + biases)."""
        return {
            name: int(sum(p.numel() for p in module.parameters()))
            for name, module in self.named_children()
        }

    def architecture_summary(self) -> dict[str, object]:
        """JSON-friendly description used in ``config_resolved.yaml``/reports."""
        return {
            "class": type(self).__name__,
            "output_dim": self.output_dim,
            "input": {"value": [16, 4, 4], "position": [8, 4, 4]},
            "global_embedding": {
                "flatten_dim": self.tile_channels * 16 + self.position_channels * 16,
                "fc_dims": list(self.global_fc_dims),
                "activations": ["relu", "sigmoid"],
                "reshape": list(self.reshape.unflattened_size),
                "concat_with_value_channels": self.tile_channels + self.global_fc_dims[1] // 16,
            },
            "conv": [
                {"in": self.tile_channels + 8, "out": self.conv_channels[0], "kernel": 2, "stride": 1, "padding": 0},
                {"in": self.conv_channels[0], "out": self.conv_channels[1], "kernel": 2, "stride": 1, "padding": 0},
            ],
            "dense": list(self.dense_dims),
            "head_out": self.output_dim,
            "parameter_count": count_parameters(self),
            "parameter_breakdown": self.parameter_breakdown(),
            "initialization": {
                "distribution": "truncated_normal",
                "mean": 0.0,
                "std": 0.1,
                "truncate_sigma": 2.0,
            },
        }

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"output_dim={self.output_dim}, global_fc_dims={self.global_fc_dims}, "
            f"conv_channels={self.conv_channels}, dense_dims={self.dense_dims}"
        )


__all__ = ["FCCNNGlobal", "count_parameters", "initialize_truncated_normal"]
