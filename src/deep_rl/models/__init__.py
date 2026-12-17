"""Neural networks for the Deep RL extensions."""

from .fc_cnn_global import FCCNNGlobal, count_parameters, initialize_truncated_normal

__all__ = ["FCCNNGlobal", "count_parameters", "initialize_truncated_normal"]
