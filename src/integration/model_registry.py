"""Explicit registry of the seven trained 2048 RL models exposed in the GAME UI.

The registry is the single source of truth for model discovery: a hand-written
list of the seven completed models (no directory scan, so cache/temporary files
can never be mistaken for selectable models).  Each entry records the display
name, the UI group, the algorithm type, the checkpoint path relative to the
project root and the branch adapter that loads it.

Groups (in display order):

* ``Reproduce (2014)`` -- Q-Learning, TD-State, TD-Afterstate (n-tuple TD);
* ``Deep RL``          -- FC-CNN+TD-Afterstate, FC-CNN+Double DQN;
* ``Post-Decision TD (500k)`` -- TD-Afterstate, Coupled Dual-TD (post-decision
  TD, 30 independent runs x 500,000 games; see ``src/post_decision``).

Model ids are unchanged from the pre-migration providers so existing saved
auto-mode selections keep working.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

#: Repository root (``.../RL-2048Game``): integration -> src -> root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

REPRODUCE_GROUP: str = "Reproduce (2014)"
DEEP_RL_GROUP: str = "Deep RL"
POST_DECISION_GROUP: str = "Post-Decision TD (500k)"
GROUPS: tuple[str, ...] = (REPRODUCE_GROUP, DEEP_RL_GROUP, POST_DECISION_GROUP)

#: Adapter names used by :mod:`src.integration.model_loader`.
REPRODUCE_ADAPTER: str = "reproduce"
DEEP_RL_ADAPTER: str = "deep_rl"
POST_DECISION_ADAPTER: str = "post_decision"
ADAPTERS: tuple[str, ...] = (REPRODUCE_ADAPTER, DEEP_RL_ADAPTER, POST_DECISION_ADAPTER)


@dataclass(frozen=True)
class ModelSpec:
    """One registered model: identity, UI grouping, checkpoint and adapter."""

    id: str
    name: str
    group: str
    group_order: int
    algorithm: str
    algorithm_label: str
    checkpoint: str
    adapter: str
    description: str = ""

    def checkpoint_path(self, project_root: str | Path | None = None) -> Path:
        """Absolute path of this model's checkpoint (registry path is relative)."""
        return checkpoint_path(self, project_root)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly registry record (used by diagnostics and tests)."""
        return {
            "id": self.id,
            "name": self.name,
            "group": self.group,
            "group_order": self.group_order,
            "algorithm": self.algorithm,
            "algorithm_label": self.algorithm_label,
            "checkpoint": self.checkpoint,
            "adapter": self.adapter,
            "description": self.description,
        }


#: The seven completed models, in the UI display order: three 2014 reproduce
#: methods first, then the two Deep RL methods, then the two post-decision TD
#: methods.
MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="q-learning",
        name="Q-Learning",
        group=REPRODUCE_GROUP,
        group_order=0,
        algorithm="q-learning",
        algorithm_label="Q-Learning",
        checkpoint="outputs/checkpoints/reproduce/q-learning.npz",
        adapter=REPRODUCE_ADAPTER,
        description="2014 n-tuple TD reproduction: Q-Learning (four action value networks).",
    ),
    ModelSpec(
        id="td-state",
        name="TD-State",
        group=REPRODUCE_GROUP,
        group_order=0,
        algorithm="td-state",
        algorithm_label="TD-State",
        checkpoint="outputs/checkpoints/reproduce/td-state.npz",
        adapter=REPRODUCE_ADAPTER,
        description="2014 n-tuple TD reproduction: TD-State (state-value network).",
    ),
    ModelSpec(
        id="td-afterstate",
        name="TD-Afterstate",
        group=REPRODUCE_GROUP,
        group_order=0,
        algorithm="td-afterstate",
        algorithm_label="TD-Afterstate",
        checkpoint="outputs/checkpoints/reproduce/td-afterstate.npz",
        adapter=REPRODUCE_ADAPTER,
        description="2014 n-tuple TD reproduction: TD-Afterstate (afterstate-value network).",
    ),
    ModelSpec(
        id="fc_cnn_td_afterstate",
        name="FC-CNN+TD-Afterstate",
        group=DEEP_RL_GROUP,
        group_order=1,
        algorithm="fc_cnn_td_afterstate",
        algorithm_label="FC-CNN+TD-Afterstate",
        checkpoint="outputs/checkpoints/deep-rl/fc_cnn_td_afterstate/final.pt",
        adapter=DEEP_RL_ADAPTER,
        description="Deep RL: FC-CNN + Global Embedding, TD-afterstate value network.",
    ),
    ModelSpec(
        id="fc_cnn_double_dqn",
        name="FC-CNN+Double DQN",
        group=DEEP_RL_GROUP,
        group_order=1,
        algorithm="fc_cnn_double_dqn",
        algorithm_label="FC-CNN+Double DQN",
        checkpoint="outputs/checkpoints/deep-rl/fc_cnn_double_dqn/final.pt",
        adapter=DEEP_RL_ADAPTER,
        description="Deep RL: FC-CNN + Global Embedding, Double DQN Q-network.",
    ),
    ModelSpec(
        id="post_decision_td_afterstate",
        name="Post-Decision TD-Afterstate",
        group=POST_DECISION_GROUP,
        group_order=2,
        algorithm="post_decision_td_afterstate",
        algorithm_label="TD-Afterstate (500k)",
        checkpoint="outputs/checkpoints/post_decision_td_afterstate.npz",
        adapter=POST_DECISION_ADAPTER,
        description="Post-decision TD (500,000 games): TD-Afterstate, single U table (17 x 4-tuple n-tuple).",
    ),
    ModelSpec(
        id="post_decision_td_coupled_dual",
        name="Post-Decision Coupled Dual-TD",
        group=POST_DECISION_GROUP,
        group_order=2,
        algorithm="post_decision_td_coupled_dual",
        algorithm_label="Coupled Dual-TD (500k)",
        checkpoint="outputs/checkpoints/post_decision_td_coupled_dual.npz",
        adapter=POST_DECISION_ADAPTER,
        description="Post-decision TD (500,000 games): Coupled Dual-TD, V + U tables.",
    ),
)

MODEL_IDS: tuple[str, ...] = tuple(spec.id for spec in MODEL_SPECS)
_BY_ID: dict[str, ModelSpec] = {spec.id: spec for spec in MODEL_SPECS}


def get_model_spec(model_id: str) -> ModelSpec:
    """Return the registry entry for ``model_id`` (``KeyError`` when unknown)."""
    try:
        return _BY_ID[str(model_id)]
    except KeyError:
        raise KeyError(f"unknown model id {model_id!r}; registered: {list(MODEL_IDS)}") from None


def checkpoint_path(
    spec: ModelSpec | str, project_root: str | Path | None = None
) -> Path:
    """Resolve a registry checkpoint path against ``project_root``."""
    if not isinstance(spec, ModelSpec):
        spec = get_model_spec(spec)
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    return root / Path(spec.checkpoint)


def registry_entries() -> list[dict[str, Any]]:
    """Return the seven registry records as plain dicts (in display order)."""
    return [spec.to_dict() for spec in MODEL_SPECS]


def grouped_registry() -> dict[str, list[dict[str, Any]]]:
    """Registry records grouped by group name (display order within each)."""
    groups: dict[str, list[dict[str, Any]]] = {name: [] for name in GROUPS}
    for spec in MODEL_SPECS:
        groups.setdefault(spec.group, []).append(spec.to_dict())
    return groups


def iter_specs(group: str | None = None) -> Iterable[ModelSpec]:
    """Yield registry entries, optionally limited to one UI group."""
    for spec in MODEL_SPECS:
        if group is None or spec.group == group:
            yield spec


def validate_registry(specs: Iterable[ModelSpec] | None = None) -> None:
    """Raise ``ValueError`` if the registry is malformed (ids/paths/order)."""
    entries = list(MODEL_SPECS if specs is None else specs)
    seen: set[str] = set()
    for spec in entries:
        if spec.id in seen:
            raise ValueError(f"duplicate model id in registry: {spec.id!r}")
        seen.add(spec.id)
        if spec.adapter not in ADAPTERS:
            raise ValueError(f"{spec.id!r}: unknown adapter {spec.adapter!r}")
        if spec.group not in GROUPS:
            raise ValueError(f"{spec.id!r}: unknown group {spec.group!r}")
        path = Path(spec.checkpoint)
        if path.is_absolute() or ".." in path.parts or "\\" in spec.checkpoint:
            raise ValueError(f"{spec.id!r}: checkpoint must be a POSIX path relative to the project root")
        if not (
            spec.checkpoint.startswith("outputs/checkpoints/reproduce/")
            or spec.checkpoint.startswith("outputs/checkpoints/deep-rl/")
            or spec.checkpoint.startswith("outputs/checkpoints/post_decision")
        ):
            raise ValueError(
                f"{spec.id!r}: checkpoint must live under outputs/checkpoints/reproduce/, "
                "outputs/checkpoints/deep-rl/ or outputs/checkpoints/post_decision"
            )
    if len(entries) != len(MODEL_IDS):
        raise ValueError(f"expected {len(MODEL_IDS)} registry entries, got {len(entries)}")


# Validate the module-level registry at import time (cheap, pure strings).
validate_registry()


__all__ = [
    "ADAPTERS",
    "DEEP_RL_ADAPTER",
    "DEEP_RL_GROUP",
    "GROUPS",
    "POST_DECISION_ADAPTER",
    "POST_DECISION_GROUP",
    "MODEL_IDS",
    "MODEL_SPECS",
    "ModelSpec",
    "PROJECT_ROOT",
    "REPRODUCE_ADAPTER",
    "REPRODUCE_GROUP",
    "checkpoint_path",
    "get_model_spec",
    "grouped_registry",
    "iter_specs",
    "registry_entries",
    "validate_registry",
]
