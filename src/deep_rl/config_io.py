"""Configuration loading / validation for the Deep RL experiments.

The two formal YAML files live in ``configs/deep_rl/`` and contain the *fixed*
experimental protocol from the task specification.  This module

* loads them (PyYAML when installed, otherwise a tiny built-in parser that
  understands exactly the mapping/scalar/inline-list YAML subset used here);
* validates every fixed value so that a run cannot silently drift from the
  published configuration;
* resolves project-relative output paths and writes ``config_resolved.yaml``.

Nothing in here touches ``config.py`` or any 2014 module.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

CONFIG_DIR: Path = PROJECT_ROOT / "configs" / "deep_rl"
CONFIG_PATHS: dict[str, Path] = {
    "fc_cnn_td_afterstate": CONFIG_DIR / "fc_cnn_td_afterstate.yaml",
    "fc_cnn_double_dqn": CONFIG_DIR / "fc_cnn_double_dqn.yaml",
}
DEEP_RL_OUTPUT_ROOT: Path = PROJECT_ROOT / "outputs"

#: Values that the task specification fixes for both methods.  ``validate_config``
#: refuses to run a formal experiment if any of them was edited.
SHARED_FIXED: dict[str, Any] = {
    "experiment.training_games": 500000,
    "experiment.training_runs": 1,
    "experiment.eval_games": 1000,
    "experiment.eval_interval_games": 10000,
    "experiment.checkpoint_interval_games": 50000,
    "experiment.train_seed": 20261216,
    "environment.board_size": 4,
    "environment.initial_tiles": 2,
    "environment.spawn_prob_2": 0.9,
    "environment.spawn_prob_4": 0.1,
    "environment.uniform_empty_spawn": True,
    "environment.continue_after_2048": True,
    "environment.terminal_when_no_legal_actions": True,
    "environment.reward_shaping": False,
    "environment.reward_clipping": False,
    "environment.search": "none",
    "environment.gamma": 1.0,
    "model.architecture": "fc_cnn_global_embedding",
    "model.tile_one_hot_channels": 16,
    "model.position_channels": 8,
    "model.global_fc_dims": [32, 128],
    "model.conv_channels": [256, 512],
    "model.dense_dims": [1024, 256],
    "model.init": "truncated_normal",
    "model.init_mean": 0.0,
    "model.init_std": 0.1,
    "model.init_truncate_sigma": 2.0,
    "training.generator_workers": 5,
    "training.trainer_workers": 1,
    "training.restart": False,
    "training.jump_start": False,
    "training.symmetry_augmentation": False,
    "training.tie_break": "seeded_rng",
}

METHOD_FIXED: dict[str, dict[str, Any]] = {
    "fc_cnn_td_afterstate": {
        "model.output_dim": 1,
        "training.algorithm": "td_afterstate",
        "training.optimizer": "Adam",
        "training.learning_rate": 0.001,
        "training.beta1": 0.9,
        "training.beta2": 0.999,
        "training.epsilon": 1.0e-7,
        "training.loss": "mse",
        "training.batch_size": 1024,
        "training.replay_shuffle": False,
        "training.priority_replay": False,
        "training.n_step": 1,
    },
    "fc_cnn_double_dqn": {
        "model.output_dim": 4,
        "training.algorithm": "double_dqn",
        "training.optimizer": "RMSprop",
        "training.learning_rate": 0.00025,
        "training.alpha": 0.95,
        "training.epsilon": 0.01,
        "training.momentum": 0.0,
        "training.loss": "mse",
        "training.batch_size": 32,
        "training.replay_capacity": 1000000,
        "training.replay_warmup_transitions": 50000,
        "training.train_every_env_steps": 4,
        "training.target_update_every_optimizer_steps": 10000,
        "training.target_update": "hard",
        "training.epsilon_start": 1.0,
        "training.epsilon_end": 0.1,
        "training.epsilon_decay_env_steps": 1000000,
        "training.evaluation_epsilon": 0.0,
        "training.use_prioritized_replay": False,
        "training.use_dueling": False,
        "training.double_dqn": True,
        "training.n_step": 1,
        "training.replay_sampling": "uniform",
    },
}

# ---------------------------------------------------------------------------
# Minimal YAML subset loader / dumper (fallback when PyYAML is unavailable)
# ---------------------------------------------------------------------------
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    if text == "":
        return ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    lowered = text.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("null", "~"):
        return None
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text) and any(ch in text for ch in ".eE"):
        return float(text)
    return text


def _strip_comment(line: str) -> str:
    # The configs never contain '#' inside quoted strings.
    idx = line.find("#")
    return line if idx < 0 else line[:idx]


def _parse_yaml_block(lines: list[tuple[int, str]], index: int, indent: int) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(lines):
        line_indent, text = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError(f"unexpected indentation in config near: {text!r}")
        if ":" not in text:
            raise ValueError(f"expected 'key: value' in config, got: {text!r}")
        key, _, rest = text.partition(":")
        key = key.strip()
        rest = rest.strip()
        index += 1
        if rest:
            result[key] = _parse_scalar(rest)
        else:
            if index < len(lines) and lines[index][0] > indent:
                child, index = _parse_yaml_block(lines, index, lines[index][0])
                result[key] = child
            else:
                result[key] = {}
    return result, index


def _load_yaml_fallback(text: str) -> dict[str, Any]:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = _strip_comment(raw).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        if "\t" in stripped[:indent]:
            raise ValueError("tabs are not supported in the config YAML")
        lines.append((indent, stripped.strip()))
    if not lines:
        return {}
    data, index = _parse_yaml_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ValueError("could not parse the whole config file")
    return data


def _scalar_to_yaml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return repr(value)
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_scalar_to_yaml(v) for v in value) + "]"
    text = str(value)
    if text == "" or any(ch in text for ch in ":#[]{},") or text.lower() in ("true", "false", "null", "yes", "no"):
        return '"' + text.replace('"', '\\"') + '"'
    return text


def _dump_yaml_fallback(data: dict[str, Any], indent: int = 0) -> str:
    lines: list[str] = []
    pad = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            if not value:
                lines.append(f"{pad}{key}: {{}}")
            else:
                lines.append(f"{pad}{key}:")
                lines.append(_dump_yaml_fallback(value, indent + 2))
        else:
            lines.append(f"{pad}{key}: {_scalar_to_yaml(value)}")
    return "\n".join(lines)


def _yaml_module() -> Any | None:
    try:  # PyYAML is optional (listed in requirements-deep-rl.txt)
        import yaml  # type: ignore

        return yaml
    except Exception:
        return None


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping; falls back to the built-in subset parser."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    yaml = _yaml_module()
    if yaml is not None:
        data = yaml.safe_load(text)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: top-level YAML value must be a mapping")
        return data
    return _load_yaml_fallback(text)


def dump_yaml_file(path: str | Path, data: dict[str, Any]) -> None:
    """Write a mapping as YAML (PyYAML when available, fallback otherwise)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml = _yaml_module()
    if yaml is not None:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
    else:
        text = _dump_yaml_fallback(data) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def get_in(data: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read ``a.b.c`` from a nested mapping."""
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is not None:
                return default
            raise KeyError(f"missing config key: {dotted}")
        node = node[part]
    return node


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-15)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    return actual == expected


def config_path_for(method: str) -> Path:
    if method not in CONFIG_PATHS:
        raise KeyError(f"unknown Deep RL method: {method!r}")
    return CONFIG_PATHS[method]


def load_config(method: str, path: str | Path | None = None) -> dict[str, Any]:
    """Load a method config and validate the fixed protocol values."""
    cfg_path = Path(path) if path is not None else config_path_for(method)
    raw = load_yaml_file(cfg_path)
    cfg = validate_config(raw, method)
    cfg["_meta"] = {
        "method": method,
        "config_path": str(cfg_path),
        "project_root": str(PROJECT_ROOT),
    }
    return cfg


def validate_config(cfg: dict[str, Any], method: str) -> dict[str, Any]:
    """Validate fixed values and return ``cfg`` (raises ``ValueError`` on drift)."""
    if method not in METHOD_FIXED:
        raise ValueError(f"unknown method: {method!r}")
    if get_in(cfg, "experiment.method") != method:
        raise ValueError(
            f"config experiment.method={get_in(cfg, 'experiment.method')!r} does not match --method {method!r}"
        )
    fixed = dict(SHARED_FIXED)
    fixed.update(METHOD_FIXED[method])
    problems: list[str] = []
    for dotted, expected in fixed.items():
        try:
            actual = get_in(cfg, dotted)
        except KeyError:
            problems.append(f"{dotted}: missing (expected {expected!r})")
            continue
        if not _values_equal(actual, expected):
            problems.append(f"{dotted}: got {actual!r}, expected fixed value {expected!r}")
    # method-specific extras that are not in the shared table
    if method == "fc_cnn_td_afterstate":
        for dotted in ("training.replay_shuffle",):
            pass
    if problems:
        raise ValueError(
            "Deep RL config deviates from the fixed experimental protocol:\n  - "
            + "\n  - ".join(problems)
        )
    return cfg


def resolve_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    """Return absolute paths for the outputs declared in ``cfg``."""
    meta = cfg.get("_meta", {})
    root = Path(meta.get("project_root", PROJECT_ROOT))

    def _abs(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (root / p)

    exp = cfg["experiment"]
    paths = {
        "root": root,
        "final_checkpoint": _abs(exp["final_checkpoint"]),
        "checkpoint_dir": _abs(exp["checkpoint_dir"]),
        "cache_dir": _abs(exp["checkpoint_dir"]) / "cache",
        "log_dir": _abs(exp["log_dir"]),
        "eval_seeds": _abs(exp["log_dir"]) / "evaluation_seeds.csv",
    }
    return paths


def method_short_name(method: str) -> str:
    if method == "fc_cnn_td_afterstate":
        return "FC-CNN+TD-Afterstate"
    if method == "fc_cnn_double_dqn":
        return "FC-CNN+Double DQN"
    return method


__all__ = [
    "CONFIG_DIR",
    "CONFIG_PATHS",
    "DEEP_RL_OUTPUT_ROOT",
    "METHOD_FIXED",
    "PROJECT_ROOT",
    "SHARED_FIXED",
    "config_path_for",
    "dump_yaml_file",
    "get_in",
    "load_config",
    "load_yaml_file",
    "method_short_name",
    "resolve_paths",
    "validate_config",
]
