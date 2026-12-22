"""Configuration for the three stochastic-reward experiments.

Each method is fully described by one YAML file under configs/stochastic_reward/:

* ``pbrs_td_afterstate.yaml`` -- two-stage paired PBRS + Post-Decision TD;
* ``pbrs_coupled_dual.yaml``  -- two-stage paired PBRS + Coupled Dual-TD;
* ``asym_coupled_dual.yaml``  -- asymmetric risk-sensitive r_sto + Coupled Dual-TD.

The loader is a small built-in YAML-subset parser (same dialect as the other
branches; no PyYAML dependency).  It validates the protocol invariants shared by
all three methods: 17 x 4-tuple network, 15 values, alpha = 0.0025, epsilon = 0,
gamma = 1, one run, shared seeds.  The module is branch-local: it never imports
src.reproduce, src.deep_rl or src.post_decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = PROJECT_ROOT / "configs" / "stochastic_reward"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

#: Interval / resumable checkpoints live in one sub-directory per method.
CHECKPOINT_DIR: Path = OUTPUTS_DIR / "checkpoints" / "stochastic_reward"
#: Latest usable model checkpoint (top-level outputs/checkpoints, new file only).
CHECKPOINT_LATEST_DIR: Path = OUTPUTS_DIR / "checkpoints"
LOG_DIR: Path = OUTPUTS_DIR / "logs" / "stochastic_reward"
TRAIN_LOG_DIR: Path = LOG_DIR / "training"
EVAL_LOG_DIR: Path = LOG_DIR / "evaluation"
FIGURE_DIR: Path = OUTPUTS_DIR / "figures" / "stochastic_reward"
REPORT_DIR: Path = OUTPUTS_DIR / "reports" / "stochastic_reward"

#: Canonical method ids (order = report order).
METHODS: tuple[str, ...] = (
    "pbrs_td_afterstate",
    "pbrs_coupled_dual",
    "asym_coupled_dual",
)
METHOD_LABELS: dict[str, str] = {
    "pbrs_td_afterstate": "PBRS TD-Afterstate",
    "pbrs_coupled_dual": "PBRS Coupled Dual-TD",
    "asym_coupled_dual": "Asymmetric Coupled Dual-TD",
}
METHOD_ALGORITHM: dict[str, str] = {
    "pbrs_td_afterstate": "pbrs-td-afterstate",
    "pbrs_coupled_dual": "pbrs-coupled-dual",
    "asym_coupled_dual": "asym-coupled-dual",
}
CONFIG_FILES: dict[str, str] = {
    "pbrs_td_afterstate": "pbrs_td_afterstate.yaml",
    "pbrs_coupled_dual": "pbrs_coupled_dual.yaml",
    "asym_coupled_dual": "asym_coupled_dual.yaml",
}
#: Latest-model checkpoint file names (top-level outputs/checkpoints directory).
LATEST_CHECKPOINT_NAMES: dict[str, str] = {
    "pbrs_td_afterstate": "stochastic_reward_pbrs_td_afterstate.npz",
    "pbrs_coupled_dual": "stochastic_reward_pbrs_coupled_dual.npz",
    "asym_coupled_dual": "stochastic_reward_asym_coupled_dual.npz",
}

SCHEMA: str = "2048-stochastic-reward-config/v1"
#: File used to store the "latest" resumable state of one method.
RESUME_CHECKPOINT_NAME: str = "latest.npz"

#: Read-only post_decision baseline artifacts used only by the report layer.
POST_DECISION_MULTIRUN_SUMMARY: Path = (
    OUTPUTS_DIR / "logs" / "post_decision" / "multirun" / "summary.json"
)
POST_DECISION_EXTENSION_DIR: Path = (
    OUTPUTS_DIR / "logs" / "post_decision" / "extensions"
)


def latest_checkpoint_path(method: str) -> Path:
    """Path of the latest usable model checkpoint for method."""
    return CHECKPOINT_LATEST_DIR / LATEST_CHECKPOINT_NAMES[method]


def interval_checkpoint_path(method: str, trained_games: int) -> Path:
    """Path of the interval checkpoint after trained_games training games."""
    return CHECKPOINT_DIR / method / f"step_{int(trained_games):06d}.npz"


def resume_checkpoint_path(method: str) -> Path:
    """Path of the latest resumable (interval) checkpoint for method."""
    return CHECKPOINT_DIR / method / RESUME_CHECKPOINT_NAME


def ensure_output_dirs() -> None:
    """Create every output directory used by the stochastic_reward branch."""
    for path in (
        CHECKPOINT_DIR,
        CHECKPOINT_LATEST_DIR,
        LOG_DIR,
        TRAIN_LOG_DIR,
        EVAL_LOG_DIR,
        FIGURE_DIR,
        REPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Built-in YAML-subset loader (same dialect as configs/post_decision/*.yaml)
# ---------------------------------------------------------------------------
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


def _strip_comment(line: str) -> str:
    quote = ""
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _split_flow(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    quote = ""
    current: list[str] = []
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
            current.append(char)
        elif char in "[{":
            depth += 1
            current.append(char)
        elif char in "]}":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    if text == "":
        return ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [] if not inner else [_parse_scalar(part) for part in _split_flow(inner)]
    lowered = text.lower()
    if lowered in ("true", "yes"):
        return True
    if lowered in ("false", "no"):
        return False
    if lowered in ("null", "~"):
        return None
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text) and any(ch in text for ch in ".eE"):
        return float(text)
    return text


def _parse_block(lines: list[tuple[int, str]], index: int, indent: int) -> tuple[Any, int]:
    if lines[index][1].startswith("- "):
        items: list[Any] = []
        while index < len(lines):
            line_indent, text = lines[index]
            if line_indent != indent or not text.startswith("- "):
                break
            items.append(_parse_scalar(text[2:].strip()))
            index += 1
        return items, index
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
        elif index < len(lines) and lines[index][0] > indent:
            child, index = _parse_block(lines, index, lines[index][0])
            result[key] = child
        else:
            result[key] = {}
    return result, index


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load one stochastic_reward YAML mapping with the built-in parser."""
    path = Path(path)
    lines: list[tuple[int, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = _strip_comment(raw).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        if "\t" in stripped[:indent]:
            raise ValueError(f"{path}: tabs are not supported in config YAML")
        lines.append((indent, stripped.strip()))
    if not lines:
        return {}
    data, index = _parse_block(lines, 0, lines[0][0])
    if index != len(lines):
        raise ValueError(f"{path}: could not parse the whole config file")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML value must be a mapping")
    return data


# ---------------------------------------------------------------------------
# Typed, validated protocol configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StochasticRewardConfig:
    """Typed view of one stochastic_reward experiment config."""

    method: str
    label: str
    runs: int
    games: int
    alpha: float
    epsilon: float
    eval_games: int
    curve_eval_interval: int
    curve_eval_games: int
    save_every: int
    chunk_games: int
    train_seed: int
    eval_seed: int
    curve_eval_seed: int
    backend: str

    board_size: int
    initial_tiles: int
    spawn_two_prob: float
    spawn_four_prob: float
    win_tile: int

    network_name: str
    tuple_length: int
    num_values: int
    num_tuples: int
    tuple_weights: int
    total_weights: int
    position_weights: tuple[int, ...]
    max_exponent: int
    max_tile_representable: int
    tuple_cells: tuple[tuple[int, ...], ...]

    alpha_v: float | None
    alpha_u: float | None
    gamma: float

    #: PBRS methods: beta and the board-potential weights (0 for asym).
    beta: float
    w_eq: float
    w_near: float
    w_diff: float

    #: Asymmetric risk-sensitive method: expectile weights (0 for PBRS).
    lambda_pos: float
    lambda_neg: float

    # -- derived helpers -------------------------------------------------
    @property
    def is_pbrs(self) -> bool:
        return self.method in ("pbrs_td_afterstate", "pbrs_coupled_dual")

    @property
    def is_coupled_dual(self) -> bool:
        return self.method in ("pbrs_coupled_dual", "asym_coupled_dual")

    @property
    def win_exponent(self) -> int:
        return int(self.win_tile).bit_length() - 1

    @property
    def eval_points(self) -> list[int]:
        """Sorted training-game counts at which a curve evaluation happens."""
        points = list(range(self.curve_eval_interval, self.games, self.curve_eval_interval))
        points.append(self.games)
        return points

    @property
    def save_points(self) -> list[int]:
        """Sorted training-game counts at which an interval checkpoint is written."""
        return list(range(self.save_every, self.games + 1, self.save_every))

    @property
    def effective_alpha_v(self) -> float:
        return float(self.alpha if self.alpha_v is None else self.alpha_v)

    @property
    def effective_alpha_u(self) -> float:
        return float(self.alpha if self.alpha_u is None else self.alpha_u)

    @property
    def eval_beta(self) -> float:
        """Beta used by the evaluation decision rule (+beta*Phi(s'))."""
        return float(self.beta) if self.is_pbrs else 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly flat description of the protocol."""
        return {
            "method": self.method,
            "label": self.label,
            "runs": self.runs,
            "games": self.games,
            "alpha": self.alpha,
            "alpha_v": self.effective_alpha_v,
            "alpha_u": self.effective_alpha_u,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
            "beta": self.beta,
            "w_eq": self.w_eq,
            "w_near": self.w_near,
            "w_diff": self.w_diff,
            "lambda_pos": self.lambda_pos,
            "lambda_neg": self.lambda_neg,
            "eval_games": self.eval_games,
            "curve_eval_interval": self.curve_eval_interval,
            "curve_eval_games": self.curve_eval_games,
            "save_every": self.save_every,
            "chunk_games": self.chunk_games,
            "train_seed": self.train_seed,
            "eval_seed": self.eval_seed,
            "curve_eval_seed": self.curve_eval_seed,
            "backend": self.backend,
            "win_tile": self.win_tile,
            "num_tuples": self.num_tuples,
            "num_values": self.num_values,
            "tuple_length": self.tuple_length,
            "total_weights": self.total_weights,
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def config_from_mapping(data: dict[str, Any]) -> StochasticRewardConfig:
    """Validate a raw YAML mapping and build a StochasticRewardConfig."""
    _require(
        data.get("schema") == SCHEMA,
        f"unexpected config schema: {data.get('schema')!r}",
    )
    method = str(data.get("method", ""))
    _require(method in METHODS, f"unknown stochastic_reward method: {method!r}")
    label = str(data.get("label") or METHOD_LABELS[method])

    experiment = data.get("experiment") or {}
    environment = data.get("environment") or {}
    network = data.get("network") or {}
    algorithm = data.get("algorithm") or {}

    games = int(experiment["games"])
    alpha = float(experiment["alpha"])
    epsilon = float(experiment["epsilon"])
    eval_games = int(experiment["eval_games"])
    curve_eval_interval = int(experiment["curve_eval_interval"])
    curve_eval_games = int(experiment["curve_eval_games"])
    save_every = int(experiment["save_every"])
    chunk_games = int(experiment.get("train_chunk_games", experiment.get("chunk_games", save_every)))
    train_seed = int(experiment["seed"])
    eval_seed = int(experiment["eval_seed"])
    curve_eval_seed = int(experiment["curve_eval_seed"])

    _require(int(experiment.get("runs", 1)) == 1, "this branch fixes runs = 1")
    _require(games > 0 and eval_games > 0 and curve_eval_games > 0, "game counts must be positive")
    _require(0 < curve_eval_interval <= games, "curve_eval_interval must be in (0, games]")
    _require(save_every > 0 and chunk_games > 0, "save_every / chunk must be positive")
    _require(abs(alpha - 0.0025) < 1e-12, f"this branch fixes alpha = 0.0025, got {alpha}")
    _require(epsilon == 0.0, f"this branch is pure greedy (epsilon = 0), got {epsilon}")
    _require(str(experiment.get("backend", "numba")) == "numba", "only the numba backend is supported")

    board_size = int(environment.get("board_size", 4))
    cfg_board_cells = board_size * board_size
    num_tuples = int(network["num_tuples"])
    num_values = int(network["num_values"])
    tuple_length = int(network["tuple_length"])
    tuple_weights = int(network["tuple_weights"])
    total_weights = int(network["total_weights"])
    _require(board_size == 4, "this branch fixes the 4x4 board")
    _require(num_tuples == 17, f"expected the 17-tuple standard network, got {num_tuples}")
    _require(tuple_length == 4 and num_values == 15, "expected 4-tuples over 15 values")
    _require(tuple_weights == num_values ** tuple_length == 50625, "tuple_weights mismatch")
    _require(total_weights == tuple_weights * num_tuples == 860625, "total_weights mismatch")

    tuple_cells = tuple(tuple(int(v) for v in row) for row in network["tuple_cells"])
    _require(
        len(tuple_cells) == num_tuples
        and all(len(row) == tuple_length for row in tuple_cells),
        "tuple_cells shape mismatch",
    )
    _require(
        all(0 <= int(v) < cfg_board_cells for row in tuple_cells for v in row),
        "tuple_cells indices must be within the 4x4 board",
    )
    _require(len(set(tuple_cells)) == num_tuples, "tuple_cells entries must be distinct")
    position_weights = tuple(int(v) for v in network["position_weights"])
    _require(position_weights == (3375, 225, 15, 1), "unexpected position_weights")
    _require(int(environment.get("initial_tiles", 2)) == 2, "initial_tiles must be 2")
    _require(int(environment.get("win_tile", 2048)) == 2048, "win_tile must be 2048")

    kind = str(algorithm.get("kind", ""))
    gamma = float(algorithm.get("gamma", 1.0))
    _require(abs(gamma - 1.0) < 1e-15, f"this branch fixes gamma = 1.0, got {gamma}")

    if method == "pbrs_td_afterstate":
        _require(kind == "pbrs_td_afterstate", f"{method}: unexpected algorithm.kind {kind!r}")
        alpha_v = None
        alpha_u = None
        beta = float(algorithm.get("beta", 1.0))
        potential = algorithm.get("potential") or {}
        w_eq = float(potential.get("w_eq", 2.0))
        w_near = float(potential.get("w_near", 1.0))
        w_diff = float(potential.get("w_diff", 0.5))
        lambda_pos = 0.0
        lambda_neg = 0.0
        _require(beta >= 0.0, "beta must be non-negative")
        _require(w_eq >= 0.0 and w_near >= 0.0 and w_diff >= 0.0, "potential weights must be non-negative")
    elif method == "pbrs_coupled_dual":
        _require(kind == "pbrs_coupled_dual", f"{method}: unexpected algorithm.kind {kind!r}")
        alpha_v = float(algorithm.get("alpha_v", alpha))
        alpha_u = float(algorithm.get("alpha_u", alpha))
        beta = float(algorithm.get("beta", 1.0))
        potential = algorithm.get("potential") or {}
        w_eq = float(potential.get("w_eq", 2.0))
        w_near = float(potential.get("w_near", 1.0))
        w_diff = float(potential.get("w_diff", 0.5))
        lambda_pos = 0.0
        lambda_neg = 0.0
        _require(alpha_v > 0.0 and alpha_u > 0.0, "alpha_v/alpha_u must be positive")
        _require(beta >= 0.0, "beta must be non-negative")
        _require(w_eq >= 0.0 and w_near >= 0.0 and w_diff >= 0.0, "potential weights must be non-negative")
    else:  # asym_coupled_dual
        _require(kind == "asym_coupled_dual", f"{method}: unexpected algorithm.kind {kind!r}")
        alpha_v = float(algorithm.get("alpha_v", alpha))
        alpha_u = float(algorithm.get("alpha_u", alpha))
        alpha_v = float(alpha_v)
        alpha_u = float(alpha_u)
        beta = 0.0
        w_eq = 0.0
        w_near = 0.0
        w_diff = 0.0
        lambda_pos = float(algorithm.get("lambda_pos", 0.0))
        lambda_neg = float(algorithm.get("lambda_neg", 0.15))
        _require(alpha_v > 0.0 and alpha_u > 0.0, "alpha_v/alpha_u must be positive")
        _require(lambda_pos >= 0.0 and lambda_neg >= 0.0, "lambda_pos/lambda_neg must be non-negative")

    return StochasticRewardConfig(
        method=method,
        label=label,
        runs=int(experiment.get("runs", 1)),
        games=games,
        alpha=alpha,
        epsilon=epsilon,
        eval_games=eval_games,
        curve_eval_interval=curve_eval_interval,
        curve_eval_games=curve_eval_games,
        save_every=save_every,
        chunk_games=chunk_games,
        train_seed=train_seed,
        eval_seed=eval_seed,
        curve_eval_seed=curve_eval_seed,
        backend=str(experiment.get("backend", "numba")),
        board_size=board_size,
        initial_tiles=int(environment.get("initial_tiles", 2)),
        spawn_two_prob=float(environment.get("spawn_two_prob", 0.9)),
        spawn_four_prob=float(environment.get("spawn_four_prob", 0.1)),
        win_tile=int(environment.get("win_tile", 2048)),
        network_name=str(network.get("name", "standard")),
        tuple_length=tuple_length,
        num_values=num_values,
        num_tuples=num_tuples,
        tuple_weights=tuple_weights,
        total_weights=total_weights,
        position_weights=position_weights,
        max_exponent=int(network.get("max_exponent", 14)),
        max_tile_representable=int(network.get("max_tile_representable", 16384)),
        tuple_cells=tuple_cells,
        alpha_v=alpha_v,
        alpha_u=alpha_u,
        gamma=gamma,
        beta=beta,
        w_eq=w_eq,
        w_near=w_near,
        w_diff=w_diff,
        lambda_pos=lambda_pos,
        lambda_neg=lambda_neg,
    )


@lru_cache(maxsize=None)
def get_config(method: str) -> StochasticRewardConfig:
    """Load and cache the validated configuration of method."""
    if method not in CONFIG_FILES:
        raise ValueError(f"unknown stochastic_reward method {method!r}; expected one of {METHODS}")
    data = load_yaml_file(CONFIG_DIR / CONFIG_FILES[method])
    cfg = config_from_mapping(data)
    if cfg.method != method:
        raise ValueError(f"{CONFIG_FILES[method]}: method={cfg.method!r} does not match {method!r}")
    return cfg


def all_configs() -> dict[str, StochasticRewardConfig]:
    """Return {method: config} for all three methods."""
    return {method: get_config(method) for method in METHODS}


__all__ = [
    "CHECKPOINT_DIR",
    "CHECKPOINT_LATEST_DIR",
    "CONFIG_DIR",
    "CONFIG_FILES",
    "FIGURE_DIR",
    "LATEST_CHECKPOINT_NAMES",
    "LOG_DIR",
    "METHODS",
    "METHOD_ALGORITHM",
    "METHOD_LABELS",
    "OUTPUTS_DIR",
    "POST_DECISION_EXTENSION_DIR",
    "POST_DECISION_MULTIRUN_SUMMARY",
    "PROJECT_ROOT",
    "REPORT_DIR",
    "RESUME_CHECKPOINT_NAME",
    "SCHEMA",
    "StochasticRewardConfig",
    "TRAIN_LOG_DIR",
    "EVAL_LOG_DIR",
    "all_configs",
    "config_from_mapping",
    "ensure_output_dirs",
    "get_config",
    "interval_checkpoint_path",
    "latest_checkpoint_path",
    "load_yaml_file",
    "resume_checkpoint_path",
]
