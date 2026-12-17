"""Evaluation metrics, confidence intervals and environment metadata.

Statistical scope (important for the report):

* each new method is trained **once** (``n_train_runs = 1``), so no cross-run
  SD / CI is reported for the new methods;
* the final model is evaluated greedily on **1,000 evaluation games**; the
  reported 95% intervals are *evaluation-game-level* intervals computed from
  those 1,000 episode outcomes:
    - winning rate: Wilson score binomial interval;
    - average total score: percentile bootstrap over episode scores with a
      fixed RNG seed and 10,000 resamples.
* these intervals are NOT comparable with the 2014 paper's 30-training-run
  confidence intervals; the reports state the difference explicitly.
"""

from __future__ import annotations

import math
import os
import platform
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np

#: Two-sided 95% normal quantile.
Z_95 = 1.959963984540054
ACHIEVEMENT_TILES: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)


def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (closed form)."""
    successes = int(successes)
    n = int(n)
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n")
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2.0 * n)
    margin = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
    low = (centre - margin) / denom
    high = (centre + margin) / denom
    return max(0.0, low), min(1.0, high)


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 20261216,
    confidence: float = 0.95,
    chunk_size: int = 2_000,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of ``values``.

    Uses a freshly seeded ``numpy.random.Generator(PCG64(seed))`` so that the
    interval is exactly reproducible for a given set of episode scores.  The
    resampling is chunked to keep memory bounded.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        raise ValueError("cannot bootstrap an empty sample")
    if n_resamples < 1000:
        raise ValueError("n_resamples must be at least 1000")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    means = np.empty(int(n_resamples), dtype=np.float64)
    done = 0
    while done < n_resamples:
        take = min(chunk_size, n_resamples - done)
        idx = rng.integers(0, n, size=(take, n))
        means[done : done + take] = arr[idx].mean(axis=1)
        done += take
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def max_tile_rates(max_tiles: Sequence[int] | np.ndarray) -> dict[str, float]:
    """Fraction of evaluation games reaching each achievement tile."""
    arr = np.asarray(max_tiles, dtype=np.int64).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        raise ValueError("empty max_tiles")
    return {f"rate_{tile}": float(np.count_nonzero(arr >= tile) / n) for tile in ACHIEVEMENT_TILES}


def compute_evaluation_metrics(
    scores: Sequence[float] | np.ndarray,
    max_tiles: Sequence[int] | np.ndarray,
    steps: Sequence[int] | np.ndarray,
    *,
    reached_2048: Sequence[bool] | np.ndarray | None = None,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 20261216,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute the full evaluation summary for one checkpoint.

    ``reached_2048`` defaults to ``max_tile >= 2048`` (a game is won once a
    2048 tile appears, and the game continues afterwards).
    """
    score_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    tile_arr = np.asarray(max_tiles, dtype=np.int64).reshape(-1)
    step_arr = np.asarray(steps, dtype=np.int64).reshape(-1)
    n = score_arr.shape[0]
    if n == 0:
        raise ValueError("empty evaluation")
    if tile_arr.shape[0] != n or step_arr.shape[0] != n:
        raise ValueError("metric arrays must have equal length")
    if reached_2048 is None:
        won = tile_arr >= 2048
    else:
        won = np.asarray(reached_2048, dtype=bool).reshape(-1)
        if won.shape[0] != n:
            raise ValueError("reached_2048 length mismatch")

    wins = int(np.count_nonzero(won))
    wr_low, wr_high = wilson_interval(wins, n, z=Z_95 if confidence == 0.95 else _z_for(confidence))
    mean_score = float(score_arr.mean())
    score_low, score_high = bootstrap_mean_ci(
        score_arr,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
        confidence=confidence,
    )
    metrics: dict[str, Any] = {
        "eval_games": int(n),
        "winning_rate": float(wins / n),
        "winning_rate_ci_low": float(wr_low),
        "winning_rate_ci_high": float(wr_high),
        "mean_total_score": mean_score,
        "mean_total_score_ci_low": float(score_low),
        "mean_total_score_ci_high": float(score_high),
        "std_total_score": float(score_arr.std(ddof=1)) if n > 1 else 0.0,
        "median_total_score": float(np.median(score_arr)),
        "mean_episode_steps": float(step_arr.mean()),
        "median_episode_steps": float(np.median(step_arr)),
        "max_tile": int(tile_arr.max()),
        "ci_method": {
            "scope": "evaluation-game-level (1000 evaluation games, 1 training run)",
            "winning_rate": f"Wilson score interval ({int(round(confidence * 100))}%, z={Z_95 if confidence == 0.95 else _z_for(confidence):.6f})",
            "mean_total_score": (
                f"percentile bootstrap over episode scores, {bootstrap_resamples} resamples, "
                f"fixed seed {bootstrap_seed}, confidence {confidence}"
            ),
            "std_total_score": "sample standard deviation across evaluation episodes (ddof=1)",
        },
    }
    metrics.update(max_tile_rates(tile_arr))
    return metrics


def _z_for(confidence: float) -> float:
    """Inverse normal CDF for a two-sided confidence level (Acklam approximation)."""
    p = (1.0 + float(confidence)) / 2.0
    # Acklam's rational approximation of the standard normal quantile.
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


# ---------------------------------------------------------------------------
# Environment / hardware metadata (for run_summary.json and reports)
# ---------------------------------------------------------------------------
def _cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg  # type: ignore

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        pass
    try:
        return platform.processor() or platform.machine()
    except Exception:
        return "unknown"


def _total_memory_bytes() -> int | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return int(page * pages)
    except Exception:
        return None


def _nvidia_smi() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
            keys = ["name", "driver_version", "memory_total_mib", "memory_used_mib", "utilization_gpu_pct", "temperature_c", "power_draw_w"]
            for key, value in zip(keys, parts):
                info[key] = value
    except Exception:
        pass
    return info


def collect_hardware_info() -> dict[str, Any]:
    """CPU / GPU / RAM / software versions at the time of the run."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_name": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "total_memory_bytes": _total_memory_bytes(),
        "nvidia_smi": _nvidia_smi(),
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        info["cpu_affinity_count"] = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        import numba  # type: ignore

        info["numba_version"] = numba.__version__
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version()
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = {
                "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
                "multi_processor_count": int(props.multi_processor_count),
                "compute_capability": f"{props.major}.{props.minor}",
            }
            info["gpu_device_count"] = int(torch.cuda.device_count())
    except Exception:
        pass
    try:
        info["numpy_version"] = np.__version__
    except Exception:
        pass
    return info


def format_table_bool(value: bool) -> str:
    return "true" if value else "false"


__all__ = [
    "ACHIEVEMENT_TILES",
    "Z_95",
    "bootstrap_mean_ci",
    "collect_hardware_info",
    "compute_evaluation_metrics",
    "max_tile_rates",
    "wilson_interval",
]
