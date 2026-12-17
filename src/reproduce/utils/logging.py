"""Logging and JSON helpers (no plotting code).

* :func:`timestamp`, :func:`safe_name`, :func:`format_duration` -- small formatting helpers.
* :func:`save_json` / :func:`load_json` -- JSON I/O with numpy/path/enum support.
* :class:`TrainLogger` -- append-safe, resume-safe training log writer.

Training log format (DEV_SPEC):

* ``outputs/logs/reproduce/training/<algorithm>_run<NN>.csv`` with the exact header
  ``trained_games,win_rate,mean_score,std_score,max_tile,eval_games,cpu_time_seconds``,
  one row per evaluation point;
* ``outputs/logs/reproduce/training/<algorithm>_run<NN>.json`` with run metadata, config,
  paths, the full list of evaluations and the final (last) metrics.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.reproduce import config

#: Exact CSV header of training logs (order matters).
TRAIN_CSV_HEADER: tuple[str, ...] = (
    "trained_games",
    "win_rate",
    "mean_score",
    "std_score",
    "max_tile",
    "eval_games",
    "cpu_time_seconds",
)

#: Integer-valued columns of the training CSV.
_INT_COLUMNS = frozenset({"trained_games", "max_tile", "eval_games"})


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def timestamp() -> str:
    """Current local time as an ISO-8601 string with UTC offset (seconds precision)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def safe_name(name: str) -> str:
    """Return a filesystem-safe file-name fragment (keeps ``A-Za-z0-9._-``).

    Runs of other characters (spaces, slashes, colons, ...) collapse to a
    single underscore; leading/trailing separators are stripped.  An empty
    result becomes ``"unnamed"``.
    """
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or "unnamed"


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as ``12.34s`` / ``2m 05s`` / ``1h 02m 05s``."""
    value = float(seconds)
    if value < 0:
        raise ValueError(f"duration must be >= 0, got {seconds!r}")
    if value < 60.0:
        return f"{value:.2f}s"
    whole = int(round(value))
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


# --------------------------------------------------------------------------- #
# JSON I/O
# --------------------------------------------------------------------------- #


def _json_default(value: Any) -> Any:
    """JSON encoder fallback for numpy values, paths, enums, dataclasses, EvalResult."""
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict) and not isinstance(value, (dict, list, tuple, str)):
        return to_dict()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return list(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def save_json(data: Any, path: str | Path, *, indent: int = 2) -> Path:
    """Write ``data`` as UTF-8 JSON to ``path`` (creating parent directories).

    Numpy scalars/arrays, ``Path`` objects, enums and dataclasses (including
    :class:`~src.reproduce.utils.metrics.EvalResult`) are converted automatically.  The
    file is written via a temporary file and ``os.replace`` so readers never
    see a partially written JSON document.  Returns the written path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=indent, default=_json_default) + "\n"
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best-effort cleanup
                pass
    return target


def load_json(path: str | Path) -> Any:
    """Read and parse a UTF-8 JSON file."""
    source = Path(path)
    return json.loads(source.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Training CSV helpers
# --------------------------------------------------------------------------- #


def _parse_csv_value(column: str, raw: str) -> int | float:
    """Convert one CSV cell to ``int`` (integer columns) or ``float``."""
    if column in _INT_COLUMNS:
        return int(raw)
    return float(raw)


def read_training_csv(path: str | Path) -> list[dict[str, int | float]]:
    """Read a training CSV into a list of typed row dictionaries.

    Raises :class:`ValueError` when the header does not match
    :data:`TRAIN_CSV_HEADER`.  An empty file yields an empty list.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"training log not found: {source}")
    # utf-8-sig tolerates a UTF-8 BOM (e.g. a CSV re-saved by a spreadsheet tool).
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return []
        if [column.strip() for column in header] != list(TRAIN_CSV_HEADER):
            raise ValueError(
                f"unexpected training CSV header in {source}: {header!r}; "
                f"expected {list(TRAIN_CSV_HEADER)!r}"
            )
        rows: list[dict[str, int | float]] = []
        for line_number, cells in enumerate(reader, start=2):
            if not cells or all(not cell.strip() for cell in cells):
                continue
            if len(cells) != len(TRAIN_CSV_HEADER):
                raise ValueError(
                    f"malformed row {line_number} in {source}: expected "
                    f"{len(TRAIN_CSV_HEADER)} values, got {len(cells)}"
                )
            try:
                row = {
                    column: _parse_csv_value(column, cell.strip())
                    for column, cell in zip(TRAIN_CSV_HEADER, cells)
                }
            except ValueError as exc:
                raise ValueError(f"malformed row {line_number} in {source}: {exc}") from exc
            rows.append(row)
    return rows


def _format_csv_value(column: str, value: Any) -> str:
    """Format one CSV cell losslessly (integers plain, floats via ``repr``)."""
    if column in _INT_COLUMNS:
        return str(int(value))
    return repr(float(value))


# --------------------------------------------------------------------------- #
# TrainLogger
# --------------------------------------------------------------------------- #


class TrainLogger:
    """Append-safe, resume-safe writer for one training run's CSV + JSON logs.

    A run is identified by ``(algorithm, run)`` and produces:

    * ``<log_dir>/<algorithm>_run<NN>.csv`` -- one row per evaluation point, with
      header :data:`TRAIN_CSV_HEADER`;
    * ``<log_dir>/<algorithm>_run<NN>.json`` -- algorithm/run/status/config/paths,
      every evaluation row, the final row (also flattened at the top level) and
      any extra metadata passed to :meth:`finalize`.

    With ``resume=True`` (default) existing rows are loaded from the CSV and new
    evaluations are appended, so an interrupted run can continue logging without
    duplicating the header or losing earlier rows.  The CSV is the source of
    truth: the JSON file is rewritten after every change and rebuilt from the
    CSV on resume.
    """

    def __init__(
        self,
        algorithm: str,
        run: int = 0,
        log_dir: str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        resume: bool = True,
    ) -> None:
        if algorithm not in config.ALGORITHMS:
            raise ValueError(
                f"unknown algorithm {algorithm!r}; expected one of {config.ALGORITHMS}"
            )
        run = int(run)
        if run < 0:
            raise ValueError(f"run must be >= 0, got {run}")
        self.algorithm: str = algorithm
        self.run: int = run
        self.log_dir: Path = Path(log_dir) if log_dir is not None else config.TRAIN_LOG_DIR
        self.csv_path: Path = self.log_dir / f"{algorithm}_run{run:02d}.csv"
        self.json_path: Path = self.log_dir / f"{algorithm}_run{run:02d}.json"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        existing_meta: dict[str, Any] = {}
        existing_rows: list[dict[str, int | float]] = []
        if resume:
            if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
                existing_rows = read_training_csv(self.csv_path)
            if self.json_path.exists():
                try:
                    loaded = load_json(self.json_path)
                    if isinstance(loaded, dict):
                        existing_meta = loaded
                except (OSError, json.JSONDecodeError, ValueError):
                    existing_meta = {}
        else:
            # Start fresh: truncate the CSV and drop stale JSON state.
            self.csv_path.write_text("", encoding="utf-8")

        self.created_at: str = str(existing_meta.get("created_at") or timestamp())
        self.updated_at: str = timestamp()
        self.status: str = str(existing_meta.get("status") or "running")
        self.finished_at: str | None = existing_meta.get("finished_at")
        existing_config = existing_meta.get("config")
        config_dict: dict[str, Any] = dict(existing_config) if isinstance(existing_config, Mapping) else {}
        if metadata:
            config_dict.update(dict(metadata))
        self.config: dict[str, Any] = config_dict
        existing_extra = existing_meta.get("extra")
        self.extra: dict[str, Any] = dict(existing_extra) if isinstance(existing_extra, Mapping) else {}
        self.rows: list[dict[str, int | float]] = [dict(row) for row in existing_rows]
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            self._write_header()
        self._write_metadata()

    # -- paths & state ------------------------------------------------------
    @property
    def run_tag(self) -> str:
        """Run identifier used in file names, e.g. ``"run00"``."""
        return f"run{self.run:02d}"

    @property
    def last_row(self) -> dict[str, int | float] | None:
        """Most recent logged evaluation row, or ``None`` if none yet."""
        return dict(self.rows[-1]) if self.rows else None

    @property
    def evaluations(self) -> list[dict[str, int | float]]:
        """Copy of all logged evaluation rows in chronological order."""
        return [dict(row) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    # -- CSV ----------------------------------------------------------------
    def _write_header(self) -> None:
        self.csv_path.write_text(",".join(TRAIN_CSV_HEADER) + "\n", encoding="utf-8")

    def _append_row(self, row: Mapping[str, Any]) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            self._write_header()
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow([_format_csv_value(column, row[column]) for column in TRAIN_CSV_HEADER])
            handle.flush()

    # -- JSON ---------------------------------------------------------------
    def _write_metadata(self) -> None:
        self.updated_at = timestamp()
        final: dict[str, int | float] | None = dict(self.rows[-1]) if self.rows else None
        meta: dict[str, Any] = {
            "algorithm": self.algorithm,
            "run": self.run,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "csv_path": str(self.csv_path),
            "json_path": str(self.json_path),
            "config": self.config,
            "evaluations": [dict(row) for row in self.rows],
            "num_evaluations": len(self.rows),
            "final": final,
        }
        if self.finished_at:
            meta["finished_at"] = self.finished_at
        if self.extra:
            meta["extra"] = self.extra
        if final is not None:
            # Flatten final metrics at the top level for easy consumption.
            for key in TRAIN_CSV_HEADER:
                meta[key] = final[key]
        save_json(meta, self.json_path)

    # -- public API ---------------------------------------------------------
    def log_eval(
        self,
        trained_games: int,
        result: Any,
        cpu_time_seconds: float,
    ) -> dict[str, int | float]:
        """Append one evaluation row to the CSV and refresh the JSON metadata.

        Parameters
        ----------
        trained_games:
            Number of training games completed when the evaluation was run.
        result:
            An :class:`~src.reproduce.utils.metrics.EvalResult`, a mapping with the same
            keys (``win_rate``, ``mean_score``, ``std_score``, ``max_tile``,
            ``num_games``/``eval_games``), or any object exposing those attributes.
        cpu_time_seconds:
            Cumulative learning CPU time (excluding evaluation), in seconds.

        Returns
        -------
        dict[str, int | float]
            The row that was appended, keyed by :data:`TRAIN_CSV_HEADER`.
        """
        trained = int(trained_games)
        if trained < 0:
            raise ValueError(f"trained_games must be >= 0, got {trained_games!r}")
        cpu_time = float(cpu_time_seconds)
        if cpu_time < 0:
            raise ValueError(f"cpu_time_seconds must be >= 0, got {cpu_time_seconds!r}")
        row = self._extract_row(trained, result, cpu_time)
        self._append_row(row)
        self.rows.append(row)
        self.status = "running"
        self.finished_at = None
        self._write_metadata()
        return dict(row)

    def finalize(
        self,
        result: Any | None = None,
        *,
        trained_games: int | None = None,
        cpu_time_seconds: float | None = None,
        **extra: Any,
    ) -> Path:
        """Mark the run completed and write the final JSON metadata.

        When ``result`` is given, it is logged first with :meth:`log_eval`
        (using the last row's ``trained_games``/``cpu_time_seconds`` when not
        supplied).  Extra keyword arguments are stored under ``"extra"`` in the
        JSON metadata.  Returns the JSON path.
        """
        if result is not None:
            if trained_games is None:
                trained_games = self.rows[-1]["trained_games"] if self.rows else 0
            if cpu_time_seconds is None:
                cpu_time_seconds = self.rows[-1]["cpu_time_seconds"] if self.rows else 0.0
            self.log_eval(int(trained_games), result, float(cpu_time_seconds))
        if extra:
            self.extra.update(extra)
        self.status = "completed"
        self.finished_at = timestamp()
        self._write_metadata()
        return self.json_path

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _extract_row(trained_games: int, result: Any, cpu_time_seconds: float) -> dict[str, int | float]:
        """Normalise an EvalResult / mapping / attribute object into a CSV row."""
        if isinstance(result, Mapping):
            def get(name: str, *aliases: str) -> Any:
                for key in (name, *aliases):
                    if key in result:
                        return result[key]
                return None
            win_rate = get("win_rate")
            mean_score = get("mean_score", "total_score")
            std_score = get("std_score")
            max_tile = get("max_tile")
            eval_games = get("num_games", "eval_games")
        else:
            win_rate = getattr(result, "win_rate", None)
            mean_score = getattr(result, "mean_score", None)
            std_score = getattr(result, "std_score", None)
            max_tile = getattr(result, "max_tile", None)
            eval_games = getattr(result, "num_games", getattr(result, "eval_games", None))
        missing = [
            name
            for name, value in (
                ("win_rate", win_rate),
                ("mean_score", mean_score),
                ("std_score", std_score),
                ("max_tile", max_tile),
            )
            if value is None
        ]
        if missing:
            raise ValueError(f"evaluation result is missing required field(s): {', '.join(missing)}")
        rate = float(win_rate)
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"win_rate must be in [0, 1], got {win_rate!r}")
        score = float(mean_score)
        std = float(std_score)
        tile = int(max_tile)
        games = int(eval_games) if eval_games is not None else 0
        if games < 0:
            raise ValueError(f"eval_games must be >= 0, got {eval_games!r}")
        return {
            "trained_games": int(trained_games),
            "win_rate": rate,
            "mean_score": score,
            "std_score": std,
            "max_tile": tile,
            "eval_games": games,
            "cpu_time_seconds": float(cpu_time_seconds),
        }

    def __repr__(self) -> str:
        return (
            f"TrainLogger(algorithm={self.algorithm!r}, run={self.run}, "
            f"rows={len(self.rows)}, csv={str(self.csv_path)!r}, status={self.status!r})"
        )


__all__ = [
    "TRAIN_CSV_HEADER",
    "TrainLogger",
    "format_duration",
    "load_json",
    "read_training_csv",
    "safe_name",
    "save_json",
    "timestamp",
]
