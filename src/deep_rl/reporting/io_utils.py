"""Small I/O helpers shared by the reporting modules (no third-party deps)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False)
    target.write_text(text + "\n", encoding="utf-8", newline="\n")
    return target


def write_text(path: str | Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


def read_csv_rows(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file into ``(fieldnames, rows)`` using ``csv.DictReader``.

    Empty trailing columns and a possible UTF-8 BOM are tolerated.  ``None``
    keys (extra unnamed columns) and ``None`` values (short rows) are dropped /
    converted to ``""`` so callers can use plain dictionary access.
    """
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        rows: list[dict[str, str]] = []
        for raw in reader:
            row: dict[str, str] = {}
            for key, value in raw.items():
                if key is None:
                    continue
                clean_key = key.strip()
                row[clean_key] = "" if value is None else str(value).strip()
            if not any(value != "" for value in row.values()):
                continue  # skip blank lines
            rows.append(row)
    return fieldnames, rows


def write_csv(path: str | Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key, "")) for key in fieldnames})
    return target


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        return repr(value)
    return value


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_record(path: str | Path, *, root: str | Path | None = None, hash_file: bool = True) -> dict[str, Any]:
    """Describe an input file (path relative to root, size, sha256)."""
    p = Path(path)
    record: dict[str, Any] = {"path": str(p)}
    if root is not None:
        try:
            record["path"] = p.resolve().relative_to(Path(root).resolve()).as_posix()
        except (ValueError, OSError):
            record["path"] = p.as_posix()
    if p.exists():
        record["exists"] = True
        record["size_bytes"] = p.stat().st_size
        if hash_file:
            record["sha256"] = sha256_file(p)
    else:
        record["exists"] = False
    return record


def resolve_path(value: str | Path, *, root: str | Path) -> Path:
    """Resolve an absolute path or a project-root relative path."""
    p = Path(value)
    if p.is_absolute():
        return p
    return Path(root) / p


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


__all__ = [
    "ensure_dir",
    "sha256_file",
    "sha256_bytes",
    "read_json",
    "write_json",
    "write_text",
    "read_csv_rows",
    "write_csv",
    "now_iso",
    "file_record",
    "resolve_path",
    "env_flag",
]
