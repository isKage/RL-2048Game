"""Lightweight self-checks for generated reports (numbers, figures, PDFs)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class ReportingSelfCheckError(RuntimeError):
    """Raised when a generated deliverable fails its own consistency checks."""


def check(
    checks: list[dict[str, Any]],
    name: str,
    ok: bool,
    detail: Any = None,
) -> bool:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    return bool(ok)


def check_file(
    checks: list[dict[str, Any]],
    path: str | Path,
    *,
    min_bytes: int = 1,
    name: str | None = None,
) -> bool:
    p = Path(path)
    exists = p.exists()
    size = p.stat().st_size if exists else 0
    return check(
        checks,
        name or f"output.exists:{p.name}",
        exists and size >= min_bytes,
        {"path": str(p), "exists": exists, "size_bytes": size, "min_bytes": min_bytes},
    )


def check_tex_contains(
    checks: list[dict[str, Any]],
    tex: str,
    needles: Sequence[tuple[str, str]],
) -> bool:
    """Each ``(name, needle)`` must occur literally in the .tex source."""
    all_ok = True
    for name, needle in needles:
        ok = needle in tex
        all_ok &= check(checks, f"tex.contains:{name}", ok, {"needle": needle})
    return all_ok


def check_tex_includes(
    checks: list[dict[str, Any]],
    tex: str,
    report_dir: str | Path,
) -> bool:
    """Every ``\\includegraphics{...}`` target must exist relative to the report."""
    report = Path(report_dir)
    targets = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    all_ok = True
    if not targets:
        all_ok &= check(checks, "tex.includes_any_figure", False, "no \\includegraphics found")
    for target in targets:
        path = report / target
        all_ok &= check(
            checks,
            f"tex.includegraphics_exists:{target}",
            path.exists() and path.stat().st_size > 500,
            {"path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0},
        )
    return all_ok


def check_tex_no_unresolved_placeholders(
    checks: list[dict[str, Any]],
    tex: str,
) -> bool:
    """Guard against obvious formatting accidents (``None``, ``nan``, ``{{``)."""
    # Note: ``}}`` is legitimate in nested LaTeX groups and is NOT checked.
    bad_tokens = ["None", "nan", "NaN", "{{"]
    found = {token: tex.count(token) for token in bad_tokens if token in tex}
    return check(checks, "tex.no_unresolved_placeholders", not found, found)


def check_min_count(
    checks: list[dict[str, Any]],
    name: str,
    actual: int,
    minimum: int,
) -> bool:
    return check(checks, name, actual >= minimum, {"actual": actual, "minimum": minimum})


def finalize(checks: Sequence[Mapping[str, Any]], context: str) -> None:
    failed = [item for item in checks if not item.get("ok")]
    if failed:
        names = ", ".join(str(item.get("name")) for item in failed[:8])
        raise ReportingSelfCheckError(
            f"{context}: {len(failed)} self-check(s) failed: {names}"
        )


def summarize(checks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    failed = [item for item in checks if not item.get("ok")]
    return {
        "ok": not failed,
        "total": len(checks),
        "passed": len(checks) - len(failed),
        "failed": failed,
        "checks": list(checks),
    }


__all__ = [
    "ReportingSelfCheckError",
    "check",
    "check_file",
    "check_tex_contains",
    "check_tex_includes",
    "check_tex_no_unresolved_placeholders",
    "check_min_count",
    "finalize",
    "summarize",
]
