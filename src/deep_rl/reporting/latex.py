"""LaTeX rendering helpers: write ``.tex``, copy figure PDFs, compile with Tectonic."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deep_rl.reporting.io_utils import ensure_dir, write_text  # noqa: E402


class LatexCompileError(RuntimeError):
    """Raised when ``tectonic`` fails or produces no usable PDF."""


def write_tex(tex_path: str | Path, text: str) -> Path:
    return write_text(tex_path, text)


def compile_tex(
    tex_path: str | Path,
    *,
    tectonic: str = "tectonic",
    timeout: float = 600.0,
    keep_logs: bool = True,
    min_pdf_bytes: int = 5_000,
) -> dict:
    """Compile a ``.tex`` file with Tectonic (XeTeX) in its own directory.

    Returns a small manifest dict (command, duration, PDF path/size, stdout tail).
    Raises :class:`LatexCompileError` with the captured output tail on failure.
    """
    tex = Path(tex_path).resolve()
    if not tex.exists():
        raise LatexCompileError(f"TeX file not found: {tex}")
    exe = shutil.which(tectonic)
    if exe is None:
        raise LatexCompileError(
            "tectonic executable not found in PATH; cannot compile the PDF report"
        )
    cmd = [exe, "-X", "compile", tex.name]
    if keep_logs:
        cmd.append("--keep-logs")
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(tex.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise LatexCompileError(
            f"tectonic timed out after {timeout:.0f}s compiling {tex.name}"
        ) from exc
    elapsed = time.perf_counter() - started
    stdout_tail = (proc.stdout or "")[-4000:]
    stderr_tail = (proc.stderr or "")[-4000:]
    pdf_path = tex.with_suffix(".pdf")
    ok = proc.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size >= min_pdf_bytes
    result = {
        "command": " ".join(cmd),
        "cwd": str(tex.parent),
        "returncode": int(proc.returncode),
        "elapsed_seconds": round(elapsed, 2),
        "pdf": str(pdf_path),
        "pdf_exists": pdf_path.exists(),
        "pdf_size_bytes": pdf_path.stat().st_size if pdf_path.exists() else 0,
        "ok": bool(ok),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }
    if not ok:
        detail = stderr_tail.strip() or stdout_tail.strip() or "(no tectonic output)"
        raise LatexCompileError(
            f"tectonic failed to compile {tex.name} (returncode={proc.returncode}, "
            f"pdf_exists={pdf_path.exists()})\n--- tectonic output tail ---\n{detail}"
        )
    return result


def copy_figure_pdfs(
    figures: Sequence[Path],
    report_dir: str | Path,
    *,
    subdir: str = "figures",
) -> list[Path]:
    """Copy the used figure PDFs next to the report (``figures/<name>.pdf``)."""
    target_dir = ensure_dir(Path(report_dir) / subdir)
    copied: list[Path] = []
    for source in figures:
        src = Path(source)
        if not src.exists():
            raise FileNotFoundError(f"figure to embed is missing: {src}")
        target = target_dir / src.name
        if target.resolve() != src.resolve():
            shutil.copy2(src, target)
        copied.append(target)
    return copied


def relative_figure_path(figure_name: str, *, subdir: str = "figures") -> str:
    """POSIX relative path as embedded in the .tex file (``figures/xxx.pdf``)."""
    return f"{subdir}/{figure_name}"


__all__ = [
    "LatexCompileError",
    "write_tex",
    "compile_tex",
    "copy_figure_pdfs",
    "relative_figure_path",
]
