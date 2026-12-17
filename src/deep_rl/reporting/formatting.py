"""Number / LaTeX formatting helpers for the Deep RL reports.

All report numbers pass through these functions so that the LaTeX tables and
the prose use exactly the same rounding and thousands separators as the
machine-readable CSVs.  Thousands separators in math mode use ``\\,`` (no
``siunitx`` dependency).
"""

from __future__ import annotations

from typing import Any

#: Rounding used by the 2014 reproduction report (Table II): 4 decimals for
#: rates, 1 decimal for scores / CPU times, 1 decimal for CI half-widths.
DEFAULT_DECIMALS: dict[str, int] = {"rate": 4, "score": 1, "cpu": 1, "seconds": 1}


def tex_escape(text: Any) -> str:
    """Escape plain text for LaTeX (do not pass paths through this)."""
    if text is None:
        return ""
    value = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\^{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def path_cmd(relative: str) -> str:
    """Format a relative POSIX path for the report (``\\path{...}``)."""
    return r"\path{" + str(relative).replace("\\", "/") + "}"


def _group_int(digits: str, sep: str) -> str:
    if len(digits) <= 3:
        return digits
    chunks: list[str] = []
    while digits:
        chunks.append(digits[-3:])
        digits = digits[:-3]
    return sep.join(reversed(chunks))


def _format_abs(value: float, decimals: int, *, math: bool) -> str:
    text = f"{abs(float(value)):.{decimals}f}"
    int_part, _, frac_part = text.partition(".")
    sep = r"\," if math else ","
    out = _group_int(int_part, sep)
    if decimals > 0:
        out += "." + frac_part
    return out


def num_math(value: float, kind: str = "rate", decimals: int | None = None) -> str:
    """Return an unsigned number formatted inside math mode (no ``$``)."""
    if value is None:
        return r"\text{--}"
    nd = DEFAULT_DECIMALS[kind] if decimals is None else int(decimals)
    sign = "-" if float(value) < 0 else ""
    return sign + _format_abs(float(value), nd, math=True)


def num_plain(value: float, kind: str = "rate", decimals: int | None = None) -> str:
    """Return an unsigned number formatted for plain text / CSV-style prose."""
    if value is None:
        return "--"
    nd = DEFAULT_DECIMALS[kind] if decimals is None else int(decimals)
    sign = "-" if float(value) < 0 else ""
    return sign + _format_abs(float(value), nd, math=False)


def math_num(value: float, kind: str = "rate", decimals: int | None = None) -> str:
    """``$...$`` wrapper around :func:`num_math`."""
    return "$" + num_math(value, kind, decimals) + "$"


def signed_math(value: float, kind: str = "rate", decimals: int | None = None) -> str:
    """Signed difference formatted as ``$+0.0123$`` / ``$-1\\,234.5$``."""
    nd = DEFAULT_DECIMALS[kind] if decimals is None else int(decimals)
    sign = "+" if float(value) >= 0 else "-"
    return "$" + sign + _format_abs(float(value), nd, math=True) + "$"


def int_plain(value: int | float) -> str:
    return f"{int(round(float(value))):,}"


def int_math(value: int | float) -> str:
    """Thousands-grouped integer for LaTeX text mode (``500\\,000``)."""
    return _group_int(str(abs(int(round(float(value))))), r"\,")


def pct_math(value: float, decimals: int = 1) -> str:
    """Format a proportion (0..1) as a percentage in math mode."""
    return f"${100.0 * float(value):.{decimals}f}\\%$"


def ratio_plain(value: float, decimals: int = 1) -> str:
    return f"{float(value):.{decimals}f}"


# ---------------------------------------------------------------------------
# Table cells
# ---------------------------------------------------------------------------
def baseline_pm_cell(mean: float, half: float, kind: str) -> str:
    """``$mean \\pm half$`` exactly in the 2014 reproduction report style."""
    return (
        "$"
        + num_math(mean, kind)
        + r" \pm "
        + num_math(half, kind)
        + "$"
    )


def baseline_plain_pm(mean: float, half: float, kind: str) -> str:
    """``0.4757 +/- 0.0065`` — the raw format of summary.json['table']['rows']."""
    nd = DEFAULT_DECIMALS[kind]
    # summary.json['table']['rows'] has no thousands separators.
    return f"{float(mean):.{nd}f} +/- {float(half):.{nd}f}"


def new_ci_cell(mean: float, low: float, high: float, kind: str) -> str:
    """``$mean\\ [low,\\ high]$``: point estimate with its 95% CI."""
    return (
        "$"
        + num_math(mean, kind)
        + r"\ ["
        + num_math(low, kind)
        + r",\ "
        + num_math(high, kind)
        + r"]$"
    )


def new_ci_plain(mean: float, low: float, high: float, kind: str) -> str:
    return (
        f"{num_plain(mean, kind)} [{num_plain(low, kind)}, {num_plain(high, kind)}]"
    )


def ci_half_width(low: float, high: float) -> float:
    return (float(high) - float(low)) / 2.0


def short_hash(digest: str | None, length: int = 12) -> str:
    if not digest:
        return "--"
    return str(digest)[:length]


# ---------------------------------------------------------------------------
# Config values
# ---------------------------------------------------------------------------
def format_cfg_value(value: Any) -> str:
    """Format a YAML config value for LaTeX text mode (tables / prose)."""
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return int_math(value)
    if isinstance(value, float):
        if value != value:
            return "--"
        if value == 0.0:
            return "0"
        if abs(value) < 1e-4:
            exponent = int(f"{value:e}".split("e")[1])
            mantissa = value / (10.0 ** exponent)
            mant = f"{mantissa:.3g}"
            if mant == "1":
                return f"$10^{{{exponent}}}$"
            return f"${mant}\\times10^{{{exponent}}}$"
        text = f"{value:.10g}"
        if "e" in text or "E" in text:
            return f"${value:.4g}$"
        return text
    if isinstance(value, (list, tuple)):
        return " / ".join(format_cfg_value(item) for item in value)
    if isinstance(value, dict):
        return tex_escape(str(value))
    return tex_escape(value)


def format_cpu_value(seconds: float | None) -> str:
    """Wall / CPU seconds for tables: ``$1\\,234.5$`` or ``--``."""
    if seconds is None:
        return "--"
    return "$" + num_math(float(seconds), "cpu") + "$"


def format_seconds_plain(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    return num_plain(float(seconds), "cpu")


__all__ = [
    "DEFAULT_DECIMALS",
    "tex_escape",
    "path_cmd",
    "num_math",
    "num_plain",
    "math_num",
    "signed_math",
    "int_plain",
    "int_math",
    "pct_math",
    "ratio_plain",
    "baseline_pm_cell",
    "baseline_plain_pm",
    "new_ci_cell",
    "new_ci_plain",
    "ci_half_width",
    "short_hash",
    "format_cfg_value",
    "format_cpu_value",
    "format_seconds_plain",
]
