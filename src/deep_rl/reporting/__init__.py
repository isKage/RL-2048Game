"""Reporting / plotting / LaTeX-generation layer for the 2048 Deep RL extension.

This sub-package is intentionally kept apart from the model and training core:
it only *reads* training logs / checkpoints / the frozen 2014 baseline and
writes derived results under ``outputs/logs/deep-rl/report/``,
``outputs/figures/deep-rl/`` and ``outputs/reports/{deep-rl,full}/``.

Modules
-------
paths          fixed paths, method registry, shared series styling
formatting     LaTeX-safe number formatting (``\\,`` thousands separators)
stats          Wilson / bootstrap helpers re-used from ``src.deep_rl.metrics``
baseline       read-only loader + validator/cross-checker for the 2014 baseline
new_methods    loader/validator/auditor for the two new-method log sets
plots          standalone and five-series merged figures
tables         LaTeX table builders (all numbers generated from data)
latex          Tectonic compile + figure-copy helpers
selfcheck      report self-checks (numbers present, figures included, PDFs exist)
report_deep    ``outputs/reports/deep-rl/deep_rl.tex`` builder + pipeline
report_compare ``outputs/reports/full/deep_rl_comparison.tex`` builder + pipeline
selftest       synthetic end-to-end self-test in a temporary directory
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "1.0.0"
