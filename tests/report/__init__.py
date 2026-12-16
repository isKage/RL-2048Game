"""Reporting and result-display scripts for the 2048 RL reproduction.

The package lives under ``tests/`` on purpose: plotting and result-display
code is deliberately kept out of the core ``src/`` package.

* :mod:`tests.report.plot_results` -- learning-curve figures (PDF + PNG);
* :mod:`tests.report.table_results` -- Table II reproduction + paper comparison
  + consistency check of ``reproduce.tex``;
* :mod:`tests.report.common` -- shared data model, validation and styling.
"""

from __future__ import annotations

__all__ = ["common", "plot_results", "table_results"]
