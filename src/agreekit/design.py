"""Planned precision, in units of the SD of the differences.

These mirror the Validation Study Designer's "precision vs sample size" module
so that the margin a study was sized for and the margin it achieved are the
same quantity. They assume one observation per subject; for a repeated-measures
study, pass the effective sample size rather than the row count.
"""

from __future__ import annotations

import math

from scipy import stats

Z_95 = 1.959963984540054


def bias_margin(n: float, confidence: float = 0.95) -> float:
    """Margin of error around the bias."""
    if n < 2:
        return float("nan")
    return float(stats.t.ppf(0.5 + confidence / 2, n - 1)) / math.sqrt(n)


def loa_margin(n: float, confidence: float = 0.95, k: float = Z_95) -> float:
    """Margin of error around a limit of agreement, bias +/- k*SD.

    Var(bias +/- k*s) = 1/n + k^2 / (2(n-1)), the Bland & Altman (1999)
    approximation.
    """
    if n < 2:
        return float("nan")
    variance = 1 / n + k * k / (2 * (n - 1))
    return float(stats.t.ppf(0.5 + confidence / 2, n - 1)) * math.sqrt(variance)
