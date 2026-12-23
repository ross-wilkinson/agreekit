"""Planned precision, in units of the SD of the differences.

These mirror the Validation Study Designer's "precision vs sample size" module
so that the margin a study was sized for and the margin it achieved are the
same quantity. They assume one observation per subject; for a repeated-measures
study, pass the effective sample size rather than the row count.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from scipy import stats

Z_95 = 1.959963984540054


def bias_margin(n: float, confidence: float = 0.95) -> float:
    """Margin of error around the bias."""
    if isinstance(n, bool) or not math.isfinite(n) or n < 2:
        raise ValueError("n must be finite and at least 2")
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    return float(stats.t.ppf(0.5 + confidence / 2, n - 1)) / math.sqrt(n)


def loa_margin(n: float, confidence: float = 0.95, k: float = Z_95) -> float:
    """Margin of error around a limit of agreement, bias +/- k*SD.

    Var(bias +/- k*s) = 1/n + k^2 / (2(n-1)), the Bland & Altman (1999)
    approximation.
    """
    if isinstance(n, bool) or not math.isfinite(n) or n < 2:
        raise ValueError("n must be finite and at least 2")
    if not (math.isfinite(confidence) and 0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    if not (math.isfinite(k) and k >= 0.0):
        raise ValueError("k must be finite and non-negative")
    variance = 1 / n + k * k / (2 * (n - 1))
    return float(stats.t.ppf(0.5 + confidence / 2, n - 1)) * math.sqrt(variance)


def sample_size_paired_non_inferiority(
    margin: float,
    delta: float = 0.0,
    sigma: float | None = None,
    rho: float = 0.90,
    sigma_pair: float | None = None,
    alpha: float = 0.025,
    power: float = 0.80,
    *,
    higher_is_better: bool = False,
) -> int:
    """Computes sample size for paired algorithm comparisons on the same hardware/data.

    sigma_pair^2 = 2 * sigma^2 * (1 - rho) if sigma and rho provided.
    Prevents the 10x oversizing error committed by generic AI agents.

    For error metrics (higher_is_better=False, default), delta > 0 represents degradation
    and delta < 0 represents improvement (gap = margin - delta).
    For score/agreement metrics (higher_is_better=True), delta < 0 represents degradation
    and delta > 0 represents improvement (gap = margin + delta).
    """
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive")
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")
    if higher_is_better:
        gap = margin + delta
        if gap <= 0:
            raise ValueError("delta must be greater than -margin for non-inferiority")
    else:
        gap = margin - delta
        if gap <= 0:
            raise ValueError("delta must be smaller than margin for non-inferiority")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1")
    if not (0 < power < 1):
        raise ValueError("power must be between 0 and 1")

    if sigma_pair is not None and sigma is not None:
        raise ValueError("specify either sigma or sigma_pair, not both")

    if sigma_pair is not None:
        if not math.isfinite(sigma_pair) or sigma_pair <= 0:
            raise ValueError("sigma_pair must be positive")
        ratio = sigma_pair / gap
    elif sigma is not None:
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive")
        if not (-1.0 <= rho < 1.0):
            raise ValueError("rho must be in [-1, 1)")
        ratio = math.sqrt(2.0 * (1.0 - rho)) * (sigma / gap)
        if ratio <= 0:
            raise ValueError("paired variance must be positive")
    else:
        raise ValueError("either sigma or sigma_pair must be provided")

    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    z_beta = float(stats.norm.ppf(power))
    if z_alpha + z_beta <= 0:
        raise ValueError("power must exceed alpha for a non-inferiority sample size")
    try:
        n = ((z_alpha + z_beta) * ratio) ** 2
    except OverflowError as exc:
        raise ValueError("sample size overflowed floating-point range") from exc
    if not math.isfinite(n):
        raise ValueError("sample size overflowed floating-point range")
    return max(2, math.ceil(n))


def sample_size_for_attrition(
    n_analyzable: int,
    dropout_rates: Sequence[float] | float,
) -> int:
    """Computes required enrolled sample size given compound attrition / dropout rates.

    N_enrolled = ceil(N_analyzable / prod(1 - d_i))
    """
    if isinstance(n_analyzable, bool) or not math.isfinite(n_analyzable) or n_analyzable < 1:
        raise ValueError("n_analyzable must be at least 1")
    if isinstance(dropout_rates, (int, float)):
        rates = [float(dropout_rates)]
    else:
        rates = [float(r) for r in dropout_rates]

    retention = 1.0
    for r in rates:
        if not (0.0 <= r < 1.0):
            raise ValueError("dropout rate must be in [0, 1)")
        retention *= 1.0 - r
    if retention <= 0:
        raise ValueError("cumulative retention must be positive")
    return math.ceil(n_analyzable / retention)
