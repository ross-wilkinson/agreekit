"""Aggressor testing and zero-event rare event bounds.

Aggressor / negative testing evaluates algorithm robustness against non-target
noise, motion artifacts, or negative cohort data. When zero false alarms are
observed across N opportunities, the naive sample proportion (0/N = 0%) understates
regulatory risk.

This module provides:
  - Exact one-sided Clopper-Pearson binomial upper bounds (and Rule of Three).
  - Upstream gating yield and suppression efficiency metrics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class AggressorResult:
    n_total: int
    """Total challenge opportunities / windows evaluated."""
    n_gated: int
    """Windows that passed upstream gating (e.g. SQI, motion classifier)."""
    n_suppressed: int
    """Windows filtered out / suppressed upstream by gating (n_total - n_gated)."""
    n_false_alarms: int
    """False alarms triggered on gated windows."""
    gating_yield: float
    """Proportion of challenge windows passing gating: n_gated / n_total."""
    suppression_efficiency: float
    """Proportion of noise suppressed upstream: n_suppressed / n_total."""
    false_alarm_rate: float
    """False alarm rate on gated windows: n_false_alarms / n_gated, or NaN when n_gated == 0."""
    total_false_alarm_rate: float
    upper_bound: float
    """One-sided Clopper-Pearson upper confidence limit on gated false alarm probability."""
    confidence: float
    """Confidence level for the upper bound."""
    total_upper_bound: float = 0.0
    """One-sided Clopper-Pearson upper limit on total false alarm probability per challenge window."""


def zero_event_bound(
    n: int,
    confidence: float = 0.95,
    method: str = "exact",
) -> float:
    """One-sided binomial upper bound on event probability when 0 events observed in n trials.

    Methods:
      - 'exact': Clopper-Pearson bound: 1 - (1 - confidence)**(1 / n).
      - 'rule_of_three': Analytic approximation: -log(1 - confidence) / n.
                         For confidence=0.95, -ln(0.05)/n ~= 2.9957 / n ~= 3 / n.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1")

    if method == "exact":
        return float(-math.expm1(math.log1p(-confidence) / n))
    elif method == "rule_of_three":
        return min(1.0, float(-math.log1p(-confidence) / n))
    else:
        raise ValueError('method must be "exact" or "rule_of_three"')


def clopper_pearson_upper(
    k: int,
    n: int,
    confidence: float = 0.95,
) -> float:
    """One-sided exact Clopper-Pearson upper confidence limit for binomial proportion.

    For k = 0, equals 1 - (1 - confidence)**(1 / n).
    For k = n, equals 1.0.
    For 0 < k < n, evaluates scipy.stats.beta.ppf(confidence, k + 1, n - k).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not (0 <= k <= n):
        raise ValueError("k must satisfy 0 <= k <= n")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1")

    if k == 0:
        return float(-math.expm1(math.log1p(-confidence) / n))
    if k == n:
        return 1.0
    return float(stats.beta.ppf(confidence, k + 1, n - k))


def aggressor_metrics(
    n_total: int,
    n_false_alarms: int = 0,
    *,
    n_gated: int | None = None,
    n_suppressed: int | None = None,
    confidence: float = 0.95,
) -> AggressorResult:
    """Computes yield, suppression efficiency, and false alarm upper bounds.

    Parameters:
      n_total: Total challenge opportunities / epochs.
      n_false_alarms: Number of false alarms observed.
      n_gated: Windows passed by upstream gating. Defaults to n_total - n_suppressed.
      n_suppressed: Windows rejected by upstream gating. Defaults to n_total - n_gated.
      confidence: Confidence level for Clopper-Pearson upper bound.
    """
    if n_total < 1:
        raise ValueError("n_total must be at least 1")
    if n_false_alarms < 0:
        raise ValueError("n_false_alarms cannot be negative")

    if n_gated is None and n_suppressed is None:
        n_gated = n_total
        n_suppressed = 0
    elif n_gated is not None and n_suppressed is None:
        if not (0 <= n_gated <= n_total):
            raise ValueError("n_gated must be between 0 and n_total")
        n_suppressed = n_total - n_gated
    elif n_suppressed is not None and n_gated is None:
        if not (0 <= n_suppressed <= n_total):
            raise ValueError("n_suppressed must be between 0 and n_total")
        n_gated = n_total - n_suppressed
    else:
        assert n_gated is not None and n_suppressed is not None
        if not (0 <= n_gated <= n_total) or not (0 <= n_suppressed <= n_total):
            raise ValueError("n_gated and n_suppressed must be between 0 and n_total")
        if n_gated + n_suppressed != n_total:
            raise ValueError("n_gated + n_suppressed must equal n_total")

    if n_false_alarms > n_gated:
        raise ValueError("n_false_alarms cannot exceed n_gated")

    gating_yield = float(n_gated) / n_total
    suppression_efficiency = float(n_suppressed) / n_total
    false_alarm_rate = float(n_false_alarms) / n_gated if n_gated > 0 else float("nan")
    total_false_alarm_rate = float(n_false_alarms) / n_total

    # Upper bound evaluated on gated opportunities (if n_gated > 0)
    if n_gated > 0:
        upper_bound = clopper_pearson_upper(n_false_alarms, n_gated, confidence)
    else:
        upper_bound = 1.0
    total_upper_bound = clopper_pearson_upper(n_false_alarms, n_total, confidence)

    return AggressorResult(
        n_total=n_total,
        n_gated=n_gated,
        n_suppressed=n_suppressed,
        n_false_alarms=n_false_alarms,
        gating_yield=gating_yield,
        suppression_efficiency=suppression_efficiency,
        false_alarm_rate=false_alarm_rate,
        total_false_alarm_rate=total_false_alarm_rate,
        upper_bound=upper_bound,
        confidence=confidence,
        total_upper_bound=total_upper_bound,
    )


def _has_missing_bool_flag(arr: np.ndarray) -> bool:
    if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
        return True
    if arr.dtype == object:
        for v in arr:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return True
            try:
                if bool(v) not in (True, False):
                    return True
            except TypeError:
                return True
    return False


def evaluate_aggressor(
    passed_gate: Sequence[bool] | np.ndarray,
    false_alarm: Sequence[bool] | np.ndarray,
    *,
    confidence: float = 0.95,
) -> AggressorResult:
    """Evaluates aggressor stream metrics from boolean condition masks."""
    gate_raw = np.asarray(passed_gate).ravel()
    alarm_raw = np.asarray(false_alarm).ravel()
    if _has_missing_bool_flag(gate_raw) or _has_missing_bool_flag(alarm_raw):
        raise ValueError("passed_gate and false_alarm cannot contain missing values")
    gate_arr = gate_raw.astype(bool)
    alarm_arr = alarm_raw.astype(bool)

    if gate_arr.size != alarm_arr.size:
        raise ValueError("passed_gate and false_alarm must have the same length")
    if gate_arr.size == 0:
        raise ValueError("at least one observation is required")

    n_total = int(gate_arr.size)
    n_gated = int(np.sum(gate_arr))
    n_suppressed = n_total - n_gated
    n_false_alarms = int(np.sum(gate_arr & alarm_arr))

    return aggressor_metrics(
        n_total=n_total,
        n_false_alarms=n_false_alarms,
        n_gated=n_gated,
        n_suppressed=n_suppressed,
        confidence=confidence,
    )
