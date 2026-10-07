"""Bland-Altman agreement: bias and limits of agreement, with intervals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .bootstrap import cluster_bootstrap
from .design import Z_95
from .variance import VarianceComponents, codes_for, variance_components

Interval = tuple[float, float]


@dataclass(frozen=True)
class BlandAltman:
    components: VarianceComponents
    k: float
    confidence: float
    bias: float
    bias_ci: Interval
    sd: float
    """SD of a single difference: sqrt(between + within variance)."""
    loa_lower: float
    loa_upper: float
    loa_lower_ci: Interval
    loa_upper_ci: Interval
    loa_ci_method: str
    """"exact" (non-central t) or "cluster bootstrap"."""


def _loa_point(diff: np.ndarray, codes: np.ndarray, k: float) -> dict[str, float]:
    vc = variance_components(diff, codes)
    sd = math.sqrt(vc.var_total)
    return {"loa_lower": vc.mean - k * sd, "loa_upper": vc.mean + k * sd}


def exact_loa_ci(bias: float, sd: float, n: int, k: float, confidence: float) -> tuple[Interval, Interval]:
    """Exact intervals for each limit of agreement (Carkeet 2015).

    sqrt(n) * (bias_hat - limit) / s follows a non-central t with n-1 degrees
    of freedom and non-centrality -/+ k*sqrt(n), which inverts to an interval
    that is asymmetric about the estimated limit: wider on the outside.
    """
    tail = (1 - confidence) / 2
    t_near, t_far = stats.nct.ppf([tail, 1 - tail], n - 1, k * math.sqrt(n)) / math.sqrt(n)
    upper = (bias + sd * t_near, bias + sd * t_far)
    lower = (bias - sd * t_far, bias - sd * t_near)
    return lower, upper


def bland_altman(
    diff,
    subject=None,
    *,
    k: float = Z_95,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = None,
) -> BlandAltman:
    """Bias and limits of agreement for paired differences (device - reference).

    With one observation per subject this is the classical analysis, with exact
    intervals on the limits. With repeated observations the SD combines
    between- and within-subject variance (Bland & Altman 2007), the interval on
    the bias accounts for clustering, and the intervals on the limits come from
    resampling subjects.
    """
    diff = np.asarray(diff, dtype=float)
    if np.isnan(diff).any():
        raise ValueError("diff contains missing values; drop them before calling")
    codes = codes_for(subject, diff.size)
    vc = variance_components(diff, codes)
    if vc.n_subjects < 2:
        raise ValueError("at least two subjects are needed")

    sd = math.sqrt(vc.var_total)
    t_crit = float(stats.t.ppf(0.5 + confidence / 2, vc.n_subjects - 1))
    half = t_crit * math.sqrt(vc.var_mean)
    lower, upper = vc.mean - k * sd, vc.mean + k * sd

    if vc.n_obs == vc.n_subjects:
        lower_ci, upper_ci = exact_loa_ci(vc.mean, sd, vc.n_subjects, k, confidence)
        method = "exact"
    else:
        boot = cluster_bootstrap(
            diff, codes, lambda d, c: _loa_point(d, c, k),
            n_boot=n_boot, confidence=confidence, seed=seed,
        )
        lower_ci, upper_ci = boot["loa_lower"], boot["loa_upper"]
        method = "cluster bootstrap"

    return BlandAltman(
        components=vc, k=k, confidence=confidence,
        bias=vc.mean, bias_ci=(vc.mean - half, vc.mean + half), sd=sd,
        loa_lower=lower, loa_upper=upper,
        loa_lower_ci=lower_ci, loa_upper_ci=upper_ci, loa_ci_method=method,
    )


@dataclass(frozen=True)
class Equivalence:
    margin: float
    alpha: float
    bias: float
    ci: Interval
    """The 1 - 2*alpha interval on the bias that the test is equivalent to."""
    p_value: float
    equivalent: bool


def tost(diff, margin: float, subject=None, *, alpha: float = 0.05) -> Equivalence:
    """Two one-sided tests that the bias lies within +/- margin.

    Uses the clustering-aware standard error of the bias, so repeated samples
    from the same subject do not inflate the evidence.
    """
    if not margin > 0:
        raise ValueError("margin must be positive")
    diff = np.asarray(diff, dtype=float)
    vc = variance_components(diff, codes_for(subject, diff.size))
    se, df = math.sqrt(vc.var_mean), vc.n_subjects - 1
    p_lower = float(stats.t.sf((vc.mean + margin) / se, df))
    p_upper = float(stats.t.cdf((vc.mean - margin) / se, df))
    p_value = max(p_lower, p_upper)
    half = float(stats.t.ppf(1 - alpha, df)) * se
    return Equivalence(margin, alpha, vc.mean, (vc.mean - half, vc.mean + half), p_value, p_value < alpha)
