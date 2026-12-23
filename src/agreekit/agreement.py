"""Bland-Altman agreement: bias and limits of agreement, with intervals."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .bootstrap import cluster_bootstrap
from .design import Z_95
from .variance import VarianceComponents, codes_for, variance_components

Interval = tuple[float, float]
_HEAVY_TAIL_MIN_N = 20
_HEAVY_TAIL_EXCESS_KURTOSIS = 3.0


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


def exact_loa_ci(
    bias: float, sd: float, n: int, k: float, confidence: float
) -> tuple[Interval, Interval]:
    """Exact intervals for each limit of agreement (Carkeet 2015).

    sqrt(n) * (bias_hat - limit) / s follows a non-central t with n-1 degrees
    of freedom and non-centrality -/+ k*sqrt(n), which inverts to an interval
    that is asymmetric about the estimated limit: wider on the outside.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be at least 2")
    if not math.isfinite(bias):
        raise ValueError("bias must be finite")
    if not (math.isfinite(sd) and sd >= 0):
        raise ValueError("sd must be finite and non-negative")
    if not (math.isfinite(k) and k >= 0):
        raise ValueError("k must be finite and non-negative")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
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
    if diff.ndim != 1:
        raise ValueError("diff must be 1-dimensional")
    if diff.size == 0:
        raise ValueError("diff cannot be empty")
    if np.isnan(diff).any():
        raise ValueError("diff contains missing values; drop them before calling")
    if np.isinf(diff).any():
        raise ValueError("diff contains non-finite values; drop them before calling")
    if not (math.isfinite(k) and k >= 0):
        raise ValueError("k must be finite and non-negative")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    codes = codes_for(subject, diff.size)
    vc = variance_components(diff, codes)
    if vc.n_subjects < 2:
        raise ValueError("at least two subjects are needed")
    if vc.n_obs > vc.n_subjects and n_boot < 1:
        raise ValueError("n_boot must be at least 1")

    if diff.size >= _HEAVY_TAIL_MIN_N and float(np.ptp(diff)) > 0.0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            excess_kurtosis = float(stats.kurtosis(diff, fisher=True, bias=False))
        if math.isfinite(excess_kurtosis) and excess_kurtosis > _HEAVY_TAIL_EXCESS_KURTOSIS:
            warnings.warn(
                f"Excess kurtosis is {excess_kurtosis:.2f} "
                f"(> {_HEAVY_TAIL_EXCESS_KURTOSIS:.1f}, n = {diff.size}). Normal +/- {k:.2f} SD "
                "limits of agreement can severely miscalibrate heavy-tailed or artifact-prone "
                "data (e.g., PhysioNet BIDMC: nu = 1.46, Delta ELPD = +1,069). Consider "
                "agreekit[bayes] (fit_bayesian_bland_altman(..., family='student_t')) or "
                "non-parametric quantile LoA.",
                UserWarning,
                stacklevel=2,
            )

    sd = math.sqrt(vc.var_total)
    t_crit = float(stats.t.ppf(0.5 + confidence / 2, vc.n_subjects - 1))
    half = t_crit * math.sqrt(vc.var_mean)
    lower, upper = vc.mean - k * sd, vc.mean + k * sd

    if vc.n_obs == vc.n_subjects:
        lower_ci, upper_ci = exact_loa_ci(vc.mean, sd, vc.n_subjects, k, confidence)
        method = "exact"
    else:
        boot = cluster_bootstrap(
            diff,
            codes,
            lambda d, c: _loa_point(d, c, k),
            n_boot=n_boot,
            confidence=confidence,
            seed=seed,
        )
        lower_ci, upper_ci = boot["loa_lower"], boot["loa_upper"]
        method = "cluster bootstrap"

    return BlandAltman(
        components=vc,
        k=k,
        confidence=confidence,
        bias=vc.mean,
        bias_ci=(vc.mean - half, vc.mean + half),
        sd=sd,
        loa_lower=lower,
        loa_upper=upper,
        loa_lower_ci=lower_ci,
        loa_upper_ci=upper_ci,
        loa_ci_method=method,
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
    if not (math.isfinite(margin) and margin > 0):
        raise ValueError("margin must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")
    diff = np.asarray(diff, dtype=float)
    if diff.ndim != 1:
        raise ValueError("diff must be 1-dimensional")
    if diff.size == 0:
        raise ValueError("diff cannot be empty")
    if np.isnan(diff).any():
        raise ValueError("diff contains missing values; drop them before calling")
    if np.isinf(diff).any():
        raise ValueError("diff contains non-finite values; drop them before calling")
    vc = variance_components(diff, codes_for(subject, diff.size))
    if vc.n_subjects < 2:
        raise ValueError("at least two subjects are needed")
    se, df = math.sqrt(vc.var_mean), vc.n_subjects - 1
    if se == 0.0:
        p_lower = 0.0 if vc.mean > -margin else (0.5 if vc.mean == -margin else 1.0)
        p_upper = 0.0 if vc.mean < margin else (0.5 if vc.mean == margin else 1.0)
        p_value = max(p_lower, p_upper)
        return Equivalence(margin, alpha, vc.mean, (vc.mean, vc.mean), p_value, p_value < alpha)
    p_lower = float(stats.t.sf((vc.mean + margin) / se, df))
    p_upper = float(stats.t.cdf((vc.mean - margin) / se, df))
    p_value = max(p_lower, p_upper)
    half = float(stats.t.ppf(1 - alpha, df)) * se
    return Equivalence(
        margin, alpha, vc.mean, (vc.mean - half, vc.mean + half), p_value, p_value < alpha
    )


def bayesian_assurance(
    diff,
    margin: float,
    subject=None,
    prior_mean: float = 0.0,
    prior_variance: float = 1e6,
    *,
    alternative: str = "greater",
) -> float:
    """Calculates posterior probability that new device is non-inferior: P(theta > -margin | Data).

    Accounts for subject clustering in the standard error of the mean difference.
    Under a conjugate Normal prior on theta ~ N(prior_mean, prior_variance) and
    marginal Student-t likelihood with degrees of freedom df = n_subjects - 1.
    """
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive")
    if not math.isfinite(prior_mean):
        raise ValueError("prior_mean must be finite")
    if math.isnan(prior_variance) or prior_variance <= 0:
        raise ValueError("prior_variance must be positive")
    if alternative not in ("greater", "less"):
        raise ValueError('alternative must be "greater" or "less"')

    diff = np.asarray(diff, dtype=float).ravel()
    if diff.size == 0:
        raise ValueError("diff cannot be empty")
    if np.isnan(diff).any():
        raise ValueError("diff contains missing values; drop them before calling")
    if np.isinf(diff).any():
        raise ValueError("diff contains non-finite values; drop them before calling")

    if subject is not None and np.asarray(subject).size != diff.size:
        raise ValueError("subject must have the same length as diff")

    codes = codes_for(subject, diff.size)
    vc = variance_components(diff, codes)
    if vc.n_subjects < 2:
        raise ValueError("at least two subjects are needed")

    y_bar = vc.mean
    var_mean = vc.var_mean
    df = vc.n_subjects - 1

    if var_mean == 0:
        if alternative == "greater":
            return 1.0 if y_bar > -margin else 0.0
        else:
            return 1.0 if y_bar < margin else 0.0

    tau_0 = 1.0 / prior_variance if not math.isinf(prior_variance) else 0.0
    tau_data = 1.0 / var_mean
    tau_post = tau_0 + tau_data
    var_post = 1.0 / tau_post
    mu_post = var_post * (tau_0 * prior_mean + tau_data * y_bar)
    se_post = math.sqrt(var_post)

    if alternative == "greater":
        t_stat = (-margin - mu_post) / se_post
        prob = float(stats.t.sf(t_stat, df))
    else:
        t_stat = (margin - mu_post) / se_post
        prob = float(stats.t.cdf(t_stat, df))

    return min(1.0, max(0.0, prob))


def predecessor_power_prior(
    predecessor_diff: np.ndarray,
    n_current_subjects: int,
    *,
    alpha_0: float = 0.5,
    hardware_modified: bool = False,
    subject=None,
) -> tuple[float, float]:
    """Computes FDA-compliant (prior_mean, prior_variance) with power-prior discount.

    Enforces Guardrail 1 & ADR-005 / ADR-006:
    1. If hardware_modified is True (optical stack, geometry, mass shift):
       Forces alpha_0 = 0 (uninformative prior), preventing prior masking of degradation.
    2. FDA Sample Size Cap: Borrowed effective sample size cannot exceed current trial size:
       effective_borrowed = min(alpha_0 * n_predecessor, n_current_subjects).
    """
    if isinstance(n_current_subjects, bool) or not math.isfinite(n_current_subjects) or n_current_subjects < 1:
        raise ValueError("n_current_subjects must be at least 1")
    if not (0.0 <= alpha_0 <= 1.0):
        raise ValueError("alpha_0 must be in [0, 1]")

    if hardware_modified or alpha_0 == 0.0:
        return 0.0, 1e6

    diff = np.asarray(predecessor_diff, dtype=float).ravel()
    if diff.size == 0:
        raise ValueError("predecessor_diff cannot be empty")
    if np.isnan(diff).any():
        raise ValueError("predecessor_diff contains missing values")
    if np.isinf(diff).any():
        raise ValueError("predecessor_diff contains non-finite values")
    if subject is not None and np.asarray(subject).size != diff.size:
        raise ValueError("subject must have the same length as predecessor_diff")

    codes = codes_for(subject, diff.size)
    vc = variance_components(diff, codes)
    if vc.n_subjects < 1:
        raise ValueError("at least one predecessor subject is needed")

    effective_borrowed = min(alpha_0 * vc.n_subjects, float(n_current_subjects))
    if effective_borrowed <= 0.0 or not (vc.var_mean > 0.0):
        return float(vc.mean), 1e6

    prior_variance = float(vc.var_mean * (vc.n_subjects / effective_borrowed))
    return float(vc.mean), prior_variance
