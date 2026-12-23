"""Variance components of the paired differences.

A validation study that takes several paired samples per subject has two
sources of spread in the differences: subjects differ from one another
(between), and a subject's own samples scatter (within). Treating the rows as
independent ignores the first, which is why row counts overstate how much a
repeated-measures study knows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VarianceComponents:
    n_subjects: int
    n_obs: int
    mean: float
    """Grand mean of all differences."""
    var_between: float
    """Between-subject variance, truncated at zero."""
    var_within: float
    """Within-subject variance. Zero when every subject has one observation."""
    var_mean: float
    """Variance of the grand mean, accounting for clustering."""

    @property
    def var_total(self) -> float:
        """Variance of a single difference from a randomly chosen subject."""
        return self.var_between + self.var_within

    @property
    def icc(self) -> float:
        """Share of the variance in differences that sits between subjects."""
        return self.var_between / self.var_total if self.var_total > 0 else float("nan")

    @property
    def n_effective(self) -> float:
        """Number of independent observations that would pin down the bias equally well."""
        return self.var_total / self.var_mean if self.var_mean > 0 else float("nan")


def codes_for(subject, n_obs: int) -> np.ndarray:
    """Integer subject codes 0..n-1. No subject column means every row is its own subject."""
    if subject is None:
        return np.arange(n_obs)
    arr = np.asarray(subject)
    if arr.ndim != 1 or arr.size != n_obs:
        raise ValueError("subject must have the same length as the data")
    if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
        raise ValueError("subject contains missing values; drop them before calling")
    if (
        np.issubdtype(arr.dtype, np.datetime64) or np.issubdtype(arr.dtype, np.timedelta64)
    ) and np.isnat(arr).any():
        raise ValueError("subject contains missing values; drop them before calling")
    if arr.dtype == object and any(
        v is None or (isinstance(v, float) and math.isnan(v)) for v in arr
    ):
        raise ValueError("subject contains missing values; drop them before calling")
    try:
        _, codes = np.unique(arr, return_inverse=True)
    except TypeError as exc:
        raise ValueError(
            "subject contains missing or unorderable values; drop or cast them before calling"
        ) from exc
    return codes


def variance_components(diff: np.ndarray, codes: np.ndarray) -> VarianceComponents:
    """One-way random-effects ANOVA of the differences on subject.

    Handles unequal numbers of observations per subject, following Bland &
    Altman (2007), section 3 ("true value varies"). `codes` must be integers
    0..n-1 with every code present.
    """
    diff = np.asarray(diff, dtype=float)
    codes = np.asarray(codes)
    if diff.ndim != 1:
        raise ValueError("diff must be 1-dimensional")
    if codes.ndim != 1:
        raise ValueError("codes must be 1-dimensional")
    n_obs = diff.size
    if n_obs == 0:
        raise ValueError("diff cannot be empty")
    if not np.all(np.isfinite(diff)):
        raise ValueError("diff contains missing or non-finite values; drop them before calling")
    if codes.size != n_obs:
        raise ValueError("codes must have the same length as diff")
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("codes must be integer subject codes 0..n-1")
    if int(codes.min()) < 0:
        raise ValueError("codes must be contiguous integers 0..n-1 with every code present")
    counts = np.bincount(codes)
    if np.any(counts == 0):
        raise ValueError("codes must be contiguous integers 0..n-1 with every code present")
    n_subjects = counts.size
    mean = float(diff.mean())

    if n_obs == n_subjects:
        # One observation per subject: within and between are not separable,
        # and the ordinary sample variance is the total.
        var_total = float(diff.var(ddof=1)) if n_obs > 1 else float("nan")
        return VarianceComponents(n_subjects, n_obs, mean, var_total, 0.0, var_total / n_obs)

    subject_means = np.bincount(codes, weights=diff) / counts
    ss_within = float(np.sum((diff - subject_means[codes]) ** 2))
    ss_between = float(np.sum(counts * (subject_means - mean) ** 2))
    ms_within = ss_within / (n_obs - n_subjects)
    ms_between = ss_between / (n_subjects - 1) if n_subjects > 1 else float("nan")

    # m0 is the average cluster size the between mean square "sees"; it equals
    # the common cluster size when the design is balanced.
    m0 = (n_obs - np.sum(counts**2) / n_obs) / (n_subjects - 1) if n_subjects > 1 else float("nan")
    var_between = max((ms_between - ms_within) / m0, 0.0)
    var_mean = var_between * float(np.sum(counts**2)) / n_obs**2 + ms_within / n_obs
    return VarianceComponents(n_subjects, n_obs, mean, var_between, ms_within, var_mean)
