"""Subject-level (cluster) bootstrap.

Resampling rows would treat a subject's repeated samples as independent and
produce intervals that are too narrow. Resampling whole subjects keeps each
subject's samples together, so the intervals reflect how many people were
studied rather than how many rows were recorded.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from contextvars import ContextVar

import numpy as np

Statistic = Callable[[np.ndarray, np.ndarray], dict[str, float]]
_SMALL_N_BOOTSTRAP_THRESHOLD = 30
_SMALL_N_WARN_COLLECTOR: ContextVar[list[int] | None] = ContextVar(
    "_SMALL_N_WARN_COLLECTOR", default=None
)


def _warn_small_n_bootstrap(n_subjects: int, *, stacklevel: int = 2) -> None:
    """Emit (or defer to a caller collector) the small-N bootstrap warning."""
    if n_subjects >= _SMALL_N_BOOTSTRAP_THRESHOLD:
        return
    collector = _SMALL_N_WARN_COLLECTOR.get()
    if collector is not None:
        collector.append(n_subjects)
        return
    warnings.warn(
        f"Percentile cluster bootstrap with N = {n_subjects} subjects "
        f"(< {_SMALL_N_BOOTSTRAP_THRESHOLD}) substantially undercovers variance components "
        "and LoA on the optimistic/outer side (73-86% empirical coverage at N = 8-20 in "
        "Case Study 1). Consider agreekit[bayes] (fit_bayesian_bland_altman) or Carkeet "
        "exact_loa_ci where applicable.",
        UserWarning,
        stacklevel=stacklevel,
    )


def cluster_bootstrap(
    diff: np.ndarray,
    codes: np.ndarray,
    statistic: Statistic,
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals for every value `statistic` returns.

    `statistic(diff, codes)` receives resampled rows of `diff` (which may
    have several columns) and fresh subject codes 0..n-1. A subject drawn twice
    appears as two distinct subjects.
    """
    diff = np.asarray(diff)
    codes = np.asarray(codes)
    if diff.ndim == 0:
        raise ValueError("diff must be at least 1-dimensional")
    if codes.ndim != 1:
        raise ValueError("codes must be 1-dimensional")
    if diff.shape[0] == 0 or codes.size == 0:
        raise ValueError("diff and codes cannot be empty")
    if diff.shape[0] != codes.size:
        raise ValueError("codes must have the same length as diff")
    if not np.issubdtype(codes.dtype, np.integer):
        raise ValueError("codes must be integer subject codes 0..n-1")
    if int(codes.min()) < 0:
        raise ValueError("codes must be contiguous integers 0..n-1 with every code present")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")

    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    if np.any(counts == 0):
        raise ValueError("codes must be contiguous integers 0..n-1 with every code present")
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    n_subjects = counts.size
    _warn_small_n_bootstrap(n_subjects, stacklevel=3)
    rng = np.random.default_rng(seed)

    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        picked = rng.integers(0, n_subjects, n_subjects)
        sizes = counts[picked]
        # Row positions for each picked subject, laid end to end.
        offsets = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        rows = order[np.repeat(starts[picked], sizes) + offsets]
        new_codes = np.repeat(np.arange(n_subjects), sizes)
        for name, value in statistic(diff[rows], new_codes).items():
            draws.setdefault(name, []).append(value)

    tail = (1 - confidence) / 2
    return {
        name: tuple(float(q) for q in np.nanquantile(values, [tail, 1 - tail]))
        for name, values in draws.items()
    }
