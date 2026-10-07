"""Subject-level (cluster) bootstrap.

Resampling rows would treat a subject's repeated samples as independent and
produce intervals that are too narrow. Resampling whole subjects keeps each
subject's samples together, so the intervals reflect how many people were
studied rather than how many rows were recorded.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Statistic = Callable[[np.ndarray, np.ndarray], dict[str, float]]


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
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    n_subjects = counts.size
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
