"""Six-row pooled vs. per-subject absolute-error KPI matrix.

A single pooled percentile hides *who* carries the error. Two systems with the
same pooled P95 can differ completely: one spreads rare misses across everyone,
the other fails persistently for a few subjects. The matrix separates the two
axes of "typical vs. edge case":

==  ===========================================  =================================
#   KPI                                          Estimand
==  ===========================================  =================================
1   Typical Error (Pooled)                       P50 of all ``|e|``
2   Edge-Case Error (Pooled)                     P95 of all ``|e|``
3   Typical Error for Typical Subject            P50 over subjects of subject P50
4   Typical Error for Edge-Case Subject          P95 over subjects of subject P50
5   Edge-Case Error for Typical Subject          P50 over subjects of subject P95
6   Edge-Case Error for Edge-Case Subject        P95 over subjects of subject P95
==  ===========================================  =================================

Each row reports the point estimate and the upper bound of a subject-level
(cluster) bootstrap CI. A row **passes** only when that upper bound is within
its standard: rows 1, 3, 4 (typical-error estimands) against
``typical_standard``; rows 2, 5, 6 (edge-case estimands) against ``edge_standard``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .bootstrap import cluster_bootstrap
from .variance import codes_for

#: (key, label, error quantile within subject or None for pooled, across-subject quantile, kind)
KPI_ROWS: tuple[tuple[str, str, float | None, float, str], ...] = (
    ("pooled_typical", "Typical Error (Pooled)", None, 0.50, "typical"),
    ("pooled_edge", "Edge-Case Error (Pooled)", None, 0.95, "edge"),
    ("typical_error_typical_subject", "Typical Error for Typical Subject", 0.50, 0.50, "typical"),
    ("typical_error_edge_subject", "Typical Error for Edge-Case Subject", 0.50, 0.95, "typical"),
    ("edge_error_typical_subject", "Edge-Case Error for Typical Subject", 0.95, 0.50, "edge"),
    ("edge_error_edge_subject", "Edge-Case Error for Edge-Case Subject", 0.95, 0.95, "edge"),
)


@dataclass(frozen=True)
class KpiRow:
    key: str
    label: str
    kind: str  # "typical" | "edge"
    within_quantile: float | None
    across_quantile: float
    estimate: float
    ci_lower: float
    ci_upper: float
    standard: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HrlKpiSummary:
    rows: tuple[KpiRow, ...]
    typical_standard: float
    edge_standard: float
    ci_level: float
    n_boot: int
    n_obs: int
    n_subjects: int

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.rows)

    def row(self, key: str) -> KpiRow:
        for r in self.rows:
            if r.key == key:
                return r
        raise KeyError(key)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["passed"] = self.passed
        return out


def _per_subject_quantiles(err: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-subject (P50, P95) of ``err`` for codes 0..n-1."""
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    groups = np.split(err[order], np.cumsum(counts)[:-1])
    med = np.array([np.quantile(g, 0.50) for g in groups])
    p95 = np.array([np.quantile(g, 0.95) for g in groups])
    return med, p95


def _matrix(err: np.ndarray, med: np.ndarray, p95: np.ndarray) -> dict[str, float]:
    per = {0.50: med, 0.95: p95}
    out: dict[str, float] = {}
    for key, _, within, across, _ in KPI_ROWS:
        values = err if within is None else per[within]
        out[key] = float(np.quantile(values, across))
    return out


def hrl_kpi_summary(
    abs_error: ArrayLike,
    subject: ArrayLike,
    *,
    typical_standard: float,
    edge_standard: float,
    ci_level: float = 0.95,
    n_boot: int = 1000,
    seed: int | None = 42,
) -> HrlKpiSummary:
    """Six-row pooled vs. per-subject KPI matrix with cluster-bootstrap upper bounds.

    ``abs_error`` is taken in absolute value defensively. Subjects are resampled
    whole, so a subject's per-subject P50/P95 travel together and the intervals
    reflect the number of subjects, not the number of rows.
    """
    err = np.abs(np.asarray(abs_error, dtype=float))
    subj = np.asarray(subject)
    if err.shape != subj.shape:
        raise ValueError("abs_error and subject must have the same shape")
    keep = np.isfinite(err)
    err, subj = err[keep], subj[keep]
    if err.size == 0:
        raise ValueError("no finite errors")
    codes = codes_for(subj, err.size)
    med, p95 = _per_subject_quantiles(err, codes)
    point = _matrix(err, med, p95)

    # Bootstrap: carry the original subject code alongside each error so the
    # resampled subjects can look up their (unchanged) per-subject quantiles.
    payload = np.column_stack([err, codes.astype(float)])

    def statistic(rows: np.ndarray, new_codes: np.ndarray) -> dict[str, float]:
        _, first = np.unique(new_codes, return_index=True)
        orig = rows[first, 1].astype(int)
        return _matrix(rows[:, 0], med[orig], p95[orig])

    cis = cluster_bootstrap(
        payload, codes, statistic, n_boot=n_boot, confidence=ci_level, seed=seed
    )

    rows = []
    for key, label, within, across, kind in KPI_ROWS:
        standard = typical_standard if kind == "typical" else edge_standard
        lo, hi = cis[key]
        rows.append(
            KpiRow(
                key=key,
                label=label,
                kind=kind,
                within_quantile=within,
                across_quantile=across,
                estimate=point[key],
                ci_lower=lo,
                ci_upper=hi,
                standard=float(standard),
                passed=bool(hi <= standard),
            )
        )
    return HrlKpiSummary(
        rows=tuple(rows),
        typical_standard=float(typical_standard),
        edge_standard=float(edge_standard),
        ci_level=ci_level,
        n_boot=n_boot,
        n_obs=int(err.size),
        n_subjects=int(med.size),
    )

