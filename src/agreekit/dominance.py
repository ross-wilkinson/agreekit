"""Paired ordinal dominance: Cliff's Delta with custom tie margin (tau).

Standard two-sample Cliff's delta treats groups as independent and divides by
n1 * n2. For paired wearable evaluation (e.g. Gen 2 vs Gen 1 on opposite wrists,
or paired algorithm errors against reference), observations are paired on the
same subject at the same instant.

This module computes paired ordinal dominance:
    Dominance +1: (diff_a - diff_b) > margin
    Dominance -1: (diff_a - diff_b) < -margin
    Tie 0:       |diff_a - diff_b| <= margin

Confidence intervals account for subject clustering via subject-level bootstrap
resampling, preventing pseudoreplication.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bootstrap import cluster_bootstrap
from .variance import codes_for


@dataclass(frozen=True)
class CliffsDeltaResult:
    delta: float
    ci: tuple[float, float]
    confidence: float
    margin: float
    n_pairs: int
    n_subjects: int
    n_pos: int
    n_neg: int
    n_ties: int

    @property
    def p_pos(self) -> float:
        """Proportion of pairs where A dominates B by more than margin."""
        return self.n_pos / self.n_pairs if self.n_pairs > 0 else 0.0

    @property
    def p_neg(self) -> float:
        """Proportion of pairs where B dominates A by more than margin."""
        return self.n_neg / self.n_pairs if self.n_pairs > 0 else 0.0

    @property
    def p_tie(self) -> float:
        """Proportion of ties (|diff_a - diff_b| <= margin)."""
        return self.n_ties / self.n_pairs if self.n_pairs > 0 else 0.0

    @property
    def ci_low(self) -> float:
        """Lower confidence bound."""
        return self.ci[0]

    @property
    def ci_high(self) -> float:
        """Upper confidence bound."""
        return self.ci[1]

    @property
    def dominance(self) -> str:
        """Standard effect size classification (Romano et al. 2006).

        - negligible: |delta| < 0.147
        - small:      0.147 <= |delta| < 0.330
        - medium:     0.330 <= |delta| < 0.474
        - large:      |delta| >= 0.474
        """
        if math.isnan(self.delta):
            return "undefined"
        magnitude = abs(self.delta)
        if magnitude < 0.147:
            return "negligible"
        elif magnitude < 0.330:
            return "small"
        elif magnitude < 0.474:
            return "medium"
        else:
            return "large"


def paired_cliffs_delta(
    diff_a: np.ndarray,
    diff_b: np.ndarray,
    margin: float = 0.0,
    subject: np.ndarray | None = None,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = None,
) -> CliffsDeltaResult:
    """Computes paired ordinal dominance between errors A and B with tie margin tau.

    Counts:
      Dominance +1: (diff_a - diff_b) > margin
      Dominance -1: (diff_a - diff_b) < -margin
      Tie 0:       |diff_a - diff_b| <= margin

    Confidence intervals account for subject clustering via cluster_bootstrap.
    """
    diff_a = np.asarray(diff_a, dtype=float).ravel()
    diff_b = np.asarray(diff_b, dtype=float).ravel()

    if diff_a.size != diff_b.size:
        raise ValueError("diff_a and diff_b must have the same length")
    if diff_a.size == 0:
        raise ValueError("at least one observation is required")
    if np.isnan(diff_a).any() or np.isnan(diff_b).any():
        raise ValueError("diff_a and diff_b contain missing values; drop them before calling")
    if np.isinf(diff_a).any() or np.isinf(diff_b).any():
        raise ValueError("diff_a and diff_b contain non-finite values; drop them before calling")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be non-negative")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1")

    pair_diff = diff_a - diff_b
    n_pairs = int(pair_diff.size)
    n_pos = int(np.sum(pair_diff > margin))
    n_neg = int(np.sum(pair_diff < -margin))
    n_ties = int(np.sum(np.abs(pair_diff) <= margin))
    delta = float(n_pos - n_neg) / n_pairs

    if subject is not None:
        sub_arr = np.asarray(subject).ravel()
        if sub_arr.size != n_pairs:
            raise ValueError("subject must have the same length as diff_a and diff_b")
        codes = codes_for(sub_arr, n_pairs)
    else:
        codes = codes_for(None, n_pairs)
    n_subjects = int(codes.max()) + 1 if codes.size > 0 else 0

    if n_boot <= 0:
        ci = (delta, delta)
    else:
        pairs = np.column_stack([diff_a, diff_b])

        def statistic(
            resampled_pairs: np.ndarray, _resampled_codes: np.ndarray
        ) -> dict[str, float]:
            d = resampled_pairs[:, 0] - resampled_pairs[:, 1]
            if d.size == 0:
                return {"delta": 0.0}
            pos = np.sum(d > margin)
            neg = np.sum(d < -margin)
            return {"delta": float(pos - neg) / d.size}

        boot = cluster_bootstrap(
            pairs,
            codes,
            statistic,
            n_boot=n_boot,
            confidence=confidence,
            seed=seed,
        )
        ci = boot["delta"]

    return CliffsDeltaResult(
        delta=delta,
        ci=ci,
        confidence=confidence,
        margin=float(margin),
        n_pairs=n_pairs,
        n_subjects=n_subjects,
        n_pos=n_pos,
        n_neg=n_neg,
        n_ties=n_ties,
    )
