import numpy as np
import pytest

import agreekit as ak
from agreekit.dominance import paired_cliffs_delta


def test_paired_cliffs_delta_hand_calculation():
    # 5 pairs:
    # pair 0: 10 - 5 = 5 (> 2) -> +1
    # pair 1: 5 - 4 = 1 (<= 2) -> 0 (tie)
    # pair 2: 2 - 2 = 0 (<= 2) -> 0 (tie)
    # pair 3: 3 - 8 = -5 (< -2) -> -1
    # pair 4: 1 - 6 = -5 (< -2) -> -1
    diff_a = np.array([10.0, 5.0, 2.0, 3.0, 1.0])
    diff_b = np.array([5.0, 4.0, 2.0, 8.0, 6.0])

    res = paired_cliffs_delta(diff_a, diff_b, margin=2.0, n_boot=0)
    assert res.n_pairs == 5
    assert res.n_pos == 1
    assert res.n_neg == 2
    assert res.n_ties == 2
    assert res.p_pos == pytest.approx(0.2)
    assert res.p_neg == pytest.approx(0.4)
    assert res.p_tie == pytest.approx(0.4)
    assert res.delta == pytest.approx((1 - 2) / 5)  # -0.2
    assert res.dominance == "small"


def test_paired_cliffs_delta_margin_effect():
    # Without margin, small differences count as dominance
    diff_a = np.array([1.1, 2.1, 3.1])
    diff_b = np.array([1.0, 2.0, 3.0])

    # Margin 0: all a > b
    res_zero = paired_cliffs_delta(diff_a, diff_b, margin=0.0, n_boot=0)
    assert res_zero.delta == pytest.approx(1.0)
    assert res_zero.n_pos == 3
    assert res_zero.n_ties == 0
    assert res_zero.dominance == "large"

    # Margin 0.5: all differences (0.1) are within margin
    res_margin = paired_cliffs_delta(diff_a, diff_b, margin=0.5, n_boot=0)
    assert res_margin.delta == pytest.approx(0.0)
    assert res_margin.n_pos == 0
    assert res_margin.n_ties == 3
    assert res_margin.dominance == "negligible"


def test_paired_cliffs_delta_complete_dominance():
    diff_a = np.array([10.0, 20.0, 30.0])
    diff_b = np.array([1.0, 2.0, 3.0])
    res = paired_cliffs_delta(diff_a, diff_b, margin=1.0, n_boot=0)
    assert res.delta == pytest.approx(1.0)
    assert res.p_pos == 1.0
    assert res.p_neg == 0.0

    res_inv = paired_cliffs_delta(diff_b, diff_a, margin=1.0, n_boot=0)
    assert res_inv.delta == pytest.approx(-1.0)
    assert res_inv.p_pos == 0.0
    assert res_inv.p_neg == 1.0


def test_paired_cliffs_delta_cluster_bootstrap():
    rng = np.random.default_rng(42)
    n_subjects = 20
    per_subject = 10
    subject = np.repeat(np.arange(n_subjects), per_subject)

    # Subject effects plus noise
    sub_effects = rng.normal(0, 2, n_subjects)[subject]
    diff_a = 5.0 + sub_effects + rng.normal(0, 1, subject.size)
    diff_b = sub_effects + rng.normal(0, 1, subject.size)

    res = ak.paired_cliffs_delta(diff_a, diff_b, margin=1.0, subject=subject, n_boot=500, seed=123)
    assert res.n_pairs == 200
    assert res.n_subjects == 20
    assert res.delta > 0.8
    assert res.ci_low <= res.delta <= res.ci_high
    assert res.ci[0] > 0.5


def test_paired_cliffs_delta_validation_errors():
    with pytest.raises(ValueError, match="same length"):
        paired_cliffs_delta(np.array([1.0, 2.0]), np.array([1.0]))

    with pytest.raises(ValueError, match="at least one"):
        paired_cliffs_delta(np.array([]), np.array([]))

    with pytest.raises(ValueError, match="missing values"):
        paired_cliffs_delta(np.array([1.0, np.nan]), np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="non-negative"):
        paired_cliffs_delta(np.array([1.0]), np.array([2.0]), margin=-1.0)

    with pytest.raises(ValueError, match="confidence"):
        paired_cliffs_delta(np.array([1.0]), np.array([2.0]), confidence=1.5)

    with pytest.raises(ValueError, match="subject must have the same length"):
        paired_cliffs_delta(np.array([1.0, 2.0]), np.array([1.0, 2.0]), subject=np.array([0]))

    with pytest.raises(ValueError, match="non-finite"):
        paired_cliffs_delta(np.array([1.0, np.inf]), np.array([1.0, 2.0]))


def test_paired_cliffs_delta_all_identical_to_margin():
    # Attack untested edge case from prior report: all differences exactly equal to tie margin
    diff_a = np.array([2.0, 2.0, 2.0, 2.0, 2.0])
    diff_b = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    res = paired_cliffs_delta(diff_a, diff_b, margin=2.0, n_boot=200, seed=42)
    assert res.delta == 0.0
    assert res.n_ties == 5
    assert res.p_tie == 1.0
    assert res.ci == (0.0, 0.0)
    assert res.dominance == "negligible"
