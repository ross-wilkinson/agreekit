import math

import pytest

import agreekit as ak


def test_benchmark_case_2_sample_size():
    # Case 2 from benchmark suite:
    # margin = 1.5 bpm, sigma = 5.0 bpm, rho = 0.95, alpha = 0.05, power = 0.90
    # True required paired N is 10 subjects (vs uncoupled 190).
    n_paired = ak.sample_size_paired_non_inferiority(
        margin=1.5,
        delta=0.0,
        sigma=5.0,
        rho=0.95,
        alpha=0.05,
        power=0.90,
    )
    assert n_paired == 10

    # If uncorrelated (rho = 0), sample size matches the 2-sample independent calculation (95 per group = 190 total)
    n_uncorrelated = ak.sample_size_paired_non_inferiority(
        margin=1.5,
        delta=0.0,
        sigma=5.0,
        rho=0.0,
        alpha=0.05,
        power=0.90,
    )
    assert n_uncorrelated == 191


def test_sigma_pair_direct_input():
    # var_pair = 2.5 -> sigma_pair = sqrt(2.5)
    sigma_pair = math.sqrt(2.5)
    n = ak.sample_size_paired_non_inferiority(
        margin=1.5,
        delta=0.0,
        sigma_pair=sigma_pair,
        alpha=0.05,
        power=0.90,
    )
    assert n == 10


def test_sleep_staging_kappa_non_inferiority():
    # Pixel Watch Sleep Staging Gate 2:
    # Margin = 0.05, delta = 0.0, sigma_pair = 0.15, alpha = 0.025, power = 0.80
    n = ak.sample_size_paired_non_inferiority(
        margin=0.05,
        delta=0.0,
        sigma_pair=0.15,
        alpha=0.025,
        power=0.80,
    )
    assert n == 71


def test_sample_size_with_expected_degradation_and_improvement():
    # If new device is expected to have minor degradation delta = 0.2, margin = 1.5,
    # gap shrinks from 1.5 to 1.3, requiring more subjects.
    n_base = ak.sample_size_paired_non_inferiority(margin=1.5, delta=0.0, sigma=5.0, rho=0.95)
    n_degraded = ak.sample_size_paired_non_inferiority(margin=1.5, delta=0.2, sigma=5.0, rho=0.95)
    assert n_degraded > n_base

    # If new device is expected to improve (delta = -0.2), gap widens to 1.7, requiring fewer subjects
    n_improved = ak.sample_size_paired_non_inferiority(margin=1.5, delta=-0.2, sigma=5.0, rho=0.95)
    assert n_improved < n_base

    # Superiority: delta exceeds margin in improvement direction (delta = -1.6, gap = 3.1)
    # Must not crash and should require very few subjects
    n_superior = ak.sample_size_paired_non_inferiority(margin=1.5, delta=-1.6, sigma=5.0, rho=0.95)
    assert n_superior <= n_improved

    # For higher_is_better=True (e.g. Kappa): delta < 0 is degradation, delta > 0 is improvement
    n_k_base = ak.sample_size_paired_non_inferiority(
        margin=0.05, delta=0.0, sigma_pair=0.15, higher_is_better=True
    )
    n_k_deg = ak.sample_size_paired_non_inferiority(
        margin=0.05, delta=-0.01, sigma_pair=0.15, higher_is_better=True
    )
    n_k_imp = ak.sample_size_paired_non_inferiority(
        margin=0.05, delta=0.01, sigma_pair=0.15, higher_is_better=True
    )
    assert n_k_deg > n_k_base
    assert n_k_imp < n_k_base


def test_sample_size_for_attrition():
    # 70% yield (single dropout rate 0.30): 100 / 0.70 = 142.85 -> 143
    n_enrolled = ak.sample_size_for_attrition(100, 0.30)
    assert n_enrolled == 143

    # Compound dropout rates: 15% TST < 3h, 10% SQ < 85%, 5% alignment failure
    # Retention = 0.85 * 0.90 * 0.95 = 0.72675
    # 100 / 0.72675 = 137.59 -> 138
    n_compound = ak.sample_size_for_attrition(100, [0.15, 0.10, 0.05])
    assert n_compound == 138


def test_paired_non_inferiority_validation_errors():
    with pytest.raises(ValueError, match="margin must be positive"):
        ak.sample_size_paired_non_inferiority(margin=-1.0, sigma=5.0)

    with pytest.raises(ValueError, match="delta must be smaller"):
        ak.sample_size_paired_non_inferiority(margin=1.0, delta=1.5, sigma=5.0)

    with pytest.raises(ValueError, match="either sigma or sigma_pair"):
        ak.sample_size_paired_non_inferiority(margin=1.0)

    with pytest.raises(ValueError, match="specify either sigma or sigma_pair, not both"):
        ak.sample_size_paired_non_inferiority(margin=1.0, sigma=5.0, sigma_pair=2.0)

    with pytest.raises(ValueError, match="alpha"):
        ak.sample_size_paired_non_inferiority(margin=1.0, sigma=5.0, alpha=1.2)

    with pytest.raises(ValueError, match="power"):
        ak.sample_size_paired_non_inferiority(margin=1.0, sigma=5.0, power=0.0)

    with pytest.raises(ValueError, match="rho"):
        ak.sample_size_paired_non_inferiority(margin=1.0, sigma=5.0, rho=1.5)

    with pytest.raises(ValueError, match="n_analyzable"):
        ak.sample_size_for_attrition(0, 0.2)

    with pytest.raises(ValueError, match="dropout rate"):
        ak.sample_size_for_attrition(100, 1.5)
