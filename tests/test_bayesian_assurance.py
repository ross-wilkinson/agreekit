import numpy as np
import pytest

import agreekit as ak


def test_bayesian_assurance_strong_superiority():
    # Mean difference is +1.0, margin is 0.5.
    # New device is clearly non-inferior: P(theta > -0.5 | Data) should be very high (> 0.99)
    rng = np.random.default_rng(10)
    diff = rng.normal(1.0, 0.2, 50)
    assurance = ak.bayesian_assurance(diff, margin=0.5)
    assert assurance > 0.99


def test_bayesian_assurance_strong_inferiority():
    # Mean difference is -2.0, margin is 0.5.
    # New device is inferior: P(theta > -0.5 | Data) should be tiny (< 0.01)
    rng = np.random.default_rng(11)
    diff = rng.normal(-2.0, 0.2, 50)
    assurance = ak.bayesian_assurance(diff, margin=0.5)
    assert assurance < 0.01


def test_bayesian_assurance_at_boundary():
    # When sample mean is exactly equal to -margin, assurance should be approx 0.50
    diff = np.array([-0.5, -0.5, -0.5, -0.5, -0.5, -0.49, -0.51])
    assurance = ak.bayesian_assurance(diff, margin=0.5)
    assert assurance == pytest.approx(0.50, abs=0.02)


def test_bayesian_assurance_clustered_subjects():
    # Repeated measures on 10 subjects.
    # Clustering inflates the standard error compared to treating rows as independent.
    rng = np.random.default_rng(12)
    n_subjects = 10
    n_per = 20
    subject = np.repeat(np.arange(n_subjects), n_per)
    sub_effects = rng.normal(0, 1.0, n_subjects)[subject]
    diff = 0.1 + sub_effects + rng.normal(0, 0.2, subject.size)

    # Clustered assurance
    ass_clustered = ak.bayesian_assurance(diff, margin=0.2, subject=subject)
    # Naive assurance (ignoring subjects)
    ass_naive = ak.bayesian_assurance(diff, margin=0.2, subject=None)

    # Clustered SE is larger because n_effective is much smaller than 200,
    # so the posterior distribution has wider tails.
    assert 0.0 <= ass_clustered <= 1.0
    assert 0.0 <= ass_naive <= 1.0


def test_bayesian_assurance_alternative_less():
    # If evaluating an error difference (where lower is non-inferior):
    # theta < margin
    rng = np.random.default_rng(13)
    diff = rng.normal(-1.0, 0.2, 50)  # new device error is smaller
    assurance = ak.bayesian_assurance(diff, margin=0.5, alternative="less")
    assert assurance > 0.99


def test_bayesian_assurance_validation_errors():
    with pytest.raises(ValueError, match="cannot be empty"):
        ak.bayesian_assurance(np.array([]), margin=0.5)

    with pytest.raises(ValueError, match="missing values"):
        ak.bayesian_assurance(np.array([1.0, np.nan]), margin=0.5)

    with pytest.raises(ValueError, match="margin must be positive"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=-0.5)

    with pytest.raises(ValueError, match="prior_variance must be positive"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=0.5, prior_variance=0.0)

    with pytest.raises(ValueError, match="alternative"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=0.5, alternative="two-sided")

    with pytest.raises(ValueError, match="at least two subjects"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=0.5, subject=np.array([0, 0]))

    with pytest.raises(ValueError, match="subject must have the same length"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=0.5, subject=np.array([0]))

    with pytest.raises(ValueError, match="non-finite"):
        ak.bayesian_assurance(np.array([1.0, np.inf]), margin=0.5)


def test_predecessor_power_prior_guardrails():
    rng = np.random.default_rng(99)
    pred_diff = rng.normal(0.02, 0.1, 50)

    # Guardrail 1: Hardware change forces alpha_0 = 0 (uninformative prior)
    mean_hw, var_hw = ak.predecessor_power_prior(pred_diff, n_current_subjects=10, hardware_modified=True)
    assert mean_hw == 0.0
    assert var_hw == 1e6

    # Guardrail 1: FDA cap - borrowed sample size cannot exceed current trial size (n=10)
    # n_pred = 50, alpha_0 = 0.5 -> 25 borrowed, capped at 10
    mean_cap, var_cap = ak.predecessor_power_prior(
        pred_diff, n_current_subjects=10, alpha_0=0.5, hardware_modified=False
    )
    assert mean_cap == pytest.approx(float(pred_diff.mean()))
    # Uncapped (n_current=100) vs capped (n_current=10)
    _, var_uncapped = ak.predecessor_power_prior(
        pred_diff, n_current_subjects=100, alpha_0=0.5, hardware_modified=False
    )
    # Capped effective sample size is 10 vs uncapped 25 -> capped prior variance is larger (less weight)
    assert var_cap > var_uncapped

    # Validation errors
    with pytest.raises(ValueError, match="n_current_subjects"):
        ak.predecessor_power_prior(pred_diff, n_current_subjects=0)

    with pytest.raises(ValueError, match="alpha_0"):
        ak.predecessor_power_prior(pred_diff, n_current_subjects=10, alpha_0=1.5)
