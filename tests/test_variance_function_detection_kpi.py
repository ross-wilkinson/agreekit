"""Tests for Sadler variance functions, ISO 11843-1 detection, and the HRL KPI matrix."""

import numpy as np
import pytest

from agreekit import (
    KPI_ROWS,
    breusch_pagan_test,
    detection_capability,
    detection_curve,
    fit_variance_function,
    hrl_kpi_summary,
    sadler_bland_altman,
)

Z95 = 1.6448536269514722  # one-sided z_{0.95}


# ---------------------------------------------------------------------------
# Variance function
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def heteroscedastic():
    """d ~ N(0, 0.01^2 + 0.05^2 U^2): exact Rocke-Lorenzato truth."""
    rng = np.random.default_rng(11)
    u = rng.uniform(0.0, 4.0, 6000)
    sd = np.sqrt(0.01**2 + 0.05**2 * u**2)
    return u, rng.normal(0.0, sd)


def test_rocke_lorenzato_recovers_truth(heteroscedastic):
    u, d = heteroscedastic
    fit = fit_variance_function(d, u, model="rocke_lorenzato")
    assert fit.converged
    assert fit.params[1] == pytest.approx(0.05**2, rel=0.08)
    assert fit.covariance.shape == (2, 2)
    assert np.all(np.linalg.eigvalsh(fit.covariance) > 0)
    # Gaussian data: quasi-likelihood dispersion ~ 2 (Var(chi2_1) = 2 f^2).
    assert 1.7 < fit.dispersion < 2.3
    grid = np.linspace(0, 4, 9)
    np.testing.assert_allclose(fit.predict_sd(grid), np.sqrt(0.01**2 + 0.05**2 * grid**2), rtol=0.1)
    # SD uncertainty is the delta-method transform of the variance half-width.
    np.testing.assert_allclose(
        fit.sd_uncertainty(grid), fit.ci_halfwidth(grid) / (2 * fit.predict_sd(grid))
    )


@pytest.mark.parametrize("model", ["power", "turning_point", "linear", "constant_cv"])
def test_all_models_fit_positive(heteroscedastic, model):
    u, d = heteroscedastic
    fit = fit_variance_function(d, u + 0.1, model=model)
    grid = np.linspace(0.1, 4.1, 20)
    assert np.all(fit.predict(grid) > 0)
    assert np.all(np.isfinite(fit.ci_halfwidth(grid)))
    assert fit.covariance.shape == (fit.n_params, fit.n_params)


def test_power_profile_recovers_exponent():
    """Photo-z style: sd = 0.03 (1 + z) => f = (0.03 + 0.03 z)^2, J = 2."""
    rng = np.random.default_rng(5)
    z = rng.uniform(0.05, 2.8, 8000)
    d = rng.normal(0, 0.03 * (1 + z))
    fit = fit_variance_function(d, z, model="power")
    assert fit.exponent == pytest.approx(2.0, abs=0.5)
    np.testing.assert_allclose(fit.predict_sd([0.5, 2.0]), [0.045, 0.09], rtol=0.08)


def test_invalid_model_rejected():
    with pytest.raises(ValueError):
        fit_variance_function(np.ones(10), np.arange(10.0), model="cubic")


def test_breusch_pagan_detects_and_clears(heteroscedastic):
    u, d = heteroscedastic
    raw = breusch_pagan_test(d, u)
    assert raw.p_value < 1e-10 and raw.df == 1
    fit = fit_variance_function(d, u, model="rocke_lorenzato")
    norm = breusch_pagan_test(d, u, fit)
    assert norm.p_value > 0.01
    assert norm.statistic < raw.statistic


def test_breusch_pagan_homoscedastic_null():
    rng = np.random.default_rng(3)
    pvals = [
        breusch_pagan_test(rng.normal(size=400), rng.uniform(0, 1, 400)).p_value
        for _ in range(200)
    ]
    # Roughly uniform under H0: ~5 % rejections.
    assert 0.01 < np.mean(np.array(pvals) < 0.05) < 0.11


def test_sadler_envelope_shape(heteroscedastic):
    u, d = heteroscedastic
    x = u
    y = u + d + 0.002
    res = sadler_bland_altman(x, y, model="rocke_lorenzato", n_grid=60)
    assert res.u_grid.shape == (60,)
    assert np.all(res.loa_lower < res.bias) and np.all(res.bias < res.loa_upper)
    assert np.all(res.bias_ci_lower <= res.bias) and np.all(res.bias <= res.bias_ci_upper)
    lo_ci, hi_ci = res.loa_upper_ci
    assert np.all(lo_ci < res.loa_upper) and np.all(res.loa_upper < hi_ci)
    # Trumpet: envelope widens with U.
    width = res.loa_upper - res.loa_lower
    assert width[-1] > 5 * width[0]
    # Normalized scale is ~standard normal.
    assert res.normalized_sd == pytest.approx(1.0, abs=0.05)
    assert res.bp_normalized.p_value > res.bp_raw.p_value
    # Censoring guard: floor + 2.5 sqrt(f(floor)).
    expected = res.censoring_floor + 2.5 * float(res.fit.predict_sd([res.censoring_floor])[0])
    assert res.censoring_exclusion_threshold == pytest.approx(expected)


def test_sadler_zero_bias_ci_is_finite():
    """Eq. 5 absolute form stays finite when the bias is exactly zero."""
    rng = np.random.default_rng(1)
    x = rng.uniform(1, 10, 500)
    d = rng.normal(0, 0.1 * x)
    d -= d.mean()
    res = sadler_bland_altman(x, x + d, model="constant_cv")
    assert np.all(np.isfinite(res.bias_ci_upper - res.bias_ci_lower))


def test_sadler_false_slope_from_pair_mean():
    """Sadler 2019: sigma_Y >> sigma_X makes U = (X+Y)/2 show a spurious slope."""
    rng = np.random.default_rng(9)
    truth = rng.uniform(0, 3, 4000)
    x = truth + rng.normal(0, 0.005, truth.size)  # near error-free reference
    y = truth + rng.normal(0, 0.15, truth.size)   # noisy method, no real bias
    ref = sadler_bland_altman(x, y, model="linear", u_axis="reference")
    mean = sadler_bland_altman(x, y, model="linear", u_axis="mean")
    assert ref.bias_slope_ci[0] < 0 < ref.bias_slope_ci[1]
    assert mean.bias_slope_ci[0] > 0
    assert mean.bias_slope > 0.01


def test_sadler_clustered_subject_widens_bias_ci():
    rng = np.random.default_rng(4)
    subj = np.repeat(np.arange(40), 10)
    x = np.repeat(rng.uniform(1, 5, 40), 10)
    d = np.repeat(rng.normal(0, 0.1, 40), 10) + rng.normal(0, 0.05, 400)
    flat = sadler_bland_altman(x, x + d, model="linear")
    clus = sadler_bland_altman(x, x + d, model="linear", subject=subj)
    assert clus.delta_bias > flat.delta_bias
    assert clus.n_effective < flat.n_effective


# ---------------------------------------------------------------------------
# ISO 11843-1 detection
# ---------------------------------------------------------------------------


def test_detection_homoscedastic_closed_form():
    res = detection_capability(0.04**2, 1.0, slope=1.0)
    assert res.x_c == pytest.approx(Z95 * 0.04)
    assert res.y_c == pytest.approx(1.0 + Z95 * 0.04)
    assert res.x_d == pytest.approx(2 * Z95 * 0.04)
    assert res.detection_inflation_ratio == pytest.approx(1.0)


def test_detection_slope_and_replicates():
    one = detection_capability(0.04**2, 0.0, slope=2.0)
    four = detection_capability(0.04**2, 0.0, slope=2.0, m=4)
    assert one.x_d == pytest.approx(2 * Z95 * 0.04 / 2.0)
    assert four.x_d == pytest.approx(one.x_d / 2.0)


def test_detection_heteroscedastic_inflation():
    def f(z):
        return (0.02 + 0.03 * z) ** 2

    res = detection_capability(f, 0.5)
    assert res.detection_inflation_ratio > 1.0
    assert res.sigma_d > res.sigma_0
    # Defining equation holds at the root.
    lhs = res.slope * res.x_d
    rhs = Z95 * res.sigma_0 + Z95 * np.sqrt(f(0.5 + res.x_d))
    assert lhs == pytest.approx(rhs, rel=1e-8)


def test_detection_undetectable_returns_inf():
    # sigma grows faster than the signal: z_{0.95} * 0.9 > slope = 1.
    res = detection_capability(lambda z: (0.01 + 0.9 * z) ** 2, 0.1, slope=1.0)
    assert np.isinf(res.x_d)


def test_detection_accepts_fit_and_curve(heteroscedastic):
    u, d = heteroscedastic
    fit = fit_variance_function(d, u, model="rocke_lorenzato")
    curve = detection_curve(fit, [0.5, 1.0, 2.0])
    assert [c.z_0 for c in curve] == [0.5, 1.0, 2.0]
    assert curve[0].x_d < curve[1].x_d < curve[2].x_d


def test_detection_validates_inputs():
    with pytest.raises(ValueError):
        detection_capability(1.0, 0.0, slope=-1.0)
    with pytest.raises(ValueError):
        detection_capability(1.0, 0.0, alpha=1.5)


# ---------------------------------------------------------------------------
# HRL KPI matrix
# ---------------------------------------------------------------------------


def test_kpi_matrix_point_estimates():
    rng = np.random.default_rng(2)
    subj = np.repeat(np.arange(30), 50)
    err = np.abs(rng.normal(0, 1, subj.size)) * np.repeat(rng.uniform(0.5, 2, 30), 50)
    res = hrl_kpi_summary(err, subj, typical_standard=10, edge_standard=10, n_boot=200)
    assert [r.key for r in res.rows] == [k for k, *_ in KPI_ROWS]
    per = err.reshape(30, 50)
    med = np.quantile(per, 0.5, axis=1)
    p95 = np.quantile(per, 0.95, axis=1)
    expected = [
        np.quantile(err, 0.5),
        np.quantile(err, 0.95),
        np.quantile(med, 0.5),
        np.quantile(med, 0.95),
        np.quantile(p95, 0.5),
        np.quantile(p95, 0.95),
    ]
    np.testing.assert_allclose([r.estimate for r in res.rows], expected)
    for r in res.rows:
        assert r.ci_lower <= r.estimate <= r.ci_upper
    assert res.passed and res.n_subjects == 30 and res.n_obs == 1500


def test_kpi_matrix_edge_subject_fails():
    """A few persistent outlier subjects fail rows 4 and 6 but not the typical rows."""
    rng = np.random.default_rng(8)
    subj = np.repeat(np.arange(60), 40)
    scale = np.ones(60)
    scale[:6] = 8.0
    err = np.abs(rng.normal(0, 0.02, subj.size)) * scale[subj]
    res = hrl_kpi_summary(err, subj, typical_standard=0.03, edge_standard=0.08, n_boot=300)
    assert res.row("pooled_typical").passed
    assert res.row("typical_error_typical_subject").passed
    assert not res.row("typical_error_edge_subject").passed
    assert not res.row("edge_error_edge_subject").passed
    assert not res.passed


def test_kpi_matrix_deterministic_and_validates():
    rng = np.random.default_rng(0)
    subj = np.repeat(np.arange(10), 5)
    err = rng.random(50)
    a = hrl_kpi_summary(err, subj, typical_standard=1, edge_standard=1, n_boot=100, seed=1)
    b = hrl_kpi_summary(err, subj, typical_standard=1, edge_standard=1, n_boot=100, seed=1)
    assert a == b
    with pytest.raises(ValueError):
        hrl_kpi_summary(err, subj[:10], typical_standard=1, edge_standard=1)

