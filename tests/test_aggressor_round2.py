"""Round 2 deep adversarial pressure tests and independent mathematical cross-checks.

Covers:
1. Regression tests for every Round 1 known limitation + newly discovered bugs across
   all core modules and ``agreekit.bayes``.
2. Randomized fuzzing (120 ugly cases, ``seed = sum(map(ord, "agreekit-fuzz-r2"))``)
   exercising every public symbol in ``agreekit.__all__`` plus ``agreekit.bayes``.
3. Independent from-scratch mathematical cross-checks (ANOVA, beta.ppf, pure-Python
   dominance loop, Monte Carlo Bayesian assurance, direct OLS Breusch-Pagan).
"""

from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import agreekit as ak
import agreekit.bayes as ak_bayes
from agreekit.variance import codes_for

FUZZ_SEED = sum(map(ord, "agreekit-fuzz-r2"))


# ---------------------------------------------------------------------------
# 1. Round 1 known limitations + newly discovered Round 2 validation fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_subjects", [2, 12, 29])
def test_classification_table_warns_below_30_subjects(n_subjects: int):
    rng = np.random.default_rng(1000 + n_subjects)
    subject = np.repeat(np.arange(n_subjects), 4)
    df = pd.DataFrame({
        "subject": subject,
        "ref": rng.choice(["W", "L", "D"], subject.size),
        "dev": rng.choice(["W", "L", "D"], subject.size),
    })
    with pytest.warns(UserWarning, match=r"N = \d+ subjects \(< 30\).*73-86%.*fit_bayesian_bland_altman"):
        ak.classification_table(
            df,
            device="dev",
            reference="ref",
            subject="subject",
            n_boot=50,
            seed=0,
            min_subjects=2,
        )


def test_classification_table_no_small_n_warning_at_30_and_input_validation():
    rng = np.random.default_rng(1030)
    subject = np.repeat(np.arange(30), 3)
    df = pd.DataFrame({
        "subject": subject,
        "ref": rng.choice(["A", "B"], subject.size),
        "dev": rng.choice(["A", "B"], subject.size),
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ak.classification_table(df, device="dev", reference="ref", subject="subject", n_boot=50, seed=0)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]

    with pytest.raises(ValueError, match="confidence"):
        ak.classification_table(df, device="dev", reference="ref", subject="subject", confidence=1.2)
    with pytest.raises(ValueError, match="n_boot"):
        ak.classification_table(df, device="dev", reference="ref", subject="subject", n_boot=0)
    with pytest.raises(ValueError, match="min_subjects"):
        ak.classification_table(df, device="dev", reference="ref", subject="subject", min_subjects=0)
    with pytest.raises(ValueError, match="labels cannot be empty"):
        ak.classification_table(df.iloc[:0], device="dev", reference="ref", subject="subject", min_subjects=1)


@pytest.mark.parametrize("model", ["linear", "rocke_lorenzato"])
def test_sadler_negative_variance_extrapolation_no_runtime_warning(model: str):
    """Decreasing variance curves must emit UserWarning (not RuntimeWarning) and NaN where f(U) < 0."""
    rng = np.random.default_rng(2001 if model == "linear" else 2002)
    x = rng.uniform(1.0, 4.0, 600)
    sd = np.maximum(0.25, 2.2 - 0.45 * x)
    y = x + rng.normal(0.0, sd)

    extrapolated_grid = np.array([1.0, 2.0, 3.0, 4.0, 20.0, 50.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ak.sadler_bland_altman(
            x, y, model=model, u_grid=extrapolated_grid, u_floor=50.0
        )

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert any("negative or undefined" in str(w.message) for w in user_warns)
    assert any("u_floor" in str(w.message) for w in user_warns)

    neg_mask = res.fit.predict(extrapolated_grid) < 0.0
    assert np.any(neg_mask), f"expected negative variance extrapolation for {model}"
    assert np.all(np.isnan(res.sd[neg_mask]))
    assert np.all(np.isnan(res.loa_lower[neg_mask]))
    assert np.all(np.isnan(res.loa_upper[neg_mask]))
    assert np.all(np.isfinite(res.sd[~neg_mask]) & (res.sd[~neg_mask] >= 0.0))
    assert math.isnan(res.censoring_exclusion_threshold)


def test_variance_function_predict_sd_and_validation():
    rng = np.random.default_rng(2003)
    u = rng.uniform(1.0, 5.0, 200)
    d = rng.normal(0.0, 0.2 * u)
    fit = ak.fit_variance_function(d, u, model="constant_cv")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert fit.predict_sd([0.0])[0] == 0.0
        assert fit.sd_uncertainty([0.0])[0] == 0.0
        # Artificial negative parameter triggers clean NaN without RuntimeWarning.
        neg_fit = ak.VarianceFunctionFit(
            model="linear",
            params=np.array([1.0, -1.0]),
            covariance=np.eye(2),
            exponent=2.0,
            dispersion=1.0,
            n_obs=10,
            n_params=2,
            confidence=0.95,
            converged=True,
            n_iter=1,
            neg_log_likelihood=0.0,
        )
        assert np.isnan(neg_fit.predict_sd([2.0])[0])
        assert np.isnan(neg_fit.sd_uncertainty([2.0])[0])
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    with pytest.raises(ValueError, match="confidence"):
        ak.fit_variance_function(d, u, confidence=1.0)
    with pytest.raises(ValueError, match="exponent"):
        ak.fit_variance_function(d, u, model="power", exponent=0.0)
    with pytest.raises(ValueError, match="exponent_grid"):
        ak.fit_variance_function(d, u, model="power", exponent_grid=[])
    with pytest.raises(ValueError, match="max_iter"):
        ak.fit_variance_function(d, u, max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        ak.fit_variance_function(d, u, tol=float("nan"))
    with pytest.raises(ValueError, match="1-dimensional"):
        ak.fit_variance_function(d.reshape(2, -1), u.reshape(2, -1))
    with pytest.raises(ValueError, match="1-dimensional"):
        ak.breusch_pagan_test(d.reshape(2, -1), u.reshape(2, -1))
    with pytest.raises(ValueError, match="k must be"):
        ak.sadler_bland_altman(u, u + d, k=-1.0)
    with pytest.raises(ValueError, match="n_grid"):
        ak.sadler_bland_altman(u, u + d, n_grid=0)
    with pytest.raises(ValueError, match="u_floor"):
        ak.sadler_bland_altman(u, u + d, u_floor=float("nan"))


def test_report_error_metrics_evaluate_kpi_and_parity_validation():
    with pytest.raises(ValueError, match="empty"):
        ak.error_metrics([])
    with pytest.raises(ValueError, match="1-dimensional"):
        ak.error_metrics(np.ones((2, 2)))
    with pytest.raises(ValueError, match="non-finite"):
        ak.error_metrics([0.1, float("nan")])
    with pytest.raises(ValueError, match="non-finite"):
        ak.error_metrics([0.1, float("inf")])
    with pytest.raises(ValueError, match="percentiles"):
        ak.error_metrics([0.1, 0.2], percentiles=[1.5])
    with pytest.raises(ValueError, match="within tolerances"):
        ak.error_metrics([0.1, 0.2], within=[-1.0])
    with pytest.raises(ValueError, match="zero values"):
        ak.error_metrics([0.1, 0.2], [1.0, 0.0], mape=True)
    with pytest.raises(ValueError, match="zero values"):
        ak.error_metrics([0.1, 0.2], [1.0, 0.0], within_pct=[5.0])
    with pytest.raises(ValueError, match="reference must have the same shape"):
        ak.error_metrics([0.1, 0.2], [1.0], mape=True)
    with pytest.raises(ValueError, match="non-finite"):
        ak.error_metrics([0.1, 0.2], [1.0, float("inf")], mape=True)
    with pytest.raises(ValueError, match="within_pct tolerances"):
        ak.error_metrics([0.1, 0.2], [1.0, 2.0], within_pct=[float("nan")])

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="value must be finite"):
            ak.evaluate_kpi("metric", bad_val, 1.0)
        with pytest.raises(ValueError, match="threshold must be finite"):
            ak.evaluate_kpi("metric", 0.5, bad_val)
    with pytest.raises(ValueError, match="ci bounds must be finite"):
        ak.evaluate_kpi("metric", 0.5, 0.4, ci=(0.2, float("nan")))
    with pytest.raises(ValueError, match="must not exceed"):
        ak.evaluate_kpi("metric", 0.5, 0.4, ci=(0.8, 0.2))

    diff = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    with pytest.raises(ValueError, match="margin"):
        ak.evaluate_parity_metric("m", diff, margin=float("inf"))
    with pytest.raises(ValueError, match="tie_margin"):
        ak.evaluate_parity_metric("m", diff, margin=1.0, tie_margin=float("nan"))
    with pytest.raises(ValueError, match="confidence"):
        ak.evaluate_parity_metric("m", diff, margin=1.0, confidence=0.0)
    with pytest.raises(ValueError, match="assurance_threshold"):
        ak.evaluate_parity_metric("m", diff, margin=1.0, assurance_threshold=1.5)
    with pytest.raises(ValueError, match="cliffs_delta_threshold"):
        ak.evaluate_parity_metric("m", diff, margin=1.0, cliffs_delta_threshold=-2.0)


def test_design_and_detection_and_aggressor_and_misc_validation():
    # design.py
    for fn in (ak.bias_margin, ak.loa_margin):
        for bad_n in (1, 0, -5, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="n must be"):
                fn(bad_n)
        for bad_conf in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="confidence"):
                fn(10, confidence=bad_conf)
    with pytest.raises(ValueError, match="k must be"):
        ak.loa_margin(10, k=-1.0)
    with pytest.raises(ValueError, match="k must be"):
        ak.loa_margin(10, k=float("nan"))
    with pytest.raises(ValueError, match="overflowed"):
        ak.sample_size_paired_non_inferiority(1.0, sigma=1e200)
    # Matching huge scales compute cleanly without spurious intermediate overflow.
    assert ak.sample_size_paired_non_inferiority(1e200, sigma=1e200) == ak.sample_size_paired_non_inferiority(1.0, sigma=1.0)
    with pytest.raises(ValueError, match="n_analyzable"):
        ak.sample_size_for_attrition(True, 0.1)  # type: ignore[arg-type]

    # detection.py
    with pytest.raises(ValueError, match="alpha \\+ beta"):
        ak.detection_capability(1.0, 0.0, alpha=0.5, beta=0.5)
    with pytest.raises(ValueError, match="alpha \\+ beta"):
        ak.detection_capability(1.0, 0.0, alpha=0.7, beta=0.6)
    with pytest.raises(ValueError, match="alpha and beta"):
        ak.detection_capability(1.0, 0.0, alpha=0.0)
    with pytest.raises(ValueError, match="alpha and beta"):
        ak.detection_capability(1.0, 0.0, beta=1.0)
    with pytest.raises(ValueError, match="z_0 must be finite"):
        ak.detection_capability(1.0, float("nan"))
    with pytest.raises(ValueError, match="mu_0 must be finite"):
        ak.detection_capability(1.0, 0.0, mu_0=float("inf"))
    with pytest.raises(ValueError, match="m must be"):
        ak.detection_capability(1.0, 0.0, m=True)  # type: ignore[arg-type]

    # aggressor.py: n_gated == 0 yields NaN false_alarm_rate (not misleading 0.0)
    res = ak.aggressor_metrics(n_total=200, n_gated=0, n_false_alarms=0)
    assert math.isnan(res.false_alarm_rate)
    assert res.total_false_alarm_rate == 0.0
    assert res.upper_bound == 1.0
    assert res.total_upper_bound == pytest.approx(ak.zero_event_bound(200))
    with pytest.raises(ValueError, match="between 0 and n_total"):
        ak.aggressor_metrics(n_total=10, n_gated=12, n_suppressed=-2)
    with pytest.raises(ValueError, match="missing values"):
        ak.evaluate_aggressor(np.array([True, None], dtype=object), [False, True])

    # Misc Round 2 guards
    with pytest.raises(ValueError, match="missing"):
        codes_for(np.array(["2025-01-01", "NaT"], dtype="datetime64[ns]"), 2)
    with pytest.raises(ValueError, match="non-finite"):
        ak.variance_components(np.array([1.0, float("nan")]), np.array([0, 1]))
    with pytest.raises(ValueError, match="1-dimensional"):
        ak.cluster_bootstrap(np.array(1.0), np.array([0]), lambda d, c: {"m": 0.0})
    with pytest.raises(ValueError, match="n_boot"):
        ak.cluster_bootstrap(np.array([1.0, 2.0]), np.array([0, 1]), lambda d, c: {"m": 0.0}, n_boot=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="margin"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=float("inf"))
    with pytest.raises(ValueError, match="n must be"):
        ak.exact_loa_ci(0.0, 1.0, True, 1.96, 0.95)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_current_subjects"):
        ak.predecessor_power_prior(np.array([1.0, 2.0]), float("nan"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="margin"):
        ak.paired_cliffs_delta(np.array([1.0, 2.0]), np.array([0.0, 1.0]), margin=float("inf"))


def test_agreement_table_deduplicates_small_n_warnings():
    rng = np.random.default_rng(3001)
    subject = np.repeat(np.arange(12), 4)
    ref = rng.uniform(60.0, 100.0, subject.size)
    df = pd.DataFrame({
        "subject": subject,
        "reference": ref,
        "device": ref + rng.normal(0.5, 1.2, subject.size),
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ak.agreement_table(df, device="device", reference="reference", subject="subject", n_boot=50, seed=0)
    boot_warns = [w for w in caught if "cluster bootstrap" in str(w.message).lower()]
    assert len(boot_warns) == 1

    # Multiple small-N subgroups emit ONE consolidated warning, not 2 * K.
    df_multi = pd.DataFrame({
        "group": ["g1"] * (10 * 3) + ["g2"] * (14 * 3) + ["g3"] * (18 * 3),
        "subject": np.concatenate([
            np.repeat(np.arange(10), 3),
            np.repeat(np.arange(10, 24), 3),
            np.repeat(np.arange(24, 42), 3),
        ]),
        "reference": rng.uniform(60.0, 100.0, 42 * 3),
    })
    df_multi["device"] = df_multi["reference"] + rng.normal(0.2, 1.0, len(df_multi))
    with warnings.catch_warnings(record=True) as caught_multi:
        warnings.simplefilter("always")
        ak.agreement_table(
            df_multi, device="device", reference="reference", subject="subject", by="group", n_boot=50, seed=0
        )
    boot_warns_multi = [w for w in caught_multi if "cluster bootstrap" in str(w.message).lower()]
    assert len(boot_warns_multi) == 1
    assert "N = 10-18" in str(boot_warns_multi[0].message)

    # Caller ignore filter is respected (never overridden by internal simplefilter("always")).
    with warnings.catch_warnings(record=True) as caught_ignored:
        warnings.simplefilter("ignore")
        ak.agreement_table(df, device="device", reference="reference", subject="subject", n_boot=50, seed=0)
    assert not [w for w in caught_ignored if "cluster bootstrap" in str(w.message).lower()]


def test_bayes_exhaustive_input_validation():
    good_d = np.array([0.1, -0.2, 0.4, 0.3, -0.1, 0.5])
    good_s = np.array([0, 0, 1, 1, 2, 2])

    # Diffs and subjects errors
    for bad_d, bad_s, pat in [
        ([], [], "empty"),
        ([0.1, np.nan, 0.2, 0.3], [0, 0, 1, 1], "missing"),
        ([0.1, np.inf, 0.2, 0.3], [0, 0, 1, 1], "non-finite"),
        (np.ones((2, 3)), good_s, "1-dimensional"),
        (good_d, np.ones((2, 3)), "1-dimensional"),
        ([0.1, 0.2, 0.3], [0, 1], "same length"),
        ([0.1, 0.2, 0.3], [0, 0, 0], "two subjects"),
        ([0.1, 0.2, 0.3], [0, 1, 2], "repeated observations"),
        ([0.0, 0.0, 0.0, 0.0], [0, 0, 1, 1], "prior_scale"),
        (good_d, np.array(["a", np.nan, "b", "b", "c", "c"], dtype=object), "missing"),
        (good_d, np.array([1, 1, "a", "a", 2, 2], dtype=object), "unorderable"),
        (good_d, pd.Series(["a", pd.NA, "b", "b", "c", "c"], dtype="string"), "missing"),
        (good_d, np.array(["2025-01-01", "2025-01-01", "NaT", "2025-01-02", "2025-01-03", "2025-01-03"], dtype="datetime64[ns]"), "missing"),
    ]:
        with pytest.raises(ValueError, match=pat):
            ak_bayes._validate_inputs(bad_d, bad_s, family="normal", k=1.96, prior_scale=None)

    # Constant diff IS valid when explicit positive prior_scale is supplied.
    _, codes, labels, scale = ak_bayes._validate_inputs(
        [0.0, 0.0, 0.0, 0.0], [0, 0, 1, 1], family="normal", k=1.96, prior_scale=1.0
    )
    assert len(labels) == 2 and scale == 1.0 and codes.tolist() == [0, 0, 1, 1]

    # Config parameters
    for bad_family in ("laplace", "", "Normal"):
        with pytest.raises(ValueError, match="family"):
            ak_bayes._validate_inputs(good_d, good_s, family=bad_family, k=1.96, prior_scale=None)
    for bad_k in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="k must be"):
            ak_bayes._validate_inputs(good_d, good_s, family="normal", k=bad_k, prior_scale=None)
    for bad_scale in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="prior_scale"):
            ak_bayes._validate_inputs(good_d, good_s, family="normal", k=1.96, prior_scale=bad_scale)

    # Sampler hyperparameters fail fast even without PyMC installed.
    for bad_kwargs, pat in [
        ({"draws": 0}, "draws"),
        ({"draws": 1.5}, "draws"),
        ({"draws": True}, "draws"),
        ({"tune": -1}, "tune"),
        ({"tune": True}, "tune"),
        ({"target_accept": 0.0}, "target_accept"),
        ({"target_accept": 1.0}, "target_accept"),
        ({"target_accept": float("nan")}, "target_accept"),
        ({"target_accept": True}, "target_accept"),
        ({"prior_draws": 0}, "prior_draws"),
    ]:
        with pytest.raises(ValueError, match=pat):
            ak_bayes.fit_bayesian_bland_altman(good_d, good_s, **bad_kwargs)

    # summarize_bayesian_ba validates hdi_prob, family, k before importing ArviZ.
    for bad_hdi in (0.0, 1.0, -0.5, 1.2, float("nan")):
        with pytest.raises(ValueError, match="hdi_prob"):
            ak_bayes.summarize_bayesian_ba(None, hdi_prob=bad_hdi)
    with pytest.raises(ValueError, match="family"):
        ak_bayes.summarize_bayesian_ba(None, family="cauchy")
    with pytest.raises(ValueError, match="k must be"):
        ak_bayes.summarize_bayesian_ba(None, k=0.0)


# ---------------------------------------------------------------------------
# 2. Randomized fuzzing (120 ugly cases across all agreekit.__all__ + bayes)
# ---------------------------------------------------------------------------


def _make_fuzz_case(rng: np.random.Generator, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]:
    regime = [
        "tiny_scale",
        "huge_scale",
        "mixed_sign",
        "discrete_int",
        "exact_ties",
        "heavy_outliers",
        "extreme_imbalance",
        "ms_between_lt_within",
        "negative_corr",
        "identical_devices",
    ][idx % 10]

    if regime == "extreme_imbalance":
        sizes = np.array([1, 1, 1, 50], dtype=int)
    else:
        n_subj = int(rng.integers(3, 18))
        sizes = rng.integers(2, 8, size=n_subj)
    subject = np.repeat(np.arange(sizes.size), sizes)
    n = subject.size

    if regime == "tiny_scale":
        scale = 1e-8
        ref = rng.uniform(0.5, 5.0, n) * scale
        diff = (rng.normal(0.1, 0.3, sizes.size)[subject] + rng.normal(0.0, 0.2, n)) * scale
    elif regime == "huge_scale":
        scale = 1e8
        ref = rng.uniform(0.5, 5.0, n) * scale
        diff = (rng.normal(-0.05, 0.2, sizes.size)[subject] + rng.normal(0.0, 0.15, n)) * scale
    elif regime == "mixed_sign":
        scale = float(10.0 ** rng.uniform(-3, 3))
        ref = rng.normal(0.0, 2.0, n) * scale
        diff = (rng.normal(0.0, 0.8, sizes.size)[subject] + rng.normal(0.0, 0.6, n)) * scale
    elif regime == "discrete_int":
        scale = 1.0
        ref = rng.integers(-20, 100, n).astype(float)
        diff = rng.integers(-3, 4, n).astype(float)
        if np.ptp(diff) == 0:
            diff[0] += 1.0
    elif regime == "exact_ties":
        scale = 1.0
        ref = rng.choice([10.0, 20.0, 30.0], n)
        diff = rng.choice([-1.0, 0.0, 1.0], n)
    elif regime == "heavy_outliers":
        scale = 1.0
        ref = rng.uniform(50.0, 150.0, n)
        diff = rng.normal(0.0, 1.0, n)
        spikes = rng.choice(n, max(1, n // 10), replace=False)
        diff[spikes] += rng.choice([-50.0, 50.0], spikes.size)
    elif regime == "extreme_imbalance":
        scale = 1.0
        ref = rng.uniform(10.0, 100.0, n)
        diff = rng.normal(0.2, 1.5, sizes.size)[subject] + rng.normal(0.0, 0.8, n)
    elif regime == "ms_between_lt_within":
        scale = 1.0
        ref = rng.uniform(10.0, 50.0, n)
        # Force identical subject means -> MS_between = 0 < MS_within.
        raw = rng.normal(0.0, 2.0, n)
        means = np.bincount(subject, weights=raw) / sizes
        diff = raw - means[subject]
        if np.ptp(diff) == 0:
            diff[0], diff[1] = -1.0, 1.0
    elif regime == "negative_corr":
        scale = 1.0
        ref = rng.uniform(1.0, 100.0, n)
        dev = -ref + rng.normal(0.0, 2.0, n)
        diff = dev - ref
    else:  # identical_devices
        scale = float(10.0 ** rng.uniform(-4, 4))
        ref = rng.uniform(1.0, 100.0, n) * scale
        diff = np.zeros(n)

    dev = ref + diff
    return ref, dev, diff, subject, scale, regime


def test_fuzz_120_ugly_cases_zero_silent_nan_or_crash():
    rng = np.random.default_rng(FUZZ_SEED)
    exercised: set[str] = set()

    for idx in range(120):
        ref, dev, diff, subject, scale, regime = _make_fuzz_case(rng, idx)
        margin = max(1e-12, 2.0 * scale)
        codes = codes_for(subject, diff.size)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)

            vc = ak.variance_components(diff, codes)
            exercised.add("variance_components")
            assert math.isfinite(vc.mean)
            assert math.isfinite(vc.var_between) and vc.var_between >= 0.0
            assert math.isfinite(vc.var_within) and vc.var_within >= 0.0
            assert math.isfinite(vc.var_total) and vc.var_total >= 0.0
            assert math.isfinite(vc.var_mean) and vc.var_mean >= 0.0
            if vc.var_total > 0.0:
                assert 0.0 <= vc.icc <= 1.0
                assert vc.n_effective > 0.0
            else:
                assert math.isnan(vc.icc) and math.isnan(vc.n_effective)

            ba = ak.bland_altman(diff, subject, n_boot=40, seed=idx)
            exercised.add("bland_altman")
            assert math.isfinite(ba.bias) and math.isfinite(ba.sd) and ba.sd >= 0.0
            assert ba.bias_ci[0] <= ba.bias <= ba.bias_ci[1]
            assert ba.loa_lower <= ba.bias <= ba.loa_upper
            assert ba.loa_lower_ci[0] <= ba.loa_lower_ci[1]
            assert ba.loa_upper_ci[0] <= ba.loa_upper_ci[1]
            assert all(math.isfinite(v) for v in (*ba.bias_ci, *ba.loa_lower_ci, *ba.loa_upper_ci))

            lo_ci, hi_ci = ak.exact_loa_ci(ba.bias, ba.sd, vc.n_subjects, 1.96, 0.95)
            exercised.add("exact_loa_ci")
            assert lo_ci[0] <= lo_ci[1] and hi_ci[0] <= hi_ci[1]

            eq = ak.tost(diff, margin=margin, subject=subject)
            exercised.add("tost")
            assert math.isfinite(eq.p_value) and 0.0 <= eq.p_value <= 1.0
            assert eq.ci[0] <= eq.ci[1]

            assur = ak.bayesian_assurance(diff, margin=margin, subject=subject, prior_variance=max(1e6, scale**2))
            exercised.add("bayesian_assurance")
            assert math.isfinite(assur) and 0.0 <= assur <= 1.0

            pmu, pvar = ak.predecessor_power_prior(diff, n_current_subjects=10, subject=subject)
            exercised.add("predecessor_power_prior")
            assert math.isfinite(pmu) and math.isfinite(pvar) and pvar > 0.0

            boot = ak.cluster_bootstrap(
                diff, codes, lambda d, _c: {"m": float(d.mean())}, n_boot=30, seed=idx
            )
            exercised.add("cluster_bootstrap")
            assert boot["m"][0] <= boot["m"][1] and all(math.isfinite(x) for x in boot["m"])

            cd = ak.paired_cliffs_delta(dev, ref, margin=0.1 * scale, subject=subject, n_boot=30, seed=idx)
            exercised.add("paired_cliffs_delta")
            assert -1.0 <= cd.delta <= 1.0 and cd.ci_low <= cd.ci_high
            assert cd.p_pos + cd.p_neg + cd.p_tie == pytest.approx(1.0)

            em = ak.error_metrics(diff, ref, percentiles=(0.5, 0.95), within=(margin,))
            exercised.add("error_metrics")
            assert all(math.isfinite(v) and v >= 0.0 for v in em.values())

            df = pd.DataFrame({"subject": subject, "reference": ref, "device": dev})
            tbl = ak.agreement_table(
                df, device="device", reference="reference", subject="subject", n_boot=25, seed=idx, min_subjects=2
            )
            exercised.add("agreement_table")
            assert np.all(np.isfinite(tbl["estimate"]))
            txt = ak.methods_text(tbl)
            exercised.add("methods_text")
            assert "Bland & Altman" in txt

            # Variance function & Sadler on non-constant cases (identical devices raise cleanly).
            bp = ak.breusch_pagan_test(diff, ref)
            exercised.add("breusch_pagan_test")
            assert math.isfinite(bp.statistic) and bp.statistic >= 0.0 and 0.0 <= bp.p_value <= 1.0

            if regime == "identical_devices":
                with pytest.raises(ValueError, match="zero variance"):
                    ak.fit_variance_function(diff, ref, model="rocke_lorenzato")
            else:
                fit = ak.fit_variance_function(diff, ref, model="rocke_lorenzato")
                exercised.add("fit_variance_function")
                assert np.all(np.isfinite(fit.params))
                assert np.all(np.isfinite(fit.covariance))
                sadler = ak.sadler_bland_altman(ref, dev, model="rocke_lorenzato", subject=subject, n_grid=15)
                exercised.add("sadler_bland_altman")
                finite_sd = sadler.sd[np.isfinite(sadler.sd)]
                assert np.all(finite_sd >= 0.0)
                valid_env = np.isfinite(sadler.loa_lower) & np.isfinite(sadler.loa_upper)
                assert np.all(sadler.loa_lower[valid_env] <= sadler.loa_upper[valid_env])

            # Categorical, design, detection, aggressor, scorecard on representative subsets.
            if idx < 10:
                cdf = pd.DataFrame({
                    "subject": subject,
                    "ref": rng.choice(["A", "B"], diff.size),
                    "dev": rng.choice(["A", "B"], diff.size),
                })
                cm = ak.confusion_matrix(cdf, device="dev", reference="ref")
                exercised.add("confusion_matrix")
                assert int(cm.to_numpy().sum()) == diff.size
                ct = ak.classification_table(cdf, device="dev", reference="ref", subject="subject", n_boot=25, seed=idx, min_subjects=2)
                exercised.add("classification_table")
                assert np.all(np.isfinite(ct["estimate"]) | np.isnan(ct["estimate"]))

                bm = ak.bias_margin(max(2, vc.n_subjects))
                lm = ak.loa_margin(max(2, vc.n_subjects))
                exercised.update({"bias_margin", "loa_margin"})
                assert math.isfinite(bm) and bm > 0 and math.isfinite(lm) and lm > 0

                ss = ak.sample_size_paired_non_inferiority(margin=margin, sigma_pair=max(1e-9, ba.sd if ba.sd > 0 else scale))
                ss_a = ak.sample_size_for_attrition(ss, [0.1, 0.2])
                exercised.update({"sample_size_paired_non_inferiority", "sample_size_for_attrition"})
                assert ss >= 2 and ss_a >= ss

                det = ak.detection_capability(max(1e-12, ba.sd**2 if ba.sd > 0 else scale**2), float(np.mean(ref)))
                det_c = ak.detection_curve(max(1e-12, ba.sd**2 if ba.sd > 0 else scale**2), [0.0, 1.0])
                exercised.update({"detection_capability", "detection_curve"})
                assert math.isfinite(det.x_d) and len(det_c) == 2

                zeb = ak.zero_event_bound(diff.size)
                cp = ak.clopper_pearson_upper(0, diff.size)
                am = ak.aggressor_metrics(diff.size, n_gated=diff.size, n_false_alarms=0)
                ea = ak.evaluate_aggressor(np.ones(diff.size, dtype=bool), np.zeros(diff.size, dtype=bool))
                exercised.update({"zero_event_bound", "clopper_pearson_upper", "aggressor_metrics", "evaluate_aggressor"})
                assert zeb == pytest.approx(cp) and am.upper_bound == pytest.approx(ea.upper_bound)

                kpi = ak.evaluate_kpi("rmse", em["rmse"], margin, operator="<=")
                parity = ak.evaluate_parity_metric("diff", diff, margin=margin, subject=subject, n_boot=25, seed=idx)
                sc = ak.launch_readiness_scorecard([kpi], [parity])
                exercised.update({"evaluate_kpi", "evaluate_parity_metric", "launch_readiness_scorecard"})
                assert isinstance(sc.quadrant, ak.Quadrant)

    # Confirm EVERY public function in agreekit.__all__ was exercised!
    public_callables = {name for name in ak.__all__ if inspect.isfunction(getattr(ak, name))}
    assert public_callables.issubset(exercised), f"untested callables: {public_callables - exercised}"

    # Also fuzz the remaining variance-function models on positive-u non-constant regimes.
    for vf_model in ("linear", "power", "turning_point", "constant_cv"):
        ref_pos = rng.uniform(1.0, 20.0, 120)
        d_pos = rng.normal(0.0, 0.2 + 0.05 * ref_pos)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fit_m = ak.fit_variance_function(d_pos, ref_pos, model=vf_model)
            sadler_m = ak.sadler_bland_altman(ref_pos, ref_pos + d_pos, model=vf_model, n_grid=20)
        assert np.all(np.isfinite(fit_m.params))
        assert np.all(np.isfinite(fit_m.covariance))
        valid_m = np.isfinite(sadler_m.sd)
        assert np.any(valid_m) and np.all(sadler_m.sd[valid_m] >= 0.0)

    # Confirm agreekit.bayes validation also runs cleanly under fuzz seed.
    ref, dev, diff, subject, _, _ = _make_fuzz_case(rng, 0)
    _, b_codes, b_labels, b_scale = ak_bayes._validate_inputs(
        diff, subject, family="student_t", k=1.96, prior_scale=None
    )
    assert len(b_labels) >= 2 and b_scale > 0 and b_codes.size == diff.size


# ---------------------------------------------------------------------------
# 3. Independent from-scratch mathematical cross-checks
# ---------------------------------------------------------------------------


def test_crosscheck_variance_components_vs_hand_anova():
    rng = np.random.default_rng(4001)
    sizes = [1, 2, 5, 3, 9, 4, 2]
    subject = np.repeat(np.arange(len(sizes)), sizes)
    diff = rng.normal(1.2, 2.0, len(sizes))[subject] + rng.normal(0.0, 0.7, subject.size)

    # Hand-coded unbalanced one-way random-effects ANOVA (Bland & Altman 2007).
    groups = [diff[subject == i] for i in range(len(sizes))]
    n_k = [g.size for g in groups]
    n_tot = sum(n_k)
    k = len(groups)
    grand_mean = sum(float(v) for v in diff) / n_tot
    group_means = [sum(float(v) for v in g) / len(g) for g in groups]
    ss_between = sum(nk * (mk - grand_mean) ** 2 for nk, mk in zip(n_k, group_means))
    ss_within = sum((float(v) - mk) ** 2 for g, mk in zip(groups, group_means) for v in g)
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_tot - k)
    n0 = (n_tot - sum(nk * nk for nk in n_k) / n_tot) / (k - 1)
    var_between = max((ms_between - ms_within) / n0, 0.0)
    var_total = var_between + ms_within
    var_mean = var_between * sum(nk * nk for nk in n_k) / (n_tot * n_tot) + ms_within / n_tot
    icc = var_between / var_total

    vc = ak.variance_components(diff, codes_for(subject, diff.size))
    assert vc.mean == pytest.approx(grand_mean, rel=1e-12)
    assert vc.var_between == pytest.approx(var_between, rel=1e-12)
    assert vc.var_within == pytest.approx(ms_within, rel=1e-12)
    assert vc.var_total == pytest.approx(var_total, rel=1e-12)
    assert vc.var_mean == pytest.approx(var_mean, rel=1e-12)
    assert vc.icc == pytest.approx(icc, rel=1e-12)


def test_crosscheck_clopper_pearson_and_zero_event_vs_beta_ppf():
    for confidence in (0.90, 0.95, 0.99):
        for n in (1, 10, 50, 1000, 100000):
            ref_zero = float(stats.beta.ppf(confidence, 1, n))
            assert ak.zero_event_bound(n, confidence=confidence, method="exact") == pytest.approx(
                ref_zero, rel=1e-12
            )
            assert ak.clopper_pearson_upper(0, n, confidence=confidence) == pytest.approx(
                ref_zero, rel=1e-12
            )
            for k in (1, min(5, n - 1)):
                if k < n:
                    ref_k = float(stats.beta.ppf(confidence, k + 1, n - k))
                    assert ak.clopper_pearson_upper(k, n, confidence=confidence) == pytest.approx(
                        ref_k, rel=1e-14
                    )


def test_crosscheck_paired_cliffs_delta_vs_bruteforce_loop():
    rng = np.random.default_rng(4002)
    a = rng.normal(0.3, 1.5, 40)
    b = rng.normal(0.0, 1.5, 40)
    for margin in (0.0, 0.25, 1.0):
        # Independent pure-Python paired dominance loop.
        pos = neg = ties = 0
        for ai, bi in zip(a, b):
            d = float(ai - bi)
            if d > margin:
                pos += 1
            elif d < -margin:
                neg += 1
            else:
                ties += 1
        expected = (pos - neg) / len(a)
        res = ak.paired_cliffs_delta(a, b, margin=margin, n_boot=0)
        assert res.n_pos == pos and res.n_neg == neg and res.n_ties == ties
        assert res.delta == pytest.approx(expected, abs=1e-15)

    # Confirm distinction from unpaired O(n^2) all-pairs Cliff's delta when pairing is correlated.
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 1.0, 2.0, 3.0])  # paired diff = +1 always -> paired delta = +1.0
    unpaired_sum = sum((1 if xi > yi else (-1 if xi < yi else 0)) for xi in x for yi in y)
    unpaired_delta = unpaired_sum / (len(x) * len(y))
    assert ak.paired_cliffs_delta(x, y, margin=0.0, n_boot=0).delta == pytest.approx(1.0)
    assert unpaired_delta == pytest.approx(7 / 16)


def test_crosscheck_bayesian_assurance_vs_monte_carlo():
    rng = np.random.default_rng(4003)
    subject = np.repeat(np.arange(20), 3)
    diff = rng.normal(0.25, 0.9, 20)[subject] + rng.normal(0.0, 0.5, subject.size)
    vc = ak.variance_components(diff, codes_for(subject, diff.size))
    margin = 0.8

    for prior_mean, prior_var in ((0.0, float("inf")), (-0.3, 1.5)):
        tau_0 = 0.0 if math.isinf(prior_var) else 1.0 / prior_var
        tau_data = 1.0 / vc.var_mean
        var_post = 1.0 / (tau_0 + tau_data)
        mu_post = var_post * (tau_0 * prior_mean + tau_data * vc.mean)
        se_post = math.sqrt(var_post)
        df = vc.n_subjects - 1

        draws = mu_post + se_post * rng.standard_t(df, size=300_000)
        mc_gt = float(np.mean(draws > -margin))
        mc_se_gt = math.sqrt(mc_gt * (1.0 - mc_gt) / draws.size)
        mc_lt = float(np.mean(draws < margin))
        mc_se_lt = math.sqrt(mc_lt * (1.0 - mc_lt) / draws.size)

        got_gt = ak.bayesian_assurance(
            diff, margin, subject=subject, prior_mean=prior_mean, prior_variance=prior_var, alternative="greater"
        )
        got_lt = ak.bayesian_assurance(
            diff, margin, subject=subject, prior_mean=prior_mean, prior_variance=prior_var, alternative="less"
        )
        assert abs(got_gt - mc_gt) <= 4.0 * mc_se_gt
        assert abs(got_lt - mc_lt) <= 4.0 * mc_se_lt


def test_crosscheck_breusch_pagan_vs_direct_ols_auxiliary_regression():
    rng = np.random.default_rng(4004)
    u = rng.uniform(1.0, 10.0, 500)
    d = rng.normal(0.0, 0.2 + 0.15 * u)

    # Direct normal-equations OLS of normalized squared residuals g = h^2 / mean(h^2) on [1, u].
    h = d - d.mean()
    g = h**2 / np.mean(h**2)
    X = np.column_stack([np.ones(u.size), u])
    beta = np.linalg.solve(X.T @ X, X.T @ g)
    g_hat = X @ beta
    ss_reg = float(np.sum((g_hat - g.mean()) ** 2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    r2 = ss_reg / ss_tot
    expected_chi2 = ss_reg / 2.0
    # Under Gaussianity mean((g-1)^2) ~ 2, so expected_chi2 tracks Koenker's n * R^2 closely.
    koenker_nr2 = u.size * r2

    # Exact classical Gaussian Breusch-Pagan match on heteroscedastic alternative.
    bp = ak.breusch_pagan_test(d, u)
    assert bp.statistic == pytest.approx(expected_chi2, rel=1e-12)
    assert bp.p_value == pytest.approx(float(stats.chi2.sf(expected_chi2, 1)), rel=1e-12)
    assert koenker_nr2 > 0.0 and r2 > 0.0

    # Under the homoscedastic Gaussian null, mean((g-1)^2) ~ 2 so SS_reg/2 tracks Koenker n*R^2.
    d_null = rng.normal(0.0, 1.0, 2000)
    u_null = rng.uniform(1.0, 10.0, 2000)
    h_n = d_null - d_null.mean()
    g_n = h_n**2 / np.mean(h_n**2)
    Xn = np.column_stack([np.ones(u_null.size), u_null])
    bn = np.linalg.solve(Xn.T @ Xn, Xn.T @ g_n)
    ss_reg_n = float(np.sum((Xn @ bn - g_n.mean()) ** 2))
    ss_tot_n = float(np.sum((g_n - g_n.mean()) ** 2))
    koenker_null = u_null.size * (ss_reg_n / ss_tot_n)
    bp_null = ak.breusch_pagan_test(d_null, u_null)
    assert bp_null.statistic == pytest.approx(ss_reg_n / 2.0, rel=1e-12)
    assert abs(bp_null.statistic - koenker_null) / max(1e-6, koenker_null) < 0.15
