"""Comprehensive adversarial ("aggressor") pressure tests across all core agreekit modules."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import agreekit as ak
from agreekit.variance import codes_for, variance_components


def _clustered_diff(
    rng: np.random.Generator,
    sizes: list[int] | np.ndarray,
    *,
    bias: float = 0.5,
    sd_between: float = 1.2,
    sd_within: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(sizes, dtype=int)
    subject = np.repeat(np.arange(counts.size), counts)
    effect = rng.normal(0.0, sd_between, counts.size)[subject]
    diff = bias + effect + rng.normal(0.0, sd_within, subject.size)
    return diff, subject


# ---------------------------------------------------------------------------
# 1. Runtime guardrail warnings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_subjects", [2, 8, 20, 29])
def test_cluster_bootstrap_warns_below_30_subjects(n_subjects: int):
    rng = np.random.default_rng(100 + n_subjects)
    diff, subject = _clustered_diff(rng, [3] * n_subjects)
    codes = codes_for(subject, diff.size)
    with pytest.warns(UserWarning, match=r"N = \d+ subjects \(< 30\).*73-86%.*fit_bayesian_bland_altman"):
        ak.cluster_bootstrap(
            diff,
            codes,
            lambda d, _c: {"mean": float(d.mean())},
            n_boot=100,
            seed=0,
        )


@pytest.mark.parametrize("n_subjects", [30, 40])
def test_cluster_bootstrap_no_small_n_warning_at_or_above_30(n_subjects: int):
    rng = np.random.default_rng(200 + n_subjects)
    diff, subject = _clustered_diff(rng, [3] * n_subjects)
    codes = codes_for(subject, diff.size)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ak.cluster_bootstrap(
            diff,
            codes,
            lambda d, _c: {"mean": float(d.mean())},
            n_boot=100,
            seed=0,
        )
    assert not [w for w in caught if issubclass(w.category, UserWarning)]


def test_bland_altman_exact_small_n_does_not_emit_bootstrap_warning():
    rng = np.random.default_rng(12)
    diff = rng.normal(0.0, 1.0, 12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ba = ak.bland_altman(diff)
    assert ba.loa_ci_method == "exact"
    assert not [w for w in caught if "cluster bootstrap" in str(w.message).lower()]


def test_bland_altman_kurtosis_warning_boundaries():
    rng = np.random.default_rng(7)
    # Normal data with n >= 20 should not warn.
    normal_diff = rng.normal(0.0, 1.0, 60)
    assert stats.kurtosis(normal_diff, fisher=True, bias=False) < 3.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ak.bland_altman(normal_diff)
    assert not [w for w in caught if "kurtosis" in str(w.message).lower()]

    # Heavy-tailed / outlier data with n = 19 (< 20) should not trigger kurtosis warning.
    short_heavy = np.concatenate([np.zeros(18), [10.0]])
    assert stats.kurtosis(short_heavy, fisher=True, bias=False) > 3.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ak.bland_altman(short_heavy)
    assert not [w for w in caught if "kurtosis" in str(w.message).lower()]

    # Heavy-tailed data with n = 20 should trigger the kurtosis warning with BIDMC citation.
    n20_heavy = np.concatenate([np.zeros(19), [10.0]])
    assert stats.kurtosis(n20_heavy, fisher=True, bias=False) > 3.0
    with pytest.warns(UserWarning, match=r"Excess kurtosis.*BIDMC.*1,069.*student_t"):
        ak.bland_altman(n20_heavy)


def test_bland_altman_small_n_clustered_emits_single_bootstrap_warning():
    rng = np.random.default_rng(15)
    diff, subject = _clustered_diff(rng, [4] * 12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ak.bland_altman(diff, subject, n_boot=100, seed=0)
    boot_warnings = [w for w in caught if "cluster bootstrap" in str(w.message).lower()]
    assert len(boot_warnings) == 1


# ---------------------------------------------------------------------------
# 2. Tiny / degenerate N & extreme imbalance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_subjects", [2, 3, 5, 8, 12])
def test_tiny_n_repeated_measures_finite_and_ordered(n_subjects: int):
    rng = np.random.default_rng(300 + n_subjects)
    diff, subject = _clustered_diff(rng, [3] * n_subjects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ba = ak.bland_altman(diff, subject, n_boot=200, seed=0)
        eq = ak.tost(diff, margin=5.0, subject=subject)
        assur = ak.bayesian_assurance(diff, margin=5.0, subject=subject)
        cd = ak.paired_cliffs_delta(
            diff, np.zeros_like(diff), subject=subject, n_boot=200, seed=0
        )
        parity = ak.evaluate_parity_metric(
            "hr", diff, margin=5.0, subject=subject, n_boot=200, seed=0
        )
    vc = ba.components
    assert vc.n_subjects == n_subjects
    assert math.isfinite(ba.bias) and math.isfinite(ba.sd)
    assert ba.bias_ci[0] <= ba.bias <= ba.bias_ci[1]
    assert ba.loa_lower <= ba.bias <= ba.loa_upper
    assert ba.loa_lower_ci[0] <= ba.loa_lower_ci[1]
    assert ba.loa_upper_ci[0] <= ba.loa_upper_ci[1]
    assert 0.0 <= vc.icc <= 1.0
    assert 0.0 <= eq.p_value <= 1.0
    assert 0.0 <= assur <= 1.0
    assert -1.0 <= cd.delta <= 1.0 and cd.ci_low <= cd.ci_high
    assert math.isfinite(parity.diff_mean)


def test_extreme_cluster_imbalance():
    rng = np.random.default_rng(401)
    # 9 singleton subjects + 1 dominant subject with 25 repeated rows.
    sizes = [1] * 9 + [25]
    diff, subject = _clustered_diff(rng, sizes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ba = ak.bland_altman(diff, subject, n_boot=300, seed=0)
        eq = ak.tost(diff, margin=4.0, subject=subject)
        cd = ak.paired_cliffs_delta(
            diff, np.zeros_like(diff), subject=subject, n_boot=300, seed=0
        )
    vc = ba.components
    assert vc.n_subjects == 10
    assert vc.n_obs == 34
    assert vc.var_between >= 0.0 and vc.var_within >= 0.0
    assert 0.0 <= vc.icc <= 1.0
    assert 1.0 < vc.n_effective <= vc.n_obs
    assert all(math.isfinite(x) for x in (*ba.bias_ci, *ba.loa_lower_ci, *ba.loa_upper_ci))
    assert math.isfinite(eq.p_value)
    assert -1.0 <= cd.delta <= 1.0


@pytest.mark.parametrize("n_subjects", [2, 3, 5, 8, 12])
def test_all_singletons_match_exact_path(n_subjects: int):
    rng = np.random.default_rng(500 + n_subjects)
    diff = rng.normal(0.3, 1.1, n_subjects)
    subject = np.arange(n_subjects)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ba = ak.bland_altman(diff, subject)
    assert ba.loa_ci_method == "exact"
    assert ba.components.var_within == 0.0
    assert ba.components.icc == pytest.approx(1.0)
    assert ba.components.n_effective == pytest.approx(n_subjects)
    assert ba.loa_lower_ci[0] < ba.loa_lower < ba.loa_lower_ci[1]
    assert ba.loa_upper_ci[0] < ba.loa_upper < ba.loa_upper_ci[1]
    assert not [w for w in caught if "cluster bootstrap" in str(w.message).lower()]


# ---------------------------------------------------------------------------
# 3. Constant / zero-variance / identical devices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, 0.1, -2.5, 1e6 + 0.1])
@pytest.mark.parametrize("clustered", [False, True])
def test_constant_differences_no_div_zero_or_silent_nan(value: float, clustered: bool):
    n_obs = 24
    diff = np.full(n_obs, value)
    subject = np.repeat(np.arange(6), 4) if clustered else None
    u = np.linspace(1.0, 10.0, n_obs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ba = ak.bland_altman(diff, subject, n_boot=100, seed=0)
        eq_inside = ak.tost(diff, margin=abs(value) + 1.0, subject=subject)
        assur = ak.bayesian_assurance(diff, margin=abs(value) + 1.0, subject=subject)
        bp = ak.breusch_pagan_test(diff, u)
        cd = ak.paired_cliffs_delta(diff, diff, subject=subject, n_boot=100, seed=0)
        parity = ak.evaluate_parity_metric(
            "const", diff, margin=abs(value) + 1.0, subject=subject, n_boot=100, seed=0
        )

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert ba.bias == pytest.approx(value, abs=1e-12)
    assert ba.sd == pytest.approx(0.0, abs=1e-12)
    assert ba.loa_lower == pytest.approx(value, abs=1e-12)
    assert ba.loa_upper == pytest.approx(value, abs=1e-12)
    assert all(math.isfinite(x) for x in (*ba.bias_ci, *ba.loa_lower_ci, *ba.loa_upper_ci))
    assert eq_inside.equivalent is True
    assert eq_inside.p_value < 0.05
    assert assur == pytest.approx(1.0)
    assert bp.statistic == pytest.approx(0.0, abs=1e-12)
    assert bp.p_value == pytest.approx(1.0, abs=1e-12)
    assert cd.delta == 0.0 and cd.p_tie == 1.0 and cd.ci == (0.0, 0.0)
    assert parity.frequentist_passed is True
    assert parity.assurance_passed is True
    assert parity.cliffs_delta_passed is (value >= 0.0)
    assert parity.passed is (value >= 0.0)


def test_tost_zero_variance_boundary_and_outside_margin():
    zeros = np.zeros(10)
    eq_in = ak.tost(zeros, margin=1.0)
    assert eq_in.p_value == 0.0 and eq_in.equivalent is True and eq_in.ci == (0.0, 0.0)

    ones = np.ones(10)
    eq_edge = ak.tost(ones, margin=1.0)
    assert eq_edge.p_value == 0.5 and eq_edge.equivalent is False and eq_edge.ci == (1.0, 1.0)

    twos = np.full(10, 2.0)
    eq_out = ak.tost(twos, margin=1.0)
    assert eq_out.p_value == 1.0 and eq_out.equivalent is False and eq_out.ci == (2.0, 2.0)


def test_fit_variance_function_rejects_zero_variance():
    u = np.linspace(1.0, 10.0, 25)
    for const in (np.zeros(25), np.full(25, 1e6 + 0.1)):
        with pytest.raises(ValueError, match="zero variance"):
            ak.fit_variance_function(const, u, model="rocke_lorenzato")
        with pytest.raises(ValueError, match="zero variance"):
            ak.sadler_bland_altman(u, u + const, model="rocke_lorenzato")


# ---------------------------------------------------------------------------
# 4. Extreme outliers / cadence-lock contamination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("contam_frac", [0.05, 0.10])
def test_extreme_outlier_contamination_warns_and_stays_finite(contam_frac: float):
    rng = np.random.default_rng(600 + int(contam_frac * 100))
    n = 200
    diff = rng.normal(0.0, 1.0, n)
    k = int(contam_frac * n)
    idx = rng.choice(n, k, replace=False)
    diff[idx[: k // 2]] += 35.0
    diff[idx[k // 2 :]] -= 40.0
    assert stats.kurtosis(diff, fisher=True, bias=False) > 3.0

    with pytest.warns(UserWarning, match=r"Excess kurtosis.*BIDMC.*student_t"):
        ba = ak.bland_altman(diff)
    assert all(
        math.isfinite(x)
        for x in (
            ba.bias,
            ba.sd,
            ba.loa_lower,
            ba.loa_upper,
            *ba.bias_ci,
            *ba.loa_lower_ci,
            *ba.loa_upper_ci,
        )
    )
    assert ba.loa_lower < ba.bias < ba.loa_upper

    u = np.linspace(50.0, 150.0, n)
    fit = ak.fit_variance_function(diff, u, model="rocke_lorenzato")
    assert np.all(np.isfinite(fit.params))
    assert np.all(np.isfinite(fit.covariance))


# ---------------------------------------------------------------------------
# 5. Negative ANOVA sigma_between^2 (MS_between < MS_within)
# ---------------------------------------------------------------------------


def test_negative_anova_between_variance_clamped():
    # Identical subject means (0) with large within-subject spread.
    diff = np.array([-3.0, 3.0, -2.0, 2.0, -4.0, 4.0, -1.0, 1.0])
    subject = np.repeat(np.arange(4), 2)
    vc = variance_components(diff, codes_for(subject, diff.size))
    assert vc.var_between == 0.0
    assert vc.var_within > 0.0
    assert vc.var_total == pytest.approx(vc.var_within)
    assert math.sqrt(vc.var_total) >= max(math.sqrt(vc.var_between), math.sqrt(vc.var_within))
    assert 0.0 <= vc.icc <= 1.0
    assert vc.icc == 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ba = ak.bland_altman(diff, subject, n_boot=200, seed=0)
    assert ba.sd == pytest.approx(math.sqrt(vc.var_within))
    assert all(math.isfinite(x) for x in (*ba.loa_lower_ci, *ba.loa_upper_ci))


# ---------------------------------------------------------------------------
# 6. Mathematical invariants
# ---------------------------------------------------------------------------


def test_sign_flip_antisymmetry():
    rng = np.random.default_rng(701)
    subject = np.repeat(np.arange(35), 4)
    a = rng.uniform(60.0, 120.0, subject.size)
    b = a + rng.normal(0.8, 1.5, 35)[subject] + rng.normal(0.0, 0.9, subject.size)

    ba_ab = ak.bland_altman(a - b, subject, n_boot=400, seed=7)
    ba_ba = ak.bland_altman(b - a, subject, n_boot=400, seed=7)

    assert ba_ba.bias == pytest.approx(-ba_ab.bias)
    assert ba_ba.bias_ci == pytest.approx((-ba_ab.bias_ci[1], -ba_ab.bias_ci[0]))
    assert ba_ba.loa_lower == pytest.approx(-ba_ab.loa_upper)
    assert ba_ba.loa_upper == pytest.approx(-ba_ab.loa_lower)
    assert ba_ba.loa_lower_ci == pytest.approx((-ba_ab.loa_upper_ci[1], -ba_ab.loa_upper_ci[0]))
    assert ba_ba.loa_upper_ci == pytest.approx((-ba_ab.loa_lower_ci[1], -ba_ab.loa_lower_ci[0]))
    assert ba_ba.components.var_between == pytest.approx(ba_ab.components.var_between)
    assert ba_ba.components.var_within == pytest.approx(ba_ab.components.var_within)
    assert ba_ba.components.var_total == pytest.approx(ba_ab.components.var_total)
    assert ba_ba.components.icc == pytest.approx(ba_ab.components.icc)

    tost_ab = ak.tost(a - b, margin=2.0, subject=subject)
    tost_ba = ak.tost(b - a, margin=2.0, subject=subject)
    assert tost_ba.bias == pytest.approx(-tost_ab.bias)
    assert tost_ba.ci == pytest.approx((-tost_ab.ci[1], -tost_ab.ci[0]))
    assert tost_ba.p_value == pytest.approx(tost_ab.p_value)
    assert tost_ba.equivalent == tost_ab.equivalent

    cd_ab = ak.paired_cliffs_delta(a, b, margin=0.5, subject=subject, n_boot=300, seed=7)
    cd_ba = ak.paired_cliffs_delta(b, a, margin=0.5, subject=subject, n_boot=300, seed=7)
    assert cd_ba.delta == pytest.approx(-cd_ab.delta)
    assert cd_ba.ci == pytest.approx((-cd_ab.ci[1], -cd_ab.ci[0]))

    # Sadler on the symmetric pair-mean axis preserves variance curve and flips bias/LoA.
    s_ab = ak.sadler_bland_altman(b, a, model="linear", u_axis="mean", subject=subject)
    s_ba = ak.sadler_bland_altman(a, b, model="linear", u_axis="mean", subject=subject)
    np.testing.assert_allclose(s_ba.sd, s_ab.sd, rtol=1e-7)
    np.testing.assert_allclose(s_ba.bias, -s_ab.bias, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(s_ba.loa_lower, -s_ab.loa_upper, rtol=1e-7)
    np.testing.assert_allclose(s_ba.loa_upper, -s_ab.loa_lower, rtol=1e-7)


@pytest.mark.parametrize("scale", [0.01, 7.5, 1000.0])
def test_scale_equivariance(scale: float):
    rng = np.random.default_rng(702)
    subject = np.repeat(np.arange(32), 4)
    a = rng.uniform(10.0, 50.0, subject.size)
    b = a + rng.normal(0.6, 1.1, 32)[subject] + rng.normal(0.0, 0.5, subject.size)

    ba1 = ak.bland_altman(a - b, subject, n_boot=300, seed=11)
    ba2 = ak.bland_altman(scale * a - scale * b, subject, n_boot=300, seed=11)

    assert ba2.bias == pytest.approx(scale * ba1.bias, rel=1e-10)
    assert ba2.sd == pytest.approx(scale * ba1.sd, rel=1e-10)
    assert ba2.loa_lower == pytest.approx(scale * ba1.loa_lower, rel=1e-10)
    assert ba2.loa_upper == pytest.approx(scale * ba1.loa_upper, rel=1e-10)
    assert ba2.components.var_between == pytest.approx(
        scale**2 * ba1.components.var_between, rel=1e-10
    )
    assert ba2.components.var_within == pytest.approx(
        scale**2 * ba1.components.var_within, rel=1e-10
    )
    assert ba2.components.icc == pytest.approx(ba1.components.icc, rel=1e-10)
    assert ba2.bias_ci == pytest.approx(
        (scale * ba1.bias_ci[0], scale * ba1.bias_ci[1]), rel=1e-10
    )

    bp1 = ak.breusch_pagan_test(a - b, a)
    bp2 = ak.breusch_pagan_test(scale * (a - b), scale * a)
    assert bp2.statistic == pytest.approx(bp1.statistic, rel=1e-9)
    assert bp2.p_value == pytest.approx(bp1.p_value, rel=1e-9)

    cd1 = ak.paired_cliffs_delta(a, b, margin=0.2, subject=subject, n_boot=200, seed=11)
    cd2 = ak.paired_cliffs_delta(
        scale * a, scale * b, margin=0.2 * scale, subject=subject, n_boot=200, seed=11
    )
    assert cd2.delta == pytest.approx(cd1.delta)
    assert cd2.ci == pytest.approx(cd1.ci)


@pytest.mark.parametrize("shift", [-1000.0, 42.5, 1e4])
def test_shift_invariance(shift: float):
    rng = np.random.default_rng(703)
    subject = np.repeat(np.arange(32), 4)
    a = rng.uniform(50.0, 90.0, subject.size)
    b = a + rng.normal(-0.4, 1.0, 32)[subject] + rng.normal(0.0, 0.8, subject.size)

    d1 = a - b
    d2 = (a + shift) - (b + shift)
    ba1 = ak.bland_altman(d1, subject, n_boot=300, seed=13)
    ba2 = ak.bland_altman(d2, subject, n_boot=300, seed=13)

    assert ba2.bias == pytest.approx(ba1.bias, abs=1e-10)
    assert ba2.sd == pytest.approx(ba1.sd, abs=1e-10)
    assert ba2.loa_lower == pytest.approx(ba1.loa_lower, abs=1e-10)
    assert ba2.loa_upper == pytest.approx(ba1.loa_upper, abs=1e-10)
    assert ba2.components.icc == pytest.approx(ba1.components.icc, abs=1e-10)
    assert ak.bayesian_assurance(d2, 2.0, subject) == pytest.approx(
        ak.bayesian_assurance(d1, 2.0, subject), abs=1e-10
    )


def test_row_permutation_and_subject_relabeling_invariance():
    rng = np.random.default_rng(704)
    sizes = rng.integers(2, 6, 30)
    diff, subject = _clustered_diff(rng, sizes)
    ref = rng.uniform(60.0, 120.0, diff.size)

    perm = rng.permutation(diff.size)
    label_map = {s: f"PID_{29 - s:03d}" for s in range(30)}
    relabelled = np.array([label_map[int(s)] for s in subject])

    vc1 = variance_components(diff, codes_for(subject, diff.size))
    vc2 = variance_components(diff[perm], codes_for(relabelled[perm], diff.size))
    assert vc2.mean == pytest.approx(vc1.mean)
    assert vc2.var_between == pytest.approx(vc1.var_between)
    assert vc2.var_within == pytest.approx(vc1.var_within)
    assert vc2.var_mean == pytest.approx(vc1.var_mean)
    assert vc2.icc == pytest.approx(vc1.icc)

    ba1 = ak.bland_altman(diff, subject, n_boot=200, seed=5)
    ba2 = ak.bland_altman(diff[perm], relabelled[perm], n_boot=200, seed=5)
    assert ba2.bias == pytest.approx(ba1.bias)
    assert ba2.bias_ci == pytest.approx(ba1.bias_ci)
    assert ba2.loa_lower == pytest.approx(ba1.loa_lower)
    assert ba2.loa_upper == pytest.approx(ba1.loa_upper)

    df1 = pd.DataFrame({"subject": subject, "reference": ref, "device": ref + diff})
    df2 = pd.DataFrame(
        {"subject": relabelled[perm], "reference": ref[perm], "device": (ref + diff)[perm]}
    )
    t1 = ak.agreement_table(df1, device="device", reference="reference", subject="subject", n_boot=100)
    t2 = ak.agreement_table(df2, device="device", reference="reference", subject="subject", n_boot=100)
    pd.testing.assert_series_equal(t1["estimate"], t2["estimate"], check_exact=False)

    stages = np.array(["W", "L", "D", "R"])
    cdf1 = pd.DataFrame({
        "subject": subject,
        "ref": rng.choice(stages, diff.size),
        "dev": rng.choice(stages, diff.size),
    })
    cdf2 = cdf1.iloc[perm].copy()
    cdf2["subject"] = relabelled[perm]
    c1 = ak.classification_table(cdf1, device="dev", reference="ref", subject="subject", n_boot=100)
    c2 = ak.classification_table(cdf2, device="dev", reference="ref", subject="subject", n_boot=100)
    pd.testing.assert_series_equal(c1["estimate"], c2["estimate"], check_exact=False)


# ---------------------------------------------------------------------------
# 7. Input hygiene (explicit clean errors, never silent garbage)
# ---------------------------------------------------------------------------


def test_input_hygiene_agreement_and_variance():
    for bad in (np.array([1.0, np.nan, 2.0]), np.array([1.0, np.inf, 2.0]), np.array([])):
        with pytest.raises(ValueError):
            ak.bland_altman(bad)
        with pytest.raises(ValueError):
            ak.tost(bad, margin=1.0)
        with pytest.raises(ValueError):
            ak.bayesian_assurance(bad, margin=1.0)

    with pytest.raises(ValueError, match="1-dimensional"):
        ak.bland_altman(np.ones((2, 2)))
    with pytest.raises(ValueError, match="1-dimensional"):
        ak.tost(np.ones((2, 2)), margin=1.0)
    with pytest.raises(ValueError, match="empty"):
        variance_components(np.array([]), np.array([], dtype=int))
    with pytest.raises(ValueError, match="same length"):
        ak.bland_altman(np.array([1.0, 2.0, 3.0]), np.array([0, 1]))
    with pytest.raises(ValueError, match="same length"):
        ak.tost(np.array([1.0, 2.0, 3.0]), margin=1.0, subject=np.array([0, 1]))
    with pytest.raises(ValueError, match="at least two subjects"):
        ak.tost(np.array([1.0, 2.0, 3.0]), margin=1.0, subject=np.array([0, 0, 0]))
    with pytest.raises(ValueError, match="at least two subjects"):
        ak.bland_altman(np.array([1.0, 2.0, 3.0]), np.array([0, 0, 0]))
    with pytest.raises(ValueError, match="alpha"):
        ak.tost(np.array([1.0, 2.0, 3.0]), margin=1.0, alpha=1.5)
    with pytest.raises(ValueError, match="margin"):
        ak.tost(np.array([1.0, 2.0, 3.0]), margin=float("nan"))
    with pytest.raises(ValueError, match="k must be"):
        ak.bland_altman(np.array([1.0, 2.0, 3.0]), k=-1.0)
    with pytest.raises(ValueError, match="confidence"):
        ak.bland_altman(np.array([1.0, 2.0, 3.0]), confidence=1.2)
    with pytest.raises(ValueError, match="n_boot"):
        ak.bland_altman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1]), n_boot=0)
    with pytest.raises(ValueError, match="n must be at least 2"):
        ak.exact_loa_ci(0.0, 1.0, 1, 1.96, 0.95)
    with pytest.raises(ValueError, match="prior_mean"):
        ak.bayesian_assurance(np.array([1.0, 2.0]), margin=1.0, prior_mean=float("nan"))
    # Single predecessor subject returns uninformative variance (1e6), not NaN.
    mu, var = ak.predecessor_power_prior(np.array([0.2, 0.4, 0.6]), 10, subject=[0, 0, 0])
    assert mu == pytest.approx(0.4) and var == 1e6


def test_input_hygiene_subject_types_and_missing_ids():
    diff = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    for ids in (
        ["a", "a", "b", "b", "c", "c"],
        [100, 100, -5, -5, 999, 999],
        pd.Categorical(["x", "x", "y", "y", "z", "z"]),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ba = ak.bland_altman(diff, ids, n_boot=50, seed=0)
        assert ba.components.n_subjects == 3

    for bad_ids in (
        np.array(["a", np.nan, "b", "b", "c", "c"], dtype=object),
        np.array([1.0, np.nan, 2.0, 2.0, 3.0, 3.0]),
        pd.Series(["a", pd.NA, "b", "b", "c", "c"], dtype="string"),
    ):
        with pytest.raises(ValueError, match="missing"):
            ak.bland_altman(diff, bad_ids)
        df = pd.DataFrame({"d": diff, "r": np.zeros(6), "s": bad_ids})
        with pytest.raises(ValueError, match="missing"):
            ak.agreement_table(
                df, device="d", reference="r", subject="s", min_subjects=2, n_boot=20
            )
        cdf = pd.DataFrame({"d": ["a", "b"] * 3, "r": ["a", "b"] * 3, "s": bad_ids})
        with pytest.raises(ValueError, match="missing"):
            ak.classification_table(
                cdf, device="d", reference="r", subject="s", min_subjects=2, n_boot=20
            )


def test_input_hygiene_bootstrap_dominance_design_detection_vf_aggressor_report():
    # bootstrap.py
    with pytest.raises(ValueError, match="empty"):
        ak.cluster_bootstrap(np.array([]), np.array([], dtype=int), lambda d, c: {"m": 0.0})
    with pytest.raises(ValueError, match="contiguous"):
        ak.cluster_bootstrap(np.array([1.0, 2.0]), np.array([2, 5]), lambda d, c: {"m": 0.0})
    with pytest.raises(ValueError, match="n_boot"):
        ak.cluster_bootstrap(np.array([1.0, 2.0]), np.array([0, 1]), lambda d, c: {"m": 0.0}, n_boot=0)
    with pytest.raises(ValueError, match="confidence"):
        ak.cluster_bootstrap(np.array([1.0, 2.0]), np.array([0, 1]), lambda d, c: {"m": 0.0}, confidence=1.0)

    # dominance.py
    with pytest.raises(ValueError, match="margin"):
        ak.paired_cliffs_delta(np.array([1.0, 2.0]), np.array([0.0, 1.0]), margin=float("nan"))

    # design.py
    with pytest.raises(ValueError, match="delta"):
        ak.sample_size_paired_non_inferiority(1.0, delta=float("nan"), sigma=1.0)
    with pytest.raises(ValueError, match="sigma"):
        ak.sample_size_paired_non_inferiority(1.0, sigma=float("nan"))
    with pytest.raises(ValueError, match="power must exceed alpha"):
        ak.sample_size_paired_non_inferiority(1.0, sigma=1.0, alpha=0.6, power=0.2)

    # detection.py
    with pytest.raises(ValueError, match="slope"):
        ak.detection_capability(1.0, 0.0, slope=float("nan"))
    with pytest.raises(ValueError, match="x_max"):
        ak.detection_capability(1.0, 0.0, x_max=-1.0)

    # variance_function.py
    with pytest.raises(ValueError, match="same shape"):
        ak.breusch_pagan_test(np.ones(5), np.ones(4))
    with pytest.raises(ValueError, match="subject must have the same shape"):
        ak.sadler_bland_altman(np.linspace(1, 5, 20), np.linspace(1, 6, 20), subject=np.arange(5))
    with pytest.raises(ValueError, match="at least two subjects"):
        rng = np.random.default_rng(1)
        x = np.linspace(1, 5, 20)
        ak.sadler_bland_altman(x, x + rng.normal(0, 0.2, 20), subject=np.zeros(20, dtype=int))

    # aggressor.py
    with pytest.raises(ValueError, match="missing values"):
        ak.evaluate_aggressor([True, np.nan], [False, True])

    # report.py (Inf rejected cleanly via bland_altman)
    inf_df = pd.DataFrame({"d": [1.0, np.inf, 2.0, 3.0, 4.0], "r": np.zeros(5)})
    with pytest.raises(ValueError, match="non-finite"):
        ak.agreement_table(inf_df, device="d", reference="r", n_boot=20)

    # report.py launch_readiness_scorecard & methods_text smoke check
    kpi = ak.evaluate_kpi("bias", 0.1, 1.0, operator="<=")
    parity = ak.evaluate_parity_metric("hr", np.array([0.1, 0.2, 0.0, -0.1, 0.1]), margin=1.0, n_boot=50, seed=0)
    sc = ak.launch_readiness_scorecard([kpi], [parity])
    assert sc.quadrant == ak.Quadrant.GREEN_GO
    assert "GREEN" in sc.to_markdown().upper() or "APPROVED" in sc.to_markdown()


# ---------------------------------------------------------------------------
# 8. Heteroscedastic & boundary-capped sensors + large-n zero-event precision
# ---------------------------------------------------------------------------


def test_heteroscedastic_proportional_error_and_spo2_ceiling():
    rng = np.random.default_rng(801)
    ref = rng.uniform(10.0, 200.0, 600)
    device = ref + rng.normal(0.0, 0.08 * ref)
    diff = device - ref

    raw_bp = ak.breusch_pagan_test(diff, ref)
    assert raw_bp.p_value < 1e-10
    sadler = ak.sadler_bland_altman(ref, device, model="constant_cv", u_axis="reference")
    assert sadler.bp_normalized.p_value > 0.05
    assert sadler.loa_upper[-1] - sadler.loa_lower[-1] > 5 * (
        sadler.loa_upper[0] - sadler.loa_lower[0]
    )

    # Boundary-capped SpO2 sensor hitting 100% ceiling.
    sao2 = rng.uniform(85.0, 100.0, 200)
    spo2 = np.clip(sao2 + rng.normal(1.2, 2.0, 200), 0.0, 100.0)
    ba = ak.bland_altman(spo2 - sao2)
    assert math.isfinite(ba.bias) and math.isfinite(ba.sd)
    assert ba.loa_lower < ba.bias < ba.loa_upper


def test_zero_event_clopper_pearson_bounds_and_large_n_precision():
    for n in (1, 10, 100, 10**6, 10**8, 10**16):
        exact = ak.zero_event_bound(n, confidence=0.95, method="exact")
        rot = ak.zero_event_bound(n, confidence=0.95, method="rule_of_three")
        cp = ak.clopper_pearson_upper(0, n, confidence=0.95)
        assert exact == pytest.approx(cp, rel=1e-15)
        assert 0.0 < exact <= 1.0
        assert exact <= rot
    # At n = 1e16, -expm1(log1p(-0.95)/n) avoids catastrophic cancellation.
    expected = -math.log(0.05) / 10**16
    assert ak.zero_event_bound(10**16, confidence=0.95, method="exact") == pytest.approx(
        expected, rel=1e-12
    )
    assert ak.clopper_pearson_upper(0, 10**16, confidence=0.95) == pytest.approx(
        expected, rel=1e-12
    )
    # Zero gated windows still produce safe bounds.
    res = ak.aggressor_metrics(n_total=500, n_gated=0, n_false_alarms=0)
    assert res.upper_bound == 1.0
    assert res.total_upper_bound == pytest.approx(ak.zero_event_bound(500))
