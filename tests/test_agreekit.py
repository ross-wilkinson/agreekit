import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import agreekit as ak
from agreekit.variance import codes_for

DESIGNER_FIXTURES = (
    Path(__file__).resolve().parents[2]
    / "validation-study-designer/src/stats/__fixtures__/modules.json"
)


def clustered_sample(rng, n_subjects, per_subject, bias=1.0, sd_between=2.0, sd_within=1.5):
    """Differences with a subject effect; per_subject may be an int or an array."""
    sizes = np.broadcast_to(per_subject, n_subjects)
    subject = np.repeat(np.arange(n_subjects), sizes)
    effect = rng.normal(0, sd_between, n_subjects)[subject]
    return bias + effect + rng.normal(0, sd_within, subject.size), subject


# -- variance components -------------------------------------------------


def test_single_observation_per_subject_is_the_ordinary_variance():
    diff = np.array([1.0, -2.0, 0.5, 3.0, -1.5])
    vc = ak.variance_components(diff, codes_for(None, diff.size))
    assert vc.var_total == pytest.approx(diff.var(ddof=1))
    assert vc.var_mean == pytest.approx(diff.var(ddof=1) / 5)
    assert vc.n_effective == pytest.approx(5)


def test_balanced_components_match_hand_calculation():
    # Three subjects, two observations each.
    diff = np.array([1.0, 3.0, 4.0, 6.0, 10.0, 12.0])
    codes = np.array([0, 0, 1, 1, 2, 2])
    vc = ak.variance_components(diff, codes)
    # Subject means 2, 5, 11; grand mean 6. MS_within = 6/3 = 2.
    # MS_between = 2*(16 + 1 + 25)/2 = 42, so var_between = (42 - 2)/2 = 20.
    assert vc.var_within == pytest.approx(2.0)
    assert vc.var_between == pytest.approx(20.0)
    assert vc.var_mean == pytest.approx(42.0 / 6)


def test_components_recover_known_variances_unbalanced():
    rng = np.random.default_rng(1)
    sizes = rng.integers(2, 12, 4000)
    diff, subject = clustered_sample(rng, 4000, sizes)
    vc = ak.variance_components(diff, codes_for(subject, diff.size))
    assert math.sqrt(vc.var_between) == pytest.approx(2.0, rel=0.05)
    assert math.sqrt(vc.var_within) == pytest.approx(1.5, rel=0.05)


def test_effective_sample_size_is_the_design_effect_when_balanced():
    rng = np.random.default_rng(2)
    diff, subject = clustered_sample(rng, 30, 8)
    vc = ak.variance_components(diff, codes_for(subject, diff.size))
    assert vc.n_effective == pytest.approx(vc.n_obs / (1 + (8 - 1) * vc.icc))
    assert vc.n_subjects < vc.n_effective < vc.n_obs


def test_negative_between_estimate_is_truncated():
    # Subject means identical, so the between mean square falls below within.
    diff = np.array([-1.0, 1.0, -2.0, 2.0, -3.0, 3.0])
    vc = ak.variance_components(diff, np.array([0, 0, 1, 1, 2, 2]))
    assert vc.var_between == 0.0


# -- Bland-Altman --------------------------------------------------------


def test_classical_bland_altman():
    rng = np.random.default_rng(3)
    diff = rng.normal(0.5, 2.0, 40)
    ba = ak.bland_altman(diff)
    sd = diff.std(ddof=1)
    half = stats.t.ppf(0.975, 39) * sd / math.sqrt(40)
    assert ba.bias == pytest.approx(diff.mean())
    assert ba.bias_ci == pytest.approx((diff.mean() - half, diff.mean() + half))
    assert ba.loa_upper == pytest.approx(diff.mean() + 1.959963984540054 * sd)
    assert ba.loa_ci_method == "exact"


def test_exact_loa_interval_is_wider_on_the_outside_and_mirrors():
    lower, upper = ak.exact_loa_ci(bias=0.0, sd=1.0, n=12, k=1.96, confidence=0.95)
    assert upper[0] < 1.96 < upper[1]
    assert upper[1] - 1.96 > 1.96 - upper[0]
    assert lower == pytest.approx((-upper[1], -upper[0]))


def test_exact_loa_interval_approaches_the_approximation_at_large_n():
    n, k = 2000, 1.96
    _, upper = ak.exact_loa_ci(0.0, 1.0, n, k, 0.95)
    margin = ak.loa_margin(n, 0.95, k)
    assert upper == pytest.approx((k - margin, k + margin), abs=2e-3)


def test_exact_loa_interval_has_nominal_coverage():
    rng = np.random.default_rng(4)
    n, k, sims = 15, 1.96, 40_000
    sample = rng.normal(1.0, 2.0, (sims, n))
    mean, sd = sample.mean(axis=1), sample.std(axis=1, ddof=1)
    tail = 0.025
    near, far = stats.nct.ppf([tail, 1 - tail], n - 1, k * math.sqrt(n)) / math.sqrt(n)
    true_upper, true_lower = 1.0 + k * 2.0, 1.0 - k * 2.0
    # Same arithmetic as exact_loa_ci, vectorised over simulations.
    assert ak.exact_loa_ci(0.3, 1.7, n, k, 0.95)[1] == pytest.approx((0.3 + 1.7 * near, 0.3 + 1.7 * far))
    covered_upper = np.mean((mean + sd * near <= true_upper) & (true_upper <= mean + sd * far))
    covered_lower = np.mean((mean - sd * far <= true_lower) & (true_lower <= mean - sd * near))
    assert covered_upper == pytest.approx(0.95, abs=0.005)
    assert covered_lower == pytest.approx(0.95, abs=0.005)


def test_ignoring_subjects_understates_uncertainty():
    rng = np.random.default_rng(5)
    diff, subject = clustered_sample(rng, 20, 25)
    naive = ak.bland_altman(diff)
    clustered = ak.bland_altman(diff, subject, n_boot=500, seed=0)
    width = lambda ci: ci[1] - ci[0]
    assert width(clustered.bias_ci) > 3 * width(naive.bias_ci)
    assert width(clustered.loa_upper_ci) > width(naive.loa_upper_ci)
    assert clustered.loa_ci_method == "cluster bootstrap"


@pytest.mark.slow
def test_clustered_bias_interval_has_nominal_coverage():
    rng = np.random.default_rng(6)
    sims, hits = 3000, 0
    for _ in range(sims):
        sizes = rng.integers(2, 15, 25)
        diff, subject = clustered_sample(rng, 25, sizes)
        vc = ak.variance_components(diff, codes_for(subject, diff.size))
        half = stats.t.ppf(0.975, 24) * math.sqrt(vc.var_mean)
        hits += vc.mean - half <= 1.0 <= vc.mean + half
    assert hits / sims == pytest.approx(0.95, abs=0.02)


@pytest.mark.slow
def test_bootstrap_loa_interval_coverage_is_close_to_nominal():
    rng = np.random.default_rng(7)
    true_upper = 1.0 + 1.959963984540054 * math.sqrt(2.0**2 + 1.5**2)
    sims, hits = 300, 0
    for i in range(sims):
        diff, subject = clustered_sample(rng, 40, 6)
        ba = ak.bland_altman(diff, subject, n_boot=400, seed=i)
        hits += ba.loa_upper_ci[0] <= true_upper <= ba.loa_upper_ci[1]
    # Percentile bootstrap runs a little under nominal at this size.
    assert 0.88 <= hits / sims <= 0.98


# -- equivalence ---------------------------------------------------------


def test_tost_agrees_with_its_interval():
    rng = np.random.default_rng(8)
    diff, subject = clustered_sample(rng, 30, 5, bias=0.2)
    for margin in (0.5, 1.0, 2.0, 4.0):
        result = ak.tost(diff, margin, subject)
        inside = -margin < result.ci[0] and result.ci[1] < margin
        assert result.equivalent == inside


# -- planned precision matches the Validation Study Designer -------------


@pytest.mark.skipif(not DESIGNER_FIXTURES.exists(), reason="Designer repo not alongside")
def test_margins_match_designer_fixtures():
    fixtures = json.loads(DESIGNER_FIXTURES.read_text(encoding="utf-8"))
    for row in fixtures["precision_curve"]:
        assert ak.bias_margin(row["n"]) == pytest.approx(row["bias"], rel=1e-10)
        assert ak.loa_margin(row["n"]) == pytest.approx(row["loa_exact"], rel=1e-10)
    for row in fixtures["loa_parameterised"]:
        got = ak.loa_margin(row["n"], row["confidence"], row["k"])
        assert got == pytest.approx(row["want"], rel=1e-10)


# -- report --------------------------------------------------------------


@pytest.fixture
def study():
    rng = np.random.default_rng(9)
    frames = []
    for group, n_subjects, bias in (("light", 30, 0.5), ("dark", 12, 2.0), ("rare", 3, 0.0)):
        diff, subject = clustered_sample(rng, n_subjects, 6, bias=bias)
        reference = rng.uniform(70, 100, diff.size)
        frames.append(pd.DataFrame({
            "group": group,
            "subject": [f"{group}-{s}" for s in subject],
            "reference": reference,
            "device": reference + diff,
        }))
    return pd.concat(frames, ignore_index=True)


def test_table_overall(study):
    table = ak.agreement_table(study, device="device", reference="reference", subject="subject", n_boot=300)
    assert table["n_subjects"].unique().tolist() == [45]
    assert table["n_obs"].unique().tolist() == [270]
    row = table.set_index("estimand")
    diff = study["device"] - study["reference"]
    assert row.loc["bias", "estimate"] == pytest.approx(diff.mean())
    assert row.loc["rmse", "estimate"] == pytest.approx(math.sqrt((diff**2).mean()))
    assert row.loc["abs_error_p90", "estimate"] == pytest.approx(diff.abs().quantile(0.9))
    for name in ("bias", "loa_lower", "loa_upper", "rmse", "mae", "abs_error_p50", "abs_error_p95"):
        assert row.loc[name, "ci_low"] < row.loc[name, "estimate"] < row.loc[name, "ci_high"]


def test_table_by_group_skips_small_groups_with_a_warning(study):
    with pytest.warns(UserWarning, match="1 subgroup"):
        table = ak.agreement_table(
            study, device="device", reference="reference", subject="subject", by="group", n_boot=200
        )
    assert sorted(table["group"].unique()) == ["dark", "light"]
    bias = table[table["estimand"] == "bias"].set_index("group")["estimate"]
    assert bias["dark"] > bias["light"]


def test_table_is_reproducible_and_drops_missing(study):
    study.loc[0, "device"] = np.nan
    kwargs = {"device": "device", "reference": "reference", "subject": "subject", "n_boot": 200}
    first = ak.agreement_table(study, **kwargs)
    second = ak.agreement_table(study, **kwargs)
    pd.testing.assert_frame_equal(first, second)
    assert first["n_obs"].iloc[0] == 269


def test_methods_text_describes_the_design(study):
    kwargs = {"device": "device", "reference": "reference", "n_boot": 200}
    clustered = ak.agreement_table(study, subject="subject", **kwargs)
    independent = ak.agreement_table(study, **kwargs)
    assert "resamples of subjects" in ak.methods_text(clustered, n_boot=200)
    assert "Carkeet" in ak.methods_text(independent, n_boot=200)
