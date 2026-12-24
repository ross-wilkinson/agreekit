"""Tests for the optional Plotly visualization layer (agreekit.plots)."""

from __future__ import annotations

import builtins
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import agreekit as ak
import agreekit.plots as ak_plots
from agreekit.bayes import BayesianBlandAltmanSummary, ParameterSummary

_LEGACY_TEAL_TOKENS = ("#3fb9a8", "#0f766e", "63,185,168", "15,118,110")


def _assert_valid_figure(fig, *, theme_name: str | None = None) -> None:
    go = pytest.importorskip("plotly.graph_objects")
    assert isinstance(fig, go.Figure)
    if theme_name is not None:
        assert fig.layout.paper_bgcolor == ak_plots.AGREEKIT_THEMES[theme_name].paper_bg
        assert fig.layout.plot_bgcolor == ak_plots.AGREEKIT_THEMES[theme_name].plot_bg
    for ax_name in ("xaxis", "yaxis", "xaxis2", "yaxis2", "yaxis3"):
        ax = getattr(fig.layout, ax_name, None)
        if ax is not None and ax.range is not None:
            vals = [float(v) for v in ax.range]
            assert len(vals) == 2 and all(np.isfinite(vals)), f"Non-finite {ax_name}.range: {vals}"
            assert vals[0] < vals[1], f"Inverted/degenerate {ax_name}.range: {vals}"
    serialized = fig.to_json().lower()
    for token in _LEGACY_TEAL_TOKENS:
        assert token not in serialized, f"Legacy neutral teal token {token!r} found in figure"


def _extract_rgba_alpha(color: str) -> float:
    m = re.fullmatch(r"rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*([0-9.]+)\s*\)", color.strip())
    assert m is not None, f"Expected rgba() color, got {color!r}"
    return float(m.group(1))


def _make_bayes_summary() -> BayesianBlandAltmanSummary:
    return BayesianBlandAltmanSummary(
        family="normal",
        k=1.96,
        hdi_prob=0.94,
        n_obs=60,
        n_subjects=12,
        bias=ParameterSummary(mean=0.67, sd=0.29, median=0.67, hdi_low=0.16, hdi_high=1.24, hdi_prob=0.94),
        sigma_between=ParameterSummary(mean=0.98, sd=0.22, median=0.95, hdi_low=0.63, hdi_high=1.40, hdi_prob=0.94),
        sigma_within=ParameterSummary(mean=0.42, sd=0.05, median=0.42, hdi_low=0.34, hdi_high=0.51, hdi_prob=0.94),
        sigma_total=ParameterSummary(mean=1.08, sd=0.20, median=1.04, hdi_low=0.74, hdi_high=1.45, hdi_prob=0.94),
        loa_lower=ParameterSummary(mean=-1.43, sd=0.50, median=-1.37, hdi_low=-2.41, hdi_high=-0.63, hdi_prob=0.94),
        loa_upper=ParameterSummary(mean=2.78, sd=0.48, median=2.71, hdi_low=1.95, hdi_high=3.72, hdi_prob=0.94),
        icc=ParameterSummary(mean=0.83, sd=0.06, median=0.84, hdi_low=0.71, hdi_high=0.94, hdi_prob=0.94),
    )


def _sample_ba_data():
    rng = np.random.default_rng(sum(map(ord, "agreekit-plots-test")))
    subject = np.repeat(np.arange(12), 5)
    u = rng.normal(0.0, 0.9, size=12)
    ref = rng.uniform(50.0, 120.0, size=60)
    diff = 0.6 + u[subject] + rng.normal(0.0, 0.4, size=60)
    # Include one point beyond the upper LoA to verify uniform observation styling
    diff[0] = 5.5
    mean = ref + 0.5 * diff
    return diff, mean, subject, ref, ref + diff


def test_importing_agreekit_and_plots_does_not_import_plotly():
    code = (
        "import sys, agreekit, agreekit.plots; "
        "assert 'plotly' not in sys.modules, 'plotly was eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_missing_plotly_raises_helpful_import_error(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("plotly"):
            raise ImportError("simulated missing plotly")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"agreekit\[viz\]"):
        ak_plots.plot_bland_altman([0.1, -0.2, 0.3], [1.0, 2.0, 3.0])


def test_invalid_theme_raises():
    with pytest.raises(ValueError, match="theme must be one of"):
        ak_plots.plot_bland_altman([0.1, -0.2, 0.3], [1.0, 2.0, 3.0], theme="neon")


def test_theme_alert_red_tokens():
    dark = ak_plots.AGREEKIT_THEMES["dark"]
    light = ak_plots.AGREEKIT_THEMES["light"]
    assert dark.alert == "#EF4444"
    assert dark.alert_band == "rgba(239,68,68,0.16)"
    assert light.alert == "#DC2626"
    assert light.alert_band == "rgba(220,38,38,0.12)"
    # Coral accent tokens remain distinct optional accents
    assert dark.signal != dark.alert
    assert light.signal != light.alert
    # Neutral cool secondary palette replaces teal; semantic pass green is dedicated
    for th in (dark, light):
        assert th.secondary.lower() not in _LEGACY_TEAL_TOKENS
        assert th.good != th.secondary
        assert th.good != th.accent
        assert th.good != th.alert
    # Soft CI / HDI band opacity so overlapping layers breathe cleanly
    assert 0.13 <= _extract_rgba_alpha(dark.accent_band) <= 0.17
    assert 0.13 <= _extract_rgba_alpha(dark.secondary_band) <= 0.17
    assert 0.10 <= _extract_rgba_alpha(light.accent_band) <= 0.14
    assert 0.10 <= _extract_rgba_alpha(light.secondary_band) <= 0.14


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_bland_altman_themes_and_bayes_overlay(theme_name):
    pytest.importorskip("plotly.graph_objects")
    diff, mean, subject, _, _ = _sample_ba_data()
    bayes = _make_bayes_summary()
    theme = ak_plots.AGREEKIT_THEMES[theme_name]

    # Default when bayes_summary is provided: single-mode Bayesian LoAs (compare_freq=False)
    fig = ak_plots.plot_bland_altman(
        diff,
        mean,
        subject,
        unit="bpm",
        theme=theme_name,
        show_marginal=True,
        bayes_summary=bayes,
    )
    _assert_valid_figure(fig, theme_name=theme_name)
    assert fig.layout.hovermode == "closest"
    assert fig.layout.showlegend is False
    assert fig.layout.xaxis2 is not None
    assert fig.layout.yaxis2 is not None

    ann_text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "Upper 95% LoA" in ann_text and "Bias" in ann_text and "Lower 95% LoA" in ann_text
    assert "Bayes 94% HDI" in ann_text
    assert "(Freq)" not in ann_text

    # Single set of LoA bands (3 shaded bands + 2 neutral cool LoA lines + 1 neutral Bias line)
    main_lines = [
        tr
        for tr in fig.data
        if getattr(tr, "xaxis", None) in (None, "x")
        and tr.type == "scatter"
        and tr.mode == "lines"
        and tr.fill != "toself"
    ]
    main_bands = [
        tr
        for tr in fig.data
        if getattr(tr, "xaxis", None) in (None, "x")
        and tr.type == "scatter"
        and tr.fill == "toself"
    ]
    assert len(main_bands) == 3
    assert all(tr.fillcolor == theme.secondary_band for tr in main_bands)
    # Zero line (ref_line) + 2 Bayesian LoA lines (secondary) + 1 neutral Bias line (text)
    assert all(tr.line.color != theme.accent for tr in main_lines)
    assert all(tr.line.color != theme.accent_band_strong for tr in main_lines)
    assert sum(1 for tr in main_lines if tr.line.color == theme.secondary) == 2
    assert sum(1 for tr in main_lines if tr.line.color == theme.text) == 1

    # Bake-off overlay (compare_freq=True): both frequentist and Bayesian LoAs shown
    fig_cmp = ak_plots.plot_bland_altman(
        diff,
        mean,
        subject,
        unit="bpm",
        theme=theme_name,
        show_marginal=True,
        bayes_summary=bayes,
        compare_freq=True,
    )
    _assert_valid_figure(fig_cmp, theme_name=theme_name)
    cmp_ann = " ".join(a.text for a in fig_cmp.layout.annotations if a.text)
    assert "Freq vs. Bayes" in fig_cmp.layout.title.text
    assert "(Freq)" in cmp_ann and "Bayes 94%" in cmp_ann
    cmp_lines = [
        tr
        for tr in fig_cmp.data
        if getattr(tr, "xaxis", None) in (None, "x")
        and tr.type == "scatter"
        and tr.mode == "lines"
        and tr.fill != "toself"
    ]
    assert sum(1 for tr in cmp_lines if tr.line.color == theme.accent) == 2
    assert sum(1 for tr in cmp_lines if tr.line.color == theme.text) == 1
    assert sum(1 for tr in cmp_lines if tr.line.color == theme.secondary) == 3

    # All unflagged observations (inside and outside LoAs) render in one calm scatter trace
    marker_traces = [
        tr
        for tr in fig.data
        if getattr(tr, "xaxis", None) in (None, "x")
        and tr.type == "scatter"
        and tr.mode == "markers"
    ]
    assert len(marker_traces) == 1
    assert len(marker_traces[0].x) == diff.size
    assert marker_traces[0].marker.color == theme.scatter_in
    assert theme.alert not in [tr.marker.color for tr in marker_traces]
    assert theme.signal not in [tr.marker.color for tr in marker_traces]
    assert "rgba(0,0,0,0)" not in [tr.marker.color for tr in marker_traces]
    assert "outside LoA" not in fig.layout.title.text
    assert "Outside LoA" not in ann_text
    assert "Inside LoA" not in ann_text
    assert f"Observations ({diff.size})" in ann_text

    # Marginal panel is KDE-only + Normal ref + 3 Bias/LoA guide lines (no bars, no rug ticks)
    marg_traces = [tr for tr in fig.data if getattr(tr, "xaxis", None) == "x2"]
    assert not any(tr.type == "bar" for tr in marg_traces)
    assert all(tr.type == "scatter" for tr in marg_traces)
    assert {tr.name for tr in marg_traces if tr.name} == {"KDE", "Normal ref"}
    assert len(marg_traces) == 5

    # KDE spans the wider of observed data vs. outer displayed HDI bounds on both ends
    kde_trace = next(tr for tr in marg_traces if tr.name == "KDE")
    expected_bayes_lo = min(float(diff.min()), bayes.loa_lower.hdi_low)
    expected_bayes_hi = max(float(diff.max()), bayes.loa_upper.hdi_high)
    assert float(np.min(kde_trace.y)) == pytest.approx(expected_bayes_lo)
    assert float(np.max(kde_trace.y)) == pytest.approx(expected_bayes_hi)
    assert fig.layout.yaxis.range[0] <= expected_bayes_lo
    assert fig.layout.yaxis.range[1] >= expected_bayes_hi

    # Every displayed CI / HDI interval must satisfy low <= high
    intervals = re.findall(r"\[([+\-0-9.]+),\s*([+\-0-9.]+)\]", ann_text)
    assert len(intervals) == 3
    for lo_s, hi_s in intervals:
        assert float(lo_s) <= float(hi_s), f"Inverted interval [{lo_s}, {hi_s}]"

    # Dict bayes_summary works identically and show_marginal=False omits xaxis2
    fig_nomarg = ak_plots.plot_bland_altman(
        diff,
        mean,
        subject,
        theme=theme_name,
        show_marginal=False,
        bayes_summary=bayes.to_dict(),
    )
    _assert_valid_figure(fig_nomarg, theme_name=theme_name)
    assert not any(getattr(tr, "xaxis", None) == "x2" for tr in fig_nomarg.data)

    # Frequentist-only CI annotations also satisfy low <= high and KDE spans wider bound
    ba_freq = ak.bland_altman(diff, subject)
    fig_freq = ak_plots.plot_bland_altman(
        diff, mean, subject, ba=ba_freq, theme=theme_name, show_marginal=True
    )
    _assert_valid_figure(fig_freq, theme_name=theme_name)
    assert "Freq 95% CI" in fig_freq.layout.title.text
    freq_ann = " ".join(a.text for a in fig_freq.layout.annotations if a.text)
    freq_intervals = re.findall(r"\[([+\-0-9.]+),\s*([+\-0-9.]+)\]", freq_ann)
    assert len(freq_intervals) == 3
    for lo_s, hi_s in freq_intervals:
        assert float(lo_s) <= float(hi_s), f"Inverted frequentist CI [{lo_s}, {hi_s}]"
    freq_kde = next(tr for tr in fig_freq.data if tr.name == "KDE")
    expected_freq_lo = min(float(diff.min()), float(ba_freq.loa_lower_ci[0]))
    expected_freq_hi = max(float(diff.max()), float(ba_freq.loa_upper_ci[1]))
    assert float(np.min(freq_kde.y)) == pytest.approx(expected_freq_lo)
    assert float(np.max(freq_kde.y)) == pytest.approx(expected_freq_hi)
    assert fig_freq.layout.yaxis.range[0] <= expected_freq_lo
    assert fig_freq.layout.yaxis.range[1] >= expected_freq_hi


def test_plot_bland_altman_kde_spans_wider_of_data_and_ci():
    pytest.importorskip("plotly.graph_objects")
    rng = np.random.default_rng(sum(map(ord, "agreekit-kde-span-wide-ci")))
    # Small n=10 guarantees frequentist LoA CIs extend outside observed [min(diff), max(diff)]
    diff = rng.normal(0.0, 1.0, size=10)
    mean = rng.uniform(50.0, 90.0, size=10)
    ba = ak.bland_altman(diff)
    assert ba.loa_upper_ci[1] > float(diff.max()) or ba.loa_lower_ci[0] < float(diff.min())

    fig = ak_plots.plot_bland_altman(diff, mean, ba=ba, show_marginal=True)
    _assert_valid_figure(fig)
    kde_trace = next(tr for tr in fig.data if tr.name == "KDE")
    expected_lo = min(float(diff.min()), float(ba.loa_lower_ci[0]))
    expected_hi = max(float(diff.max()), float(ba.loa_upper_ci[1]))
    assert float(np.min(kde_trace.y)) == pytest.approx(expected_lo)
    assert float(np.max(kde_trace.y)) == pytest.approx(expected_hi)
    assert fig.layout.yaxis.range[0] < expected_lo
    assert fig.layout.yaxis.range[1] > expected_hi


def test_plot_bland_altman_flagged_mask_uses_red_and_validates():
    pytest.importorskip("plotly.graph_objects")
    diff, mean, subject, _, _ = _sample_ba_data()
    flagged = np.zeros(diff.size, dtype=bool)
    flagged[[0, 5]] = True

    fig = ak_plots.plot_bland_altman(diff, mean, subject, flagged=flagged, theme="dark")
    marker_colors = [
        tr.marker.color for tr in fig.data if hasattr(tr, "marker") and tr.marker and tr.marker.color
    ]
    assert ak_plots.AGREEKIT_THEMES["dark"].alert in marker_colors
    assert "2 flagged" in fig.layout.title.text
    ann_text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert f"Observations ({diff.size - 2})" in ann_text
    assert "Flagged (2)" in ann_text

    with pytest.raises(ValueError, match="same length"):
        ak_plots.plot_bland_altman(diff, mean, flagged=np.array([True, False]))
    with pytest.raises(ValueError, match="boolean"):
        ak_plots.plot_bland_altman(diff, mean, flagged=np.zeros(diff.size, dtype=int))


def test_plot_bland_altman_contours_auto_and_toggle():
    pytest.importorskip("plotly.graph_objects")
    diff_small, mean_small, subj_small, _, _ = _sample_ba_data()

    # Small n=60: auto off, explicit True on
    fig_auto_small = ak_plots.plot_bland_altman(diff_small, mean_small, subj_small, show_contours="auto")
    assert not any(tr.type == "contour" for tr in fig_auto_small.data)

    fig_on_small = ak_plots.plot_bland_altman(diff_small, mean_small, subj_small, show_contours=True)
    c_small = [tr for tr in fig_on_small.data if tr.type == "contour"]
    assert {tr.name for tr in c_small} == {"P50 contour", "P95 contour"}
    ann_small = " ".join(a.text for a in fig_on_small.layout.annotations if a.text)
    assert "P50" in ann_small and "P95" in ann_small

    # Dense n=300: auto on (P50 level >= P95 level), explicit False off
    rng = np.random.default_rng(sum(map(ord, "agreekit-contour-dense")))
    mean_dense = rng.uniform(50.0, 120.0, size=300)
    diff_dense = rng.normal(0.0, 1.2, size=300)
    fig_auto_dense = ak_plots.plot_bland_altman(diff_dense, mean_dense, show_contours="auto")
    c_dense = {tr.name: tr for tr in fig_auto_dense.data if tr.type == "contour"}
    assert set(c_dense.keys()) == {"P50 contour", "P95 contour"}
    assert c_dense["P50 contour"].contours.start >= c_dense["P95 contour"].contours.start

    fig_off_dense = ak_plots.plot_bland_altman(diff_dense, mean_dense, show_contours=False)
    assert not any(tr.type == "contour" for tr in fig_off_dense.data)

    with pytest.raises(ValueError, match="show_contours"):
        ak_plots.plot_bland_altman(diff_small, mean_small, show_contours="maybe")


def test_plot_bland_altman_precomputed_ba_and_heavy_tail_badge():
    go = pytest.importorskip("plotly.graph_objects")
    rng = np.random.default_rng(sum(map(ord, "agreekit-heavy-tail-plot")))
    diff = rng.normal(0.0, 1.0, size=100)
    diff[:4] = [18.0, -22.0, 15.0, -19.0]
    mean = rng.uniform(60.0, 100.0, size=100)
    ba = ak.bland_altman(diff)

    fig = ak_plots.plot_bland_altman(diff, mean, ba=ba, theme="dark")
    assert isinstance(fig, go.Figure)
    assert "kurtosis" in fig.layout.title.text.lower()


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_variance_components_single_mode_and_compare_freq(theme_name):
    pytest.importorskip("plotly.graph_objects")
    diff, _, subject, _, _ = _sample_ba_data()
    vc = ak.variance_components(diff, subject)
    bayes = _make_bayes_summary()
    theme = ak_plots.AGREEKIT_THEMES[theme_name]

    # 1. Single-mode frequentist ANOVA (bayes_summary=None)
    fig_freq = ak_plots.plot_variance_components(vc, unit="mL", theme=theme_name)
    _assert_valid_figure(fig_freq, theme_name=theme_name)
    assert "yaxis3" not in fig_freq.layout.to_plotly_json()
    assert "Freq ANOVA" in fig_freq.layout.title.text
    freq_ann = " ".join(a.text for a in fig_freq.layout.annotations if a.text)
    assert "ICC" in freq_ann
    assert "EFFECTIVE N" in freq_ann
    assert "Between-subject" in freq_ann
    assert "Within-subject" in freq_ann
    assert "Describes how total disagreement splits across people (between)" in freq_ann
    assert "repeat measurements (within)." in freq_ann
    assert "recruit more people" not in freq_ann
    assert "collect more repeats" not in freq_ann
    assert "Bayes" not in freq_ann
    assert not any(
        getattr(getattr(tr, "marker", None), "symbol", None) == "diamond" for tr in fig_freq.data
    )

    # 2. Single-mode Bayesian (new default compare_freq=False) — works with vc=None AND with vc!
    fig_bayes_only = ak_plots.plot_variance_components(
        None, unit="mL", theme=theme_name, bayes_summary=bayes
    )
    fig_bayes_with_vc = ak_plots.plot_variance_components(
        vc, unit="mL", theme=theme_name, bayes_summary=bayes
    )
    for fig_b in (fig_bayes_only, fig_bayes_with_vc):
        _assert_valid_figure(fig_b, theme_name=theme_name)
        assert "yaxis3" not in fig_b.layout.to_plotly_json()
        assert "Bayes Normal 94% HDI" in fig_b.layout.title.text
        b_ann = " ".join(a.text for a in fig_b.layout.annotations if a.text)
        assert "ANOVA" not in b_ann
        assert "ANOVA" not in fig_b.layout.title.text
        assert "SUBJECTS" in b_ann
        assert "94% HDI [0.71, 0.94]" in b_ann
        assert "94% HDI [0.740, 1.45]" in b_ann
        # Stacked bar uses Bayes σ_between² / (σ_between² + σ_within²)
        expected_share_b = (
            100.0
            * (bayes.sigma_between.mean**2)
            / (bayes.sigma_between.mean**2 + bayes.sigma_within.mean**2)
        )
        assert f"{expected_share_b:.1f}%" in b_ann
        # NO ANOVA diamonds anywhere
        assert not any(
            getattr(getattr(tr, "marker", None), "symbol", None) == "diamond" for tr in fig_b.data
        )
        # Hovertemplates never mention ANOVA
        assert all("ANOVA" not in (getattr(tr, "hovertemplate", "") or "") for tr in fig_b.data)
        assert theme.good not in fig_b.to_json()

    # 3. Opt-in dual bake-off overlay (compare_freq=True)
    fig_cmp = ak_plots.plot_variance_components(
        vc, unit="mL", theme=theme_name, bayes_summary=bayes, compare_freq=True
    )
    _assert_valid_figure(fig_cmp, theme_name=theme_name)
    assert fig_cmp.layout.yaxis3 is not None and fig_cmp.layout.yaxis3.overlaying == "y"
    cmp_ann = " ".join(a.text for a in fig_cmp.layout.annotations if a.text)
    assert "ANOVA vs. Bayes" in fig_cmp.layout.title.text
    assert "ANOVA" in cmp_ann and "Bayes" in cmp_ann
    assert any(
        getattr(getattr(tr, "marker", None), "symbol", None) == "diamond" for tr in fig_cmp.data
    )


def test_plot_variance_components_validation_errors():
    pytest.importorskip("plotly.graph_objects")
    with pytest.raises(ValueError, match="Provide either vc"):
        ak_plots.plot_variance_components(None)
    with pytest.raises(ValueError, match="vc is required when compare_freq=True"):
        ak_plots.plot_variance_components(
            None, bayes_summary=_make_bayes_summary(), compare_freq=True
        )


@pytest.mark.parametrize("theme_name", ["dark", "light"])
@pytest.mark.parametrize("u_axis", ["mean", "reference"])
def test_ba2007_heteroscedastic_loa_and_sadler_pressure_test(theme_name, u_axis):
    """Pressure-test BA (2007) RV − IC (60 pairs, 12 subjects) across mean and IC axes."""
    pytest.importorskip("plotly.graph_objects")
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "ba2007-bayesian-workflow"
        / "ba2007_owv_fixture.json"
    )
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    ds = raw["dataset"]
    rv = np.asarray(ds["rv"], dtype=float)
    ic = np.asarray(ds["ic"], dtype=float)
    diff = rv - ic
    mean = 0.5 * (rv + ic)
    subject = np.asarray(ds["subjects"], dtype=int)
    assert diff.size == 60 and np.unique(subject).size == 12

    axis_vals = mean if u_axis == "mean" else ic
    axis_label = "Mean of RV and IC" if u_axis == "mean" else "Reference IC"
    theme = ak_plots.AGREEKIT_THEMES[theme_name]

    # Bland-Altman plot across both magnitude axes
    fig_ba = ak_plots.plot_bland_altman(
        diff,
        axis_vals,
        subject,
        k=1.96,
        title=f"BA (2007) RV − IC vs {axis_label}",
        theme=theme_name,
        show_marginal=True,
    )
    _assert_valid_figure(fig_ba, theme_name=theme_name)
    for tr in fig_ba.data:
        if tr.x is not None and len(tr.x) > 0:
            xs = np.asarray(tr.x, dtype=float)
            assert np.all(np.isfinite(xs))
        if tr.y is not None and len(tr.y) > 0:
            ys = np.asarray(tr.y, dtype=float)
            assert np.all(np.isfinite(ys))

    # Sadler variance function across both mean and IC reference axes
    sadler = ak.sadler_bland_altman(ic, rv, subject=subject, model="rocke_lorenzato", u_axis=u_axis)
    assert sadler.bp_raw.p_value >= 0.05  # non-significant raw BP on BA (2007)
    fig_sadler = ak_plots.plot_sadler_variance(
        sadler, axis_vals, diff, x_label=axis_label, theme=theme_name
    )
    _assert_valid_figure(fig_sadler, theme_name=theme_name)

    # Non-significant raw BP must be formatted neutrally (NO alert-red warning!)
    assert "no strong raw heteroscedasticity" in fig_sadler.layout.title.text
    assert theme.alert.lower() not in fig_sadler.layout.title.text.lower()
    bp_ann = next(
        a.text for a in fig_sadler.layout.annotations if a.text and "BREUSCH–PAGAN" in a.text
    )
    raw_span = next(line for line in bp_ann.split("<br>") if "<b>Raw:</b>" in line)
    assert f"color:{theme.text}" in raw_span
    assert theme.alert.lower() not in raw_span.lower()
    if u_axis == "mean":
        assert sadler.bp_normalized.p_value >= 0.05
        assert theme.alert.lower() not in bp_ann.lower()


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_sadler_variance_accepts_fit_and_sadler_result(theme_name):
    pytest.importorskip("plotly.graph_objects")
    rng = np.random.default_rng(sum(map(ord, "agreekit-sadler-plot")))
    ref = np.linspace(10.0, 120.0, 160)
    sd_true = np.sqrt(1.0 + 0.002 * ref**2)
    diff = rng.normal(0.0, sd_true)
    test = ref + diff

    fit = ak.fit_variance_function(diff, ref, model="rocke_lorenzato")
    fig_fit = ak_plots.plot_sadler_variance(fit, ref, diff, x_label="Reference", unit="bpm", theme=theme_name)
    _assert_valid_figure(fig_fit, theme_name=theme_name)
    ann_text = " ".join(a.text for a in fig_fit.layout.annotations if a.text)
    assert "BREUSCH–PAGAN" in ann_text
    assert "Sadler SD curve" in ann_text
    assert "Sadler SD @" not in ann_text
    assert "bpm" in ann_text
    assert "Homoscedastic" in ann_text

    sadler = ak.sadler_bland_altman(ref, test, model="rocke_lorenzato")
    fig_sadler = ak_plots.plot_sadler_variance(sadler, ref, diff, theme=theme_name)
    _assert_valid_figure(fig_sadler, theme_name=theme_name)


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_aggressor_bounds_single_breach_and_mapping(theme_name):
    pytest.importorskip("plotly.graph_objects")
    res = ak.aggressor_metrics(n_total=1000, n_false_alarms=2, n_gated=120)

    # Breach: gated upper bound > 2%
    fig_breach = ak_plots.plot_aggressor_bounds(res, target_rate=0.02, theme=theme_name)
    _assert_valid_figure(fig_breach, theme_name=theme_name)
    theme = ak_plots.AGREEKIT_THEMES[theme_name]
    ann_text = " ".join(a.text for a in fig_breach.layout.annotations if a.text)
    assert "Gated False Alarm" in ann_text or any(
        "Gated False Alarm" in str(tr.y) for tr in fig_breach.data
    )
    assert "Target 2.0%" in ann_text
    assert "EXCEEDS" in fig_breach.layout.title.text
    marker_colors = [
        tr.marker.color for tr in fig_breach.data if hasattr(tr, "marker") and tr.marker and tr.marker.color
    ]
    assert theme.alert in marker_colors
    # Neutral KPI (Suppression Efficiency) uses cool accent, not pass green or teal
    assert f"color:{theme.accent}" in ann_text
    assert theme.good not in fig_breach.to_json()

    # Passing: high target rate uses semantic pass green
    fig_pass = ak_plots.plot_aggressor_bounds(res, target_rate=0.15, theme=theme_name)
    _assert_valid_figure(fig_pass, theme_name=theme_name)
    assert "WITHIN" in fig_pass.layout.title.text
    assert theme.good in fig_pass.layout.title.text

    # Zero-gated edge case
    zero_gate = ak.aggressor_metrics(n_total=500, n_false_alarms=0, n_gated=0)
    fig_zero = ak_plots.plot_aggressor_bounds(zero_gate, target_rate=0.05, theme=theme_name)
    _assert_valid_figure(fig_zero, theme_name=theme_name)

    # Multi-scenario mapping
    fig_map = ak_plots.plot_aggressor_bounds(
        {"Motion": res, "Zero-event": ak.aggressor_metrics(n_total=800, n_false_alarms=0, n_gated=200)},
        target_rate=0.03,
        theme=theme_name,
    )
    _assert_valid_figure(fig_map, theme_name=theme_name)
    assert "2 scenarios" in fig_map.layout.title.text


def test_save_gallery_html_writes_self_contained_page(tmp_path):
    pytest.importorskip("plotly.graph_objects")
    diff, mean, subject, _, _ = _sample_ba_data()
    fig_dark = ak_plots.plot_bland_altman(diff, mean, subject, theme="dark")
    fig_light = ak_plots.plot_bland_altman(diff, mean, subject, theme="light")
    fig_vc = ak_plots.plot_variance_components(ak.variance_components(diff, subject), theme="dark")

    out = ak_plots.save_gallery_html(
        {"BA Dark": fig_dark, "BA Light": fig_light, "Variance": fig_vc},
        tmp_path / "gallery.html",
        include_plotlyjs=False,
    )
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "BA Dark" in content
    assert "BA Light" in content
    assert "agreekit-fig-1" in content
    assert "agreekit-fig-3" in content
    assert "LIGHT" in content and "DARK" in content

    with pytest.raises(ValueError, match="empty"):
        ak_plots.save_gallery_html([], tmp_path / "empty.html")


# ---------------------------------------------------------------------------
# Stress tests across diverse data processes (both themes)
# ---------------------------------------------------------------------------


def _make_stress_dataset(regime: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(sum(map(ord, f"agreekit-stress-{regime}")))
    if regime == "tiny_n3":
        return np.array([0.1, -0.2, 0.4]), np.array([50.0, 70.0, 90.0]), np.arange(3)
    if regime == "single_obs_per_subject":
        mean = rng.uniform(40.0, 120.0, size=18)
        diff = rng.normal(0.5, 1.4, size=18)
        return diff, mean, np.arange(18)
    if regime == "constant_zero":
        subject = np.repeat(np.arange(6), 4)
        mean = np.linspace(50.0, 100.0, 24)
        diff = np.zeros(24)
        return diff, mean, subject
    if regime == "discrete_integer":
        subject = np.repeat(np.arange(15), 6)
        ref = rng.integers(55, 85, size=90).astype(float)
        diff = rng.choice([-2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0], size=90)
        mean = ref + 0.5 * diff
        return diff, mean, subject
    if regime == "heavy_tailed_skewed_bimodal":
        subject = np.repeat(np.arange(40), 5)
        base = np.concatenate(
            [rng.normal(-1.2, 0.4, size=110), rng.normal(2.0, 0.5, size=82)]
        )
        # Extreme skewed tail spikes ensure excess kurtosis > 10
        spikes = np.array([18.0, 26.0, 34.0, 42.0, 51.0, -15.0, 29.0, 38.0])
        diff = np.concatenate([base, spikes])
        rng.shuffle(diff)
        mean = rng.uniform(45.0, 145.0, size=200)
        assert float(stats.kurtosis(diff, fisher=True, bias=False)) > 10.0
        return diff, mean, subject
    raise ValueError(f"Unknown stress regime: {regime}")


@pytest.mark.parametrize("theme_name", ["dark", "light"])
@pytest.mark.parametrize(
    "regime",
    [
        "tiny_n3",
        "single_obs_per_subject",
        "constant_zero",
        "discrete_integer",
        "heavy_tailed_skewed_bimodal",
    ],
)
def test_stress_bland_altman_and_variance_components(theme_name, regime):
    pytest.importorskip("plotly.graph_objects")
    diff, mean, subject = _make_stress_dataset(regime)
    show_contours = True if regime == "constant_zero" else "auto"

    fig_ba = ak_plots.plot_bland_altman(
        diff,
        mean,
        subject,
        theme=theme_name,
        show_marginal=True,
        show_contours=show_contours,
    )
    _assert_valid_figure(fig_ba, theme_name=theme_name)
    if regime == "tiny_n3":
        assert "N = 3 &lt; 30" in fig_ba.layout.title.text
    if regime == "heavy_tailed_skewed_bimodal":
        assert "kurtosis" in fig_ba.layout.title.text.lower()

    vc = ak.variance_components(diff, subject)
    fig_vc = ak_plots.plot_variance_components(vc, theme=theme_name)
    _assert_valid_figure(fig_vc, theme_name=theme_name)
    if regime in {"tiny_n3", "single_obs_per_subject"}:
        assert "within unseparable" in fig_vc.layout.title.text


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_stress_large_n_10000_contours_fast(theme_name):
    pytest.importorskip("plotly.graph_objects")
    rng = np.random.default_rng(sum(map(ord, "agreekit-stress-n10000")))
    n = 10_000
    subject = np.repeat(np.arange(200), 50)
    mean = rng.uniform(50.0, 150.0, size=n)
    diff = rng.normal(0.3, 1.5, size=n)
    ba = ak.bland_altman(diff, subject, n_boot=200, seed=42)

    t0 = time.perf_counter()
    fig = ak_plots.plot_bland_altman(
        diff,
        mean,
        subject,
        ba=ba,
        theme=theme_name,
        show_marginal=True,
        show_contours="auto",
    )
    elapsed = time.perf_counter() - t0
    _assert_valid_figure(fig, theme_name=theme_name)
    assert any(tr.type == "contour" for tr in fig.data)
    assert elapsed < 5.0, f"plot_bland_altman(n=10,000) took too long: {elapsed:.2f}s"


@pytest.mark.parametrize("theme_name", ["dark", "light"])
@pytest.mark.parametrize("regime", ["tiny_n3", "constant_zero", "discrete_integer", "heavy_tailed_skewed_bimodal", "decreasing_neg_f"])
def test_stress_sadler_variance(theme_name, regime):
    pytest.importorskip("plotly.graph_objects")
    if regime == "decreasing_neg_f":
        u = np.linspace(10.0, 100.0, 80)
        rng = np.random.default_rng(sum(map(ord, "agreekit-sadler-neg")))
        diff = rng.normal(0.0, np.maximum(4.5 - 0.04 * u, 0.2))
        vf = ak.VarianceFunctionFit(
            model="linear",
            params=np.array([25.0, -0.4]),
            covariance=np.array([[1.0, 0.0], [0.0, 1e-4]]),
            exponent=1.0,
            dispersion=1.0,
            n_obs=u.size,
            n_params=2,
            confidence=0.95,
            converged=True,
            n_iter=1,
            neg_log_likelihood=0.0,
        )
    else:
        diff, u, _ = _make_stress_dataset(regime)
        vf = ak.VarianceFunctionFit(
            model="rocke_lorenzato",
            params=np.array([max(float(np.var(diff, ddof=1)), 0.0), 0.001 if regime != "constant_zero" else 0.0]),
            covariance=np.diag([0.01, 1e-6]),
            exponent=2.0,
            dispersion=1.0,
            n_obs=u.size,
            n_params=2,
            confidence=0.95,
            converged=True,
            n_iter=1,
            neg_log_likelihood=0.0,
        )

    fig = ak_plots.plot_sadler_variance(vf, u, diff, theme=theme_name)
    _assert_valid_figure(fig, theme_name=theme_name)
    ann_text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "Sadler SD curve" in ann_text
    assert "Sadler SD @" not in ann_text
    if regime == "decreasing_neg_f":
        assert "f(U) &lt; 0" in fig.layout.title.text


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_stress_aggressor_zero_gated_and_all_passing(theme_name):
    pytest.importorskip("plotly.graph_objects")
    zero_gated = ak.aggressor_metrics(n_total=250, n_false_alarms=0, n_gated=0)
    fig_zero = ak_plots.plot_aggressor_bounds(zero_gated, target_rate=0.05, theme=theme_name)
    _assert_valid_figure(fig_zero, theme_name=theme_name)
    assert "EXCEEDS" in fig_zero.layout.title.text

    zero_pass = ak.aggressor_metrics(n_total=250, n_false_alarms=0, n_gated=250)
    fig_pass = ak_plots.plot_aggressor_bounds(zero_pass, target_rate=0.05, theme=theme_name)
    _assert_valid_figure(fig_pass, theme_name=theme_name)
    assert "WITHIN" in fig_pass.layout.title.text
