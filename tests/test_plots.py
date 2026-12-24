"""Tests for the optional Plotly visualization layer (agreekit.plots)."""

from __future__ import annotations

import builtins
import re
import subprocess
import sys

import numpy as np
import pytest

import agreekit as ak
import agreekit.plots as ak_plots
from agreekit.bayes import BayesianBlandAltmanSummary, ParameterSummary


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
    # Inject one clear out-of-LoA point so signal-coral trace is exercised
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


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_bland_altman_themes_and_bayes_overlay(theme_name):
    go = pytest.importorskip("plotly.graph_objects")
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
    assert isinstance(fig, go.Figure)
    assert fig.layout.paper_bgcolor == theme.paper_bg
    assert fig.layout.plot_bgcolor == theme.plot_bg
    assert fig.layout.hovermode == "closest"
    assert fig.layout.showlegend is False
    assert fig.layout.xaxis2 is not None
    assert fig.layout.yaxis2 is not None

    ann_text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "Upper 95% LoA" in ann_text and "Bias" in ann_text and "Lower 95% LoA" in ann_text
    assert "Bayes 94% HDI" in ann_text
    assert "(Freq)" not in ann_text

    # Single set of LoA bands (3 shaded bands + 3 core lines in main panel, all secondary teal)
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
    # Zero line (ref_line) + 3 Bayesian lines (no frequentist accent lines or CI ticks)
    assert all(tr.line.color != theme.accent for tr in main_lines)
    assert all(tr.line.color != theme.accent_band_strong for tr in main_lines)
    assert sum(1 for tr in main_lines if tr.line.color == theme.secondary) == 3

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
    assert sum(1 for tr in cmp_lines if tr.line.color == theme.accent) == 3
    assert sum(1 for tr in cmp_lines if tr.line.color == theme.secondary) == 3

    # Outside-LoA points use calm hollow rings (NO alert red or coral when flagged=None)
    marker_colors = [
        tr.marker.color for tr in fig.data if hasattr(tr, "marker") and tr.marker and tr.marker.color
    ]
    assert theme.alert not in marker_colors
    assert theme.signal not in marker_colors
    assert "rgba(0,0,0,0)" in marker_colors
    out_line_colors = [
        tr.marker.line.color
        for tr in fig.data
        if hasattr(tr, "marker") and tr.marker and tr.marker.color == "rgba(0,0,0,0)"
    ]
    assert theme.scatter_out_border in out_line_colors

    # Marginal panel is KDE-only + Normal ref + 3 Bias/LoA guide lines (no bars, no rug ticks)
    marg_traces = [tr for tr in fig.data if getattr(tr, "xaxis", None) == "x2"]
    assert not any(tr.type == "bar" for tr in marg_traces)
    assert all(tr.type == "scatter" for tr in marg_traces)
    assert {tr.name for tr in marg_traces if tr.name} == {"KDE", "Normal ref"}
    assert len(marg_traces) == 5

    # KDE is evaluated strictly on [min(diff), max(diff)] while shared y-axis spans outer HDI/CI
    kde_trace = next(tr for tr in marg_traces if tr.name == "KDE")
    assert float(np.min(kde_trace.y)) == pytest.approx(float(diff.min()))
    assert float(np.max(kde_trace.y)) == pytest.approx(float(diff.max()))
    assert fig.layout.yaxis.range[0] <= min(float(diff.min()), bayes.loa_lower.hdi_low)
    assert fig.layout.yaxis.range[1] >= max(float(diff.max()), bayes.loa_upper.hdi_high)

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
    assert isinstance(fig_nomarg, go.Figure)
    assert not any(getattr(tr, "xaxis", None) == "x2" for tr in fig_nomarg.data)

    # Frequentist-only CI annotations also satisfy low <= high and cover outer CI bounds
    fig_freq = ak_plots.plot_bland_altman(diff, mean, subject, theme=theme_name, show_marginal=True)
    ba_freq = ak.bland_altman(diff, subject)
    freq_ann = " ".join(a.text for a in fig_freq.layout.annotations if a.text)
    freq_intervals = re.findall(r"\[([+\-0-9.]+),\s*([+\-0-9.]+)\]", freq_ann)
    assert len(freq_intervals) == 3
    for lo_s, hi_s in freq_intervals:
        assert float(lo_s) <= float(hi_s), f"Inverted frequentist CI [{lo_s}, {hi_s}]"
    freq_kde = next(tr for tr in fig_freq.data if tr.name == "KDE")
    assert float(np.min(freq_kde.y)) == pytest.approx(float(diff.min()))
    assert float(np.max(freq_kde.y)) == pytest.approx(float(diff.max()))
    assert fig_freq.layout.yaxis.range[0] <= min(float(diff.min()), ba_freq.loa_lower_ci[0])
    assert fig_freq.layout.yaxis.range[1] >= max(float(diff.max()), ba_freq.loa_upper_ci[1])


def test_plot_bland_altman_kde_clipped_when_ci_wider_than_data():
    pytest.importorskip("plotly.graph_objects")
    rng = np.random.default_rng(sum(map(ord, "agreekit-kde-clip-wide-ci")))
    # Small n=10 guarantees frequentist LoA CIs extend outside observed [min(diff), max(diff)]
    diff = rng.normal(0.0, 1.0, size=10)
    mean = rng.uniform(50.0, 90.0, size=10)
    ba = ak.bland_altman(diff)
    assert ba.loa_upper_ci[1] > float(diff.max()) or ba.loa_lower_ci[0] < float(diff.min())

    fig = ak_plots.plot_bland_altman(diff, mean, ba=ba, show_marginal=True)
    kde_trace = next(tr for tr in fig.data if tr.name == "KDE")
    assert float(np.min(kde_trace.y)) == pytest.approx(float(diff.min()))
    assert float(np.max(kde_trace.y)) == pytest.approx(float(diff.max()))
    assert fig.layout.yaxis.range[0] < ba.loa_lower_ci[0]
    assert fig.layout.yaxis.range[1] > ba.loa_upper_ci[1]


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
def test_plot_variance_components_with_and_without_bayes(theme_name):
    go = pytest.importorskip("plotly.graph_objects")
    diff, _, subject, _, _ = _sample_ba_data()
    vc = ak.variance_components(diff, subject)

    fig = ak_plots.plot_variance_components(vc, unit="mL", theme=theme_name)
    assert isinstance(fig, go.Figure)
    assert fig.layout.paper_bgcolor == ak_plots.AGREEKIT_THEMES[theme_name].paper_bg
    ann_text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "ICC" in ann_text
    assert "Between-subject" in ann_text
    assert "Within-subject" in ann_text
    assert "recruit more people" in ann_text
    assert "collect more repeats" in ann_text

    fig_bayes = ak_plots.plot_variance_components(
        vc, unit="mL", theme=theme_name, bayes_summary=_make_bayes_summary()
    )
    assert isinstance(fig_bayes, go.Figure)
    assert fig_bayes.layout.yaxis3 is not None
    bayes_ann = " ".join(a.text for a in fig_bayes.layout.annotations if a.text)
    assert "Bayes" in bayes_ann


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_sadler_variance_accepts_fit_and_sadler_result(theme_name):
    go = pytest.importorskip("plotly.graph_objects")
    rng = np.random.default_rng(sum(map(ord, "agreekit-sadler-plot")))
    ref = np.linspace(10.0, 120.0, 160)
    sd_true = np.sqrt(1.0 + 0.002 * ref**2)
    diff = rng.normal(0.0, sd_true)
    test = ref + diff

    fit = ak.fit_variance_function(diff, ref, model="rocke_lorenzato")
    fig_fit = ak_plots.plot_sadler_variance(fit, ref, diff, x_label="Reference", unit="bpm", theme=theme_name)
    assert isinstance(fig_fit, go.Figure)
    assert fig_fit.layout.paper_bgcolor == ak_plots.AGREEKIT_THEMES[theme_name].paper_bg
    ann_text = " ".join(a.text for a in fig_fit.layout.annotations if a.text)
    assert "BREUSCH–PAGAN" in ann_text
    assert "Sadler SD @" in ann_text
    assert "bpm" in ann_text
    assert "Homoscedastic" in ann_text

    sadler = ak.sadler_bland_altman(ref, test, model="rocke_lorenzato")
    fig_sadler = ak_plots.plot_sadler_variance(sadler, ref, diff, theme=theme_name)
    assert isinstance(fig_sadler, go.Figure)


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_aggressor_bounds_single_breach_and_mapping(theme_name):
    go = pytest.importorskip("plotly.graph_objects")
    res = ak.aggressor_metrics(n_total=1000, n_false_alarms=2, n_gated=120)

    # Breach: gated upper bound > 2%
    fig_breach = ak_plots.plot_aggressor_bounds(res, target_rate=0.02, theme=theme_name)
    assert isinstance(fig_breach, go.Figure)
    ann_text = " ".join(a.text for a in fig_breach.layout.annotations if a.text)
    assert "Gated False Alarm" in ann_text or any(
        "Gated False Alarm" in str(tr.y) for tr in fig_breach.data
    )
    assert "Target 2.0%" in ann_text
    assert "EXCEEDS" in fig_breach.layout.title.text
    marker_colors = [
        tr.marker.color for tr in fig_breach.data if hasattr(tr, "marker") and tr.marker and tr.marker.color
    ]
    assert ak_plots.AGREEKIT_THEMES[theme_name].alert in marker_colors

    # Passing: high target rate
    fig_pass = ak_plots.plot_aggressor_bounds(res, target_rate=0.15, theme=theme_name)
    assert "WITHIN" in fig_pass.layout.title.text

    # Zero-gated edge case
    zero_gate = ak.aggressor_metrics(n_total=500, n_false_alarms=0, n_gated=0)
    fig_zero = ak_plots.plot_aggressor_bounds(zero_gate, target_rate=0.05, theme=theme_name)
    assert isinstance(fig_zero, go.Figure)

    # Multi-scenario mapping
    fig_map = ak_plots.plot_aggressor_bounds(
        {"Motion": res, "Zero-event": ak.aggressor_metrics(n_total=800, n_false_alarms=0, n_gated=200)},
        target_rate=0.03,
        theme=theme_name,
    )
    assert isinstance(fig_map, go.Figure)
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
