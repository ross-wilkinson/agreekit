"""Tests for the optional Plotly visualization layer (agreekit.plots)."""

from __future__ import annotations

import builtins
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


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_plot_bland_altman_themes_and_bayes_overlay(theme_name):
    go = pytest.importorskip("plotly.graph_objects")
    diff, mean, subject, _, _ = _sample_ba_data()
    bayes = _make_bayes_summary()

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
    assert fig.layout.paper_bgcolor == ak_plots.AGREEKIT_THEMES[theme_name].paper_bg
    assert fig.layout.plot_bgcolor == ak_plots.AGREEKIT_THEMES[theme_name].plot_bg
    assert fig.layout.hovermode == "closest"
    assert fig.layout.showlegend is False
    # Marginal panel adds xaxis2 / yaxis2
    assert fig.layout.xaxis2 is not None
    assert fig.layout.yaxis2 is not None

    ann_text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "Upper" in ann_text and "Bias" in ann_text and "Lower" in ann_text
    assert "Bayes 94%" in ann_text

    # Out-of-LoA signal coral marker must be present
    marker_colors = [
        tr.marker.color for tr in fig.data if hasattr(tr, "marker") and tr.marker and tr.marker.color
    ]
    assert ak_plots.AGREEKIT_THEMES[theme_name].signal in marker_colors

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
    assert "Sadler SD" in ann_text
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
    assert ak_plots.AGREEKIT_THEMES[theme_name].signal in marker_colors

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
