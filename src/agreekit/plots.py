"""Interactive Plotly visualization layer for ``agreekit``.

Designed for high signal-to-noise quantitative inspection with two cohesive
themes (``"dark"`` Blueprint Obsidian and ``"light"`` Editorial Paper):

- One calm structural accent (cerulean / steel blue) for primary agreement
  geometry and neutral KPIs.
- One neutral cool secondary accent (slate-indigo dark / slate light) for
  Bayesian HDI estimates, within-subject variance shares, and binned SD markers.
- Semantic pass green (``theme.good``) reserved strictly for genuine
  "good / pass" states (within target bounds, stabilized normalized BP test).
- One unambiguous alert red (``#EF4444`` dark / ``#DC2626`` light) reserved
  strictly for genuine warning badges (excess kurtosis, small N),
  Breusch–Pagan heteroscedasticity alerts, breached target thresholds, and
  optional explicitly user-flagged points.
- One optional coral accent token (``theme.signal``) retained strictly as a
  non-warning visual accent if ever needed.
- Direct right-edge annotations with collision spacing instead of boxed legends.

Plotly is imported lazily so ``import agreekit`` and ``import agreekit.plots``
incur zero plotting overhead. Install the optional extra with::

    pip install "agreekit[viz]"
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import stats

from .aggressor import AggressorResult
from .agreement import BlandAltman, bland_altman
from .design import Z_95
from .variance import VarianceComponents
from .variance_function import (
    BreuschPaganResult,
    SadlerBlandAltman,
    VarianceFunctionFit,
    breusch_pagan_test,
)

if TYPE_CHECKING:
    from .bayes import BayesianBlandAltmanSummary

ThemeName = Literal["dark", "light"]

FONT_STACK = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class AgreekitTheme:
    """Color and surface tokens for an ``agreekit`` Plotly theme."""

    name: str
    label: str
    paper_bg: str
    plot_bg: str
    surface_bg: str
    grid: str
    axis_line: str
    border: str
    text: str
    muted: str
    accent: str
    accent_band: str
    accent_band_strong: str
    secondary: str
    secondary_band: str
    good: str
    good_band: str
    alert: str
    alert_halo: str
    alert_band: str
    signal: str
    signal_halo: str
    signal_band: str
    scatter_in: str
    scatter_in_border: str
    scatter_out_border: str
    scatter_whisper: str
    contour_p50: str
    contour_p95: str
    ref_line: str
    kde_fill: str
    normal_ref: str
    track_bg: str


AGREEKIT_THEMES: dict[str, AgreekitTheme] = {
    "dark": AgreekitTheme(
        name="dark",
        label="Blueprint Obsidian",
        paper_bg="#0D1117",
        plot_bg="#0F141B",
        surface_bg="#141A23",
        grid="rgba(148,163,184,0.10)",
        axis_line="rgba(148,163,184,0.24)",
        border="rgba(148,163,184,0.18)",
        text="#E6EDF3",
        muted="#8B949E",
        accent="#58A6FF",
        accent_band="rgba(88,166,255,0.24)",
        accent_band_strong="rgba(88,166,255,0.34)",
        secondary="#A5B4FC",
        secondary_band="rgba(165,180,252,0.25)",
        good="#3FB950",
        good_band="rgba(63,185,80,0.20)",
        alert="#EF4444",
        alert_halo="rgba(239,68,68,0.28)",
        alert_band="rgba(239,68,68,0.16)",
        signal="#FF6B4A",
        signal_halo="rgba(255,107,74,0.28)",
        signal_band="rgba(255,107,74,0.14)",
        scatter_in="rgba(88,166,255,0.74)",
        scatter_in_border="rgba(13,17,23,0.55)",
        scatter_out_border="rgba(159,179,200,0.86)",
        scatter_whisper="rgba(148,163,184,0.26)",
        contour_p50="rgba(230,237,243,0.92)",
        contour_p95="rgba(230,237,243,0.50)",
        ref_line="rgba(139,148,158,0.55)",
        kde_fill="rgba(88,166,255,0.24)",
        normal_ref="rgba(230,237,243,0.40)",
        track_bg="rgba(148,163,184,0.10)",
    ),
    "light": AgreekitTheme(
        name="light",
        label="Editorial Paper",
        paper_bg="#FFFFFF",
        plot_bg="#F8FAFC",
        surface_bg="#F1F5F9",
        grid="rgba(15,23,42,0.07)",
        axis_line="rgba(15,23,42,0.20)",
        border="rgba(15,23,42,0.12)",
        text="#0F172A",
        muted="#64748B",
        accent="#0369A1",
        accent_band="rgba(3,105,161,0.19)",
        accent_band_strong="rgba(3,105,161,0.28)",
        secondary="#475569",
        secondary_band="rgba(71,85,105,0.20)",
        good="#15803D",
        good_band="rgba(21,128,61,0.14)",
        alert="#DC2626",
        alert_halo="rgba(220,38,38,0.24)",
        alert_band="rgba(220,38,38,0.12)",
        signal="#D94826",
        signal_halo="rgba(217,72,38,0.22)",
        signal_band="rgba(217,72,38,0.10)",
        scatter_in="rgba(3,105,161,0.68)",
        scatter_in_border="rgba(255,255,255,0.72)",
        scatter_out_border="rgba(30,58,95,0.76)",
        scatter_whisper="rgba(100,116,139,0.26)",
        contour_p50="rgba(15,23,42,0.86)",
        contour_p95="rgba(15,23,42,0.44)",
        ref_line="rgba(100,116,139,0.50)",
        kde_fill="rgba(3,105,161,0.18)",
        normal_ref="rgba(15,23,42,0.36)",
        track_bg="rgba(15,23,42,0.06)",
    ),
}

_HEAVY_TAIL_MIN_N = 20
_HEAVY_TAIL_EXCESS_KURTOSIS = 3.0
_SMALL_N_THRESHOLD = 30
_CONTOUR_AUTO_MIN_N = 250
_MODEL_LABELS = {
    "rocke_lorenzato": "Rocke–Lorenzato",
    "power": "Power",
    "turning_point": "Turning-point",
    "linear": "Linear",
    "constant_cv": "Constant CV",
}


# ---------------------------------------------------------------------------
# Lazy Plotly import & shared formatting helpers
# ---------------------------------------------------------------------------


def _require_plotly() -> tuple[Any, Any, Any]:
    """Lazily import Plotly submodules with a helpful install error."""
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "Interactive plotting requires optional dependency 'plotly'. "
            'Install it with: pip install "agreekit[viz]"'
        ) from exc
    return go, make_subplots, pio


def _get_theme(theme: str) -> AgreekitTheme:
    if theme not in AGREEKIT_THEMES:
        valid = ", ".join(repr(k) for k in AGREEKIT_THEMES)
        raise ValueError(f"theme must be one of {valid}, got {theme!r}")
    return AGREEKIT_THEMES[theme]


def _fmt_num(val: float, digits: int | None = None, *, signed: bool = False) -> str:
    if not math.isfinite(val):
        return "n/a"
    if digits is None:
        mag = abs(val)
        if mag == 0:
            digits = 2
        elif mag >= 100:
            digits = 1
        elif mag >= 1:
            digits = 2
        else:
            digits = 3
    fmt = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    # Avoid "-0.00" visual noise
    if float(fmt) == 0.0:
        return f"+{0.0:.{digits}f}" if signed else f"{0.0:.{digits}f}"
    return fmt


def _fmt_pct(val: float, digits: int = 1) -> str:
    if not math.isfinite(val):
        return "n/a"
    return f"{100.0 * val:.{digits}f}%"


_SUP_MAP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _fmt_p(p: float, *, html_sup: bool = True) -> str:
    if not math.isfinite(p):
        return "n/a"
    if p < 1e-4:
        exp = math.floor(math.log10(p))
        mant = p / (10.0**exp)
        if html_sup:
            return f"{mant:.1f}×10<sup>{exp}</sup>"
        return f"{mant:.1f}×10{str(exp).translate(_SUP_MAP)}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _unit_suffix(unit: str) -> str:
    u = unit.strip()
    return f" {u}" if u else ""


def _axis_title(label: str, unit: str) -> str:
    u = unit.strip()
    return f"{label} ({u})" if u else label


def _extract_param(summary: Any, name: str) -> dict[str, float] | None:
    """Extract {mean, median, hdi_low, hdi_high, hdi_prob} from dataclass or dict."""
    if summary is None:
        return None
    if isinstance(summary, Mapping):
        raw = summary.get(name)
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            return {
                "mean": float(raw["mean"]),
                "median": float(raw.get("median", raw["mean"])),
                "hdi_low": float(raw["hdi_low"]),
                "hdi_high": float(raw["hdi_high"]),
                "hdi_prob": float(raw.get("hdi_prob", summary.get("hdi_prob", 0.94))),
            }
        return None
    raw = getattr(summary, name, None)
    if raw is None:
        return None
    return {
        "mean": float(raw.mean),
        "median": float(getattr(raw, "median", raw.mean)),
        "hdi_low": float(raw.hdi_low),
        "hdi_high": float(raw.hdi_high),
        "hdi_prob": float(getattr(raw, "hdi_prob", getattr(summary, "hdi_prob", 0.94))),
    }


def _extract_bayes_meta(summary: Any) -> tuple[str, float, float | None]:
    if isinstance(summary, Mapping):
        family = str(summary.get("family", "normal"))
        hdi_prob = float(summary.get("hdi_prob", 0.94))
        raw_k = summary.get("k")
    else:
        family = str(getattr(summary, "family", "normal"))
        hdi_prob = float(getattr(summary, "hdi_prob", 0.94))
        raw_k = getattr(summary, "k", None)
    family_label = "Student-t" if family == "student_t" else family.replace("_", " ").title()
    k_val = float(raw_k) if raw_k is not None else None
    return family_label, hdi_prob, k_val


def _resolve_label_positions(
    targets: Sequence[float],
    y_min: float,
    y_max: float,
    *,
    min_gap_frac: float = 0.068,
) -> list[float]:
    """Spread right-edge annotation y-positions so labels never collide."""
    n = len(targets)
    if n == 0:
        return []
    span = max(y_max - y_min, 1e-9)
    min_gap = span * min_gap_frac
    order = sorted(range(n), key=lambda i: targets[i])
    pos = [float(targets[i]) for i in order]

    # Forward pass: push upward
    for i in range(1, n):
        if pos[i] - pos[i - 1] < min_gap:
            pos[i] = pos[i - 1] + min_gap

    # Keep inside padded bounds [y_min, y_max] with gentle pull-down pass
    pad = span * 0.03
    hi_cap = y_max - pad
    lo_cap = y_min + pad
    if pos[-1] > hi_cap:
        pos[-1] = hi_cap
        for i in range(n - 2, -1, -1):
            if pos[i + 1] - pos[i] < min_gap:
                pos[i] = pos[i + 1] - min_gap
    if pos[0] < lo_cap:
        pos[0] = lo_cap
        for i in range(1, n):
            if pos[i] - pos[i - 1] < min_gap:
                pos[i] = pos[i - 1] + min_gap

    # Re-center symmetrically around original mean only if unclipped
    result = [0.0] * n
    for rank, orig_idx in enumerate(order):
        result[orig_idx] = pos[rank]
    return result


def _base_layout(
    theme: AgreekitTheme,
    *,
    title: str,
    subtitle: str,
    width: int | None = None,
    height: int = 560,
    margin: dict[str, int] | None = None,
) -> dict[str, Any]:
    title_html = (
        f"<b>{html.escape(title)}</b>"
        f"<br><span style='font-size:12px;font-weight:400;color:{theme.muted}'>{subtitle}</span>"
    )
    layout: dict[str, Any] = {
        "template": "none",
        "paper_bgcolor": theme.paper_bg,
        "plot_bgcolor": theme.plot_bg,
        "font": {"family": FONT_STACK, "color": theme.text, "size": 12},
        "title": {
            "text": title_html,
            "x": 0.03,
            "xanchor": "left",
            "y": 0.955,
            "yanchor": "top",
            "font": {"family": FONT_STACK, "size": 18, "color": theme.text},
        },
        "hovermode": "closest",
        "showlegend": False,
        "hoverlabel": {
            "bgcolor": theme.surface_bg,
            "bordercolor": theme.border,
            "font": {"family": FONT_STACK, "size": 12, "color": theme.text},
            "align": "left",
        },
        "height": height,
        "margin": margin or {"l": 70, "r": 168, "t": 88, "b": 66},
    }
    if width is not None:
        layout["width"] = width
    return layout


def _style_axis(
    theme: AgreekitTheme,
    *,
    title: str = "",
    show_grid: bool = True,
    show_line: bool = True,
    zero_line: bool = False,
    tick_format: str | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "title": {
            "text": title,
            "font": {"size": 12, "color": theme.muted, "family": FONT_STACK},
            "standoff": 10,
        },
        "showgrid": show_grid,
        "gridcolor": theme.grid,
        "gridwidth": 1,
        "zeroline": zero_line,
        "zerolinecolor": theme.ref_line,
        "zerolinewidth": 1,
        "showline": show_line,
        "linecolor": theme.axis_line,
        "linewidth": 1,
        "tickfont": {"size": 11, "color": theme.muted, "family": FONT_STACK},
        "ticks": "outside" if show_line else "",
        "tickcolor": theme.axis_line,
        "ticklen": 4,
        "automargin": False,
    }
    if tick_format is not None:
        cfg["tickformat"] = tick_format
    return cfg


def _excess_kurtosis(values: np.ndarray) -> float | None:
    if values.size < _HEAVY_TAIL_MIN_N or float(np.ptp(values)) == 0.0:
        return None
    k = float(stats.kurtosis(values, fisher=True, bias=False))
    return k if math.isfinite(k) else None


def _badge_span(text: str, color: str, bg: str) -> str:
    return (
        f"<span style='color:{color};background-color:{bg};"
        f"font-weight:600;font-size:11px'>&nbsp;{html.escape(text)}&nbsp;</span>"
    )


def _compute_kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Robust Gaussian KDE curve with graceful fallback for discrete/constant data."""
    if values.size < 4 or float(np.std(values, ddof=1)) <= 0:
        return np.zeros_like(grid)
    try:
        kde = stats.gaussian_kde(values)
        return np.asarray(kde(grid), dtype=float)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros_like(grid)


def _compute_2d_kde_contours(
    x: np.ndarray,
    y: np.ndarray,
    x_range: Sequence[float],
    y_range: Sequence[float],
    *,
    masses: Sequence[float] = (0.50, 0.95),
    nx: int = 120,
    ny: int = 120,
    max_points: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[float, float]] | None:
    """Evaluate 2D Gaussian KDE on a regular grid and return probability-mass levels.

    Deterministically subsamples inputs exceeding ``max_points`` so dense
    datasets (e.g., ``n = 10,000``) stay responsive.
    """
    if x.size < 4 or float(np.std(x, ddof=1)) <= 0 or float(np.std(y, ddof=1)) <= 0:
        return None
    if x.size > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(x.size, size=max_points, replace=False)
        xs, ys = x[idx], y[idx]
    else:
        xs, ys = x, y
    try:
        kde = stats.gaussian_kde(np.vstack([xs, ys]))
        x_grid = np.linspace(float(x_range[0]), float(x_range[1]), nx)
        y_grid = np.linspace(float(y_range[0]), float(y_range[1]), ny)
        xx, yy = np.meshgrid(x_grid, y_grid)
        z = np.asarray(kde(np.vstack([xx.ravel(), yy.ravel()])), dtype=float).reshape((ny, nx))
    except (np.linalg.LinAlgError, ValueError):
        return None
    total = float(np.sum(z))
    if not math.isfinite(total) or total <= 0.0:
        return None
    z_sorted = np.sort(z.ravel())[::-1]
    cum_frac = np.cumsum(z_sorted) / total
    levels: dict[float, float] = {}
    for mass in masses:
        idx = min(int(np.searchsorted(cum_frac, mass)), z_sorted.size - 1)
        levels[float(mass)] = float(z_sorted[idx])
    return x_grid, y_grid, z, levels


def _clean_1d(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional")
    if out.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains missing or non-finite values")
    return out


# ---------------------------------------------------------------------------
# 1. Bland–Altman Agreement Plot
# ---------------------------------------------------------------------------


def plot_bland_altman(
    diff,
    mean,
    subject=None,
    *,
    ba: BlandAltman | None = None,
    k: float = Z_95,
    confidence: float = 0.95,
    title: str = "Bland–Altman Agreement",
    unit: str = "",
    theme: ThemeName = "dark",
    show_marginal: bool = True,
    show_contours: bool | str = "auto",
    flagged: Sequence[bool] | np.ndarray | None = None,
    bayes_summary: BayesianBlandAltmanSummary | Mapping[str, Any] | None = None,
    compare_freq: bool = False,
):
    """Interactive Bland–Altman scatter with LoA CI/HDI bands and marginal KDE.

    Parameters
    ----------
    diff
        1D array of paired differences (device − reference).
    mean
        1D array of pair means (or chosen magnitude axis).
    subject
        Optional 1D array of subject identifiers for clustering & hover text.
    ba
        Optional precomputed :class:`agreekit.BlandAltman` result. When omitted,
        computed internally via :func:`agreekit.bland_altman`.
    k
        Limit-of-agreement multiplier (ignored when ``ba`` is provided).
    confidence
        Confidence level for frequentist intervals (ignored when ``ba`` is provided).
    title
        Figure title.
    unit
        Measurement unit appended to axes and direct annotations (e.g. ``"bpm"``).
    theme
        ``"dark"`` (Blueprint Obsidian) or ``"light"`` (Editorial Paper).
    show_marginal
        If ``True``, add a shared-y right-margin KDE curve spanning the wider
        of observed ``[min(diff), max(diff)]`` vs. the outer displayed LoA
        CI/HDI bounds on each end, with a dotted Normal reference overlay (no
        histogram bars or rug ticks).
    show_contours
        Controls 2D KDE iso-density contours at ``P50`` (solid) and ``P95``
        (dashed) probability mass. ``"auto"`` enables contours when
        ``len(diff) >= 250``; pass ``True`` or ``False`` to force on or off.
    flagged
        Optional 1D boolean mask marking points to highlight in alert red.
        When ``None`` (default), points outside 95% LoA use calm hollow rings
        rather than alarmist red styling.
    bayes_summary
        Optional :class:`agreekit.bayes.BayesianBlandAltmanSummary` (or dict with
        matching keys) to display posterior mean and HDI bands.
    compare_freq
        When ``bayes_summary`` is provided, controls single-mode vs. bake-off
        rendering. If ``False`` (default), draw Bayesian LoAs and HDI bands
        only. If ``True``, overlay both frequentist and Bayesian LoAs.
    """
    go, make_subplots, _ = _require_plotly()
    t = _get_theme(theme)

    d = _clean_1d(diff, "diff")
    m = _clean_1d(mean, "mean")
    if m.shape != d.shape:
        raise ValueError("mean must have the same length as diff")
    if subject is not None:
        subj_arr = np.asarray(subject)
        if subj_arr.ndim != 1 or subj_arr.size != d.size:
            raise ValueError("subject must be 1-dimensional with the same length as diff")
        subj_labels = np.array([str(s) for s in subj_arr], dtype=object)
    else:
        subj_labels = np.array([f"obs {i + 1}" for i in range(d.size)], dtype=object)

    if isinstance(show_contours, bool):
        draw_contours = show_contours
    elif show_contours == "auto":
        draw_contours = d.size >= _CONTOUR_AUTO_MIN_N
    else:
        raise ValueError(
            f"show_contours must be 'auto', True, or False, got {show_contours!r}"
        )

    if flagged is not None:
        flag_raw = np.asarray(flagged)
        if flag_raw.ndim != 1 or flag_raw.size != d.size:
            raise ValueError("flagged must be 1-dimensional with the same length as diff")
        if flag_raw.dtype != np.bool_:
            raise ValueError("flagged must be a boolean array")
        flagged_mask = flag_raw
    else:
        flagged_mask = np.zeros(d.size, dtype=bool)
    n_flagged = int(np.sum(flagged_mask))

    if ba is None:
        ba = bland_altman(d, subject, k=k, confidence=confidence)
    vc = ba.components
    us = _unit_suffix(unit)

    # Parse optional Bayesian estimates & rendering mode
    b_bias = _extract_param(bayes_summary, "bias")
    b_lo = _extract_param(bayes_summary, "loa_lower")
    b_hi = _extract_param(bayes_summary, "loa_upper")
    has_bayes = b_bias is not None and b_lo is not None and b_hi is not None
    bayes_only = has_bayes and not compare_freq
    bayes_compare = has_bayes and compare_freq
    b_family, b_hdi_prob, b_k = _extract_bayes_meta(bayes_summary) if has_bayes else ("", 0.94, None)
    hdi_pct = f"{100 * b_hdi_prob:.0f}%"

    # Identify outside-LoA points calmly (~5% fall outside 95% LoA by definition)
    if bayes_only:
        assert b_lo is not None and b_hi is not None
        active_lo, active_hi = b_lo["mean"], b_hi["mean"]
    else:
        active_lo, active_hi = ba.loa_lower, ba.loa_upper
    out_mask = (d < active_lo) | (d > active_hi)
    n_out = int(np.sum(out_mask))
    pct_out = 100.0 * n_out / d.size
    in_plot_mask = (~out_mask) & (~flagged_mask)
    out_plot_mask = out_mask & (~flagged_mask)

    # Compute KDE / y extents as wider of observed data vs. outer displayed CI/HDI bounds on each end
    outer_lo_candidates = [float(d.min())]
    outer_hi_candidates = [float(d.max())]
    if bayes_only:
        assert b_bias is not None and b_lo is not None and b_hi is not None
        outer_lo_candidates.extend([b_lo["mean"], b_lo["hdi_low"], b_bias["hdi_low"]])
        outer_hi_candidates.extend([b_hi["mean"], b_hi["hdi_high"], b_bias["hdi_high"]])
    else:
        outer_lo_candidates.extend([ba.loa_lower, ba.loa_lower_ci[0], ba.bias_ci[0]])
        outer_hi_candidates.extend([ba.loa_upper, ba.loa_upper_ci[1], ba.bias_ci[1]])
        if bayes_compare:
            assert b_bias is not None and b_lo is not None and b_hi is not None
            outer_lo_candidates.extend([b_lo["mean"], b_lo["hdi_low"], b_bias["hdi_low"]])
            outer_hi_candidates.extend([b_hi["mean"], b_hi["hdi_high"], b_bias["hdi_high"]])
    finite_lo = [v for v in outer_lo_candidates if math.isfinite(v)]
    finite_hi = [v for v in outer_hi_candidates if math.isfinite(v)]
    kde_lo = min(finite_lo) if finite_lo else float(d.min())
    kde_hi = max(finite_hi) if finite_hi else float(d.max())
    y_data_min, y_data_max = kde_lo, kde_hi
    y_span = max(y_data_max - y_data_min, 1e-6)
    y_range = [y_data_min - 0.11 * y_span, y_data_max + 0.11 * y_span]

    x_min, x_max = float(m.min()), float(m.max())
    x_span = max(x_max - x_min, 1e-6)
    x_range = [x_min - 0.045 * x_span, x_max + 0.045 * x_span]

    # Precompute optional 2D KDE iso-density contours (P50 & P95 probability mass)
    contour_data = (
        _compute_2d_kde_contours(m, d, x_range, y_range, masses=(0.50, 0.95))
        if draw_contours
        else None
    )
    has_contours = contour_data is not None

    # Diagnostic subtitle badges (alert red strictly for warnings or explicit flags)
    parts = [f"n = {vc.n_obs:,}", f"{vc.n_subjects:,} subjects"]
    if n_out > 0:
        parts.append(f"{n_out} outside LoA ({pct_out:.1f}%)")
    else:
        parts.append("0 outside LoA")
    if n_flagged > 0:
        parts.append(_badge_span(f"{n_flagged} flagged", t.alert, t.alert_band))

    kurt = _excess_kurtosis(d)
    if kurt is not None and kurt > _HEAVY_TAIL_EXCESS_KURTOSIS:
        parts.append(_badge_span(f"⚠ excess kurtosis {kurt:.1f} > 3", t.alert, t.alert_band))
    if vc.n_subjects < _SMALL_N_THRESHOLD:
        parts.append(_badge_span(f"N = {vc.n_subjects} < 30", t.alert, t.alert_band))
    if bayes_only:
        parts.append(
            f"<span style='color:{t.secondary};font-weight:500'>"
            f"Bayes {b_family} {hdi_pct} HDI</span>"
        )
    elif bayes_compare:
        parts.append(
            f"<span style='color:{t.secondary};font-weight:500'>"
            f"Freq vs. Bayes {b_family} {hdi_pct} HDI</span>"
        )
    else:
        parts.append(
            f"<span style='color:{t.accent};font-weight:500'>"
            f"Freq {round(100 * ba.confidence)}% CI</span>"
        )
    subtitle = "  ·  ".join(parts)

    # Create subplot grid
    if show_marginal:
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.81, 0.19],
            horizontal_spacing=0.022,
            shared_yaxes=True,
        )
    else:
        fig = go.Figure()

    def _add(trace, *, col: int = 1) -> None:
        if show_marginal:
            fig.add_trace(trace, row=1, col=col)
        else:
            fig.add_trace(trace)

    # Helper for shaded horizontal band across x_range
    def _band(y0: float, y1: float, fill: str, *, col: int = 1) -> None:
        _add(
            go.Scatter(
                x=[x_range[0], x_range[1], x_range[1], x_range[0]],
                y=[y0, y0, y1, y1],
                fill="toself",
                fillcolor=fill,
                line={"width": 0},
                mode="lines",
                hoverinfo="skip",
                showlegend=False,
            ),
            col=col,
        )

    def _hline(y_val: float, color: str, width: float, dash: str, *, col: int = 1, xr=None) -> None:
        xx = xr if xr is not None else x_range
        _add(
            go.Scatter(
                x=[xx[0], xx[1]],
                y=[y_val, y_val],
                mode="lines",
                line={"color": color, "width": width, "dash": dash},
                hoverinfo="skip",
                showlegend=False,
            ),
            col=col,
        )

    # 1. Zero whisper reference line
    if y_range[0] < 0 < y_range[1]:
        _hline(0.0, t.ref_line, 1.0, "dot")

    # 2. Shaded CI / Bayesian HDI bands & core Bias / LoA lines
    if bayes_only:
        assert b_bias is not None and b_lo is not None and b_hi is not None
        _band(b_hi["hdi_low"], b_hi["hdi_high"], t.secondary_band)
        _band(b_lo["hdi_low"], b_lo["hdi_high"], t.secondary_band)
        _band(b_bias["hdi_low"], b_bias["hdi_high"], t.secondary_band)
        _hline(b_hi["mean"], t.secondary, 1.8, "dash")
        _hline(b_lo["mean"], t.secondary, 1.8, "dash")
        _hline(b_bias["mean"], t.text, 2.3, "solid")
    elif bayes_compare:
        assert b_bias is not None and b_lo is not None and b_hi is not None
        _band(b_hi["hdi_low"], b_hi["hdi_high"], t.secondary_band)
        _band(b_lo["hdi_low"], b_lo["hdi_high"], t.secondary_band)
        _band(b_bias["hdi_low"], b_bias["hdi_high"], t.secondary_band)
        # Subtle frequentist CI guide ticks (hairline dotted outlines)
        _hline(ba.loa_upper_ci[0], t.accent_band_strong, 1.0, "dot")
        _hline(ba.loa_upper_ci[1], t.accent_band_strong, 1.0, "dot")
        _hline(ba.loa_lower_ci[0], t.accent_band_strong, 1.0, "dot")
        _hline(ba.loa_lower_ci[1], t.accent_band_strong, 1.0, "dot")
        # Posterior mean lines in neutral cool secondary (slate-indigo / slate)
        _hline(b_hi["mean"], t.secondary, 1.4, "dash")
        _hline(b_lo["mean"], t.secondary, 1.4, "dash")
        _hline(b_bias["mean"], t.secondary, 1.4, "dash")
        # Frequentist Bias (neutral off-white / dark ink) & LoA core lines
        _hline(ba.loa_upper, t.accent, 1.8, "dash")
        _hline(ba.loa_lower, t.accent, 1.8, "dash")
        _hline(ba.bias, t.text, 2.3, "solid")
    else:
        _band(ba.loa_upper_ci[0], ba.loa_upper_ci[1], t.accent_band)
        _band(ba.loa_lower_ci[0], ba.loa_lower_ci[1], t.accent_band)
        _band(ba.bias_ci[0], ba.bias_ci[1], t.accent_band)
        # Frequentist Bias (neutral off-white / dark ink) & LoA core lines
        _hline(ba.loa_upper, t.accent, 1.8, "dash")
        _hline(ba.loa_lower, t.accent, 1.8, "dash")
        _hline(ba.bias, t.text, 2.3, "solid")

    # 4. Data points (gentle alpha underneath contours; calm hollow rings outside LoA)
    if has_contours:
        in_size, in_opacity, in_bw = 4.6, 0.30, 0.0
        out_size, out_opacity, out_bw = 5.8, 0.72, 1.3
        flag_size, halo_size = 7.6, 16.5
    elif d.size <= 120:
        in_size, in_opacity, in_bw = 8.0, 0.80, 0.65
        out_size, out_opacity, out_bw = 8.6, 0.90, 1.65
        flag_size, halo_size = 9.0, 18.5
    elif d.size <= 600:
        in_size, in_opacity, in_bw = 6.2, 0.60, 0.45
        out_size, out_opacity, out_bw = 7.2, 0.84, 1.5
        flag_size, halo_size = 8.0, 17.0
    else:
        in_size, in_opacity, in_bw = 4.6, 0.34, 0.0
        out_size, out_opacity, out_bw = 5.8, 0.76, 1.35
        flag_size, halo_size = 7.6, 16.5

    if np.any(in_plot_mask):
        in_custom = np.column_stack(
            [subj_labels[in_plot_mask], np.full(int(np.sum(in_plot_mask)), "Inside LoA", dtype=object)]
        )
        _add(
            go.Scatter(
                x=m[in_plot_mask],
                y=d[in_plot_mask],
                mode="markers",
                customdata=in_custom,
                marker={
                    "size": in_size,
                    "color": t.scatter_in,
                    "opacity": in_opacity,
                    "line": {"width": in_bw, "color": t.scatter_in_border},
                },
                hovertemplate=(
                    "<b>Subject</b>: %{customdata[0]}<br>"
                    f"<b>Mean</b>: %{{x:.2f}}{us}<br>"
                    f"<b>Diff</b>: %{{y:+.2f}}{us}<br>"
                    f"<b>Status</b>: <span style='color:{t.accent}'>%{{customdata[1]}}</span>"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    if np.any(out_plot_mask):
        out_custom = np.column_stack(
            [subj_labels[out_plot_mask], np.full(int(np.sum(out_plot_mask)), "Outside LoA", dtype=object)]
        )
        _add(
            go.Scatter(
                x=m[out_plot_mask],
                y=d[out_plot_mask],
                mode="markers",
                customdata=out_custom,
                marker={
                    "size": out_size,
                    "color": "rgba(0,0,0,0)",
                    "opacity": out_opacity,
                    "line": {"width": out_bw, "color": t.scatter_out_border},
                },
                hovertemplate=(
                    "<b>Subject</b>: %{customdata[0]}<br>"
                    f"<b>Mean</b>: %{{x:.2f}}{us}<br>"
                    f"<b>Diff</b>: %{{y:+.2f}}{us}<br>"
                    f"<b>Status</b>: <span style='color:{t.muted}'>%{{customdata[1]}}</span>"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # 4b. Optional 2D KDE iso-density contours (P95 dashed outer, P50 solid core)
    if contour_data is not None:
        xg, yg, z_kde, levels = contour_data
        z_span = max(float(z_kde.max() - z_kde.min()), 1e-12)
        lvl_95 = levels[0.95]
        lvl_50 = levels[0.50]
        if float(z_kde.min()) < lvl_95 < float(z_kde.max()):
            _add(
                go.Contour(
                    x=xg,
                    y=yg,
                    z=z_kde,
                    name="P95 contour",
                    autocontour=False,
                    contours={
                        "coloring": "none",
                        "start": lvl_95,
                        "end": lvl_95,
                        "size": z_span,
                        "showlabels": False,
                    },
                    showscale=False,
                    line={"color": t.contour_p95, "width": 1.25, "dash": "dash", "smoothing": 0.85},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        if float(z_kde.min()) < lvl_50 < float(z_kde.max()):
            _add(
                go.Contour(
                    x=xg,
                    y=yg,
                    z=z_kde,
                    name="P50 contour",
                    autocontour=False,
                    contours={
                        "coloring": "none",
                        "start": lvl_50,
                        "end": lvl_50,
                        "size": z_span,
                        "showlabels": False,
                    },
                    showscale=False,
                    line={"color": t.contour_p50, "width": 1.9, "dash": "solid", "smoothing": 0.85},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # 4c. Alert red reserved strictly for optional explicitly flagged points
    if n_flagged > 0:
        _add(
            go.Scatter(
                x=m[flagged_mask],
                y=d[flagged_mask],
                mode="markers",
                marker={"size": halo_size, "color": t.alert_halo, "line": {"width": 0}},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        flag_labels = np.where(out_mask[flagged_mask], "Flagged (outside LoA)", "Flagged")
        flag_custom = np.column_stack([subj_labels[flagged_mask], flag_labels])
        _add(
            go.Scatter(
                x=m[flagged_mask],
                y=d[flagged_mask],
                mode="markers",
                customdata=flag_custom,
                marker={
                    "size": flag_size,
                    "color": t.alert,
                    "opacity": 0.96,
                    "line": {"width": 1.0, "color": t.paper_bg},
                },
                hovertemplate=(
                    "<b>Subject</b>: %{customdata[0]}<br>"
                    f"<b>Mean</b>: %{{x:.2f}}{us}<br>"
                    f"<b>Diff</b>: %{{y:+.2f}}{us}<br>"
                    f"<b>Status</b>: <span style='color:{t.alert}'><b>%{{customdata[1]}}</b></span>"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # 5. Optional right-margin KDE curve (wider of data vs. outer LoA CI/HDI) + Normal ref
    if show_marginal:
        y_grid_kde = np.linspace(kde_lo, kde_hi, 400)
        kde_vals = _compute_kde(d, y_grid_kde)

        y_grid_ref = np.linspace(y_range[0], y_range[1], 400)
        if ba.sd > 0:
            norm_pdf = stats.norm.pdf(y_grid_ref, loc=ba.bias, scale=ba.sd)
        else:
            norm_pdf = np.zeros_like(y_grid_ref)

        max_dens = max(float(kde_vals.max()), float(norm_pdf.max()), 1e-6)
        marg_xmax = max_dens * 1.18

        # Smooth KDE silhouette spanning [kde_lo, kde_hi]
        if float(kde_vals.max()) > 0:
            _add(
                go.Scatter(
                    x=kde_vals,
                    y=y_grid_kde,
                    mode="lines",
                    name="KDE",
                    fill="tozerox",
                    fillcolor=t.kde_fill,
                    line={"color": t.accent, "width": 1.85},
                    hoverinfo="skip",
                    showlegend=False,
                ),
                col=2,
            )
        # Dotted Normal reference curve spanning the shared y-axis for tail comparison
        if float(norm_pdf.max()) > 0:
            _add(
                go.Scatter(
                    x=norm_pdf,
                    y=y_grid_ref,
                    mode="lines",
                    name="Normal ref",
                    line={"color": t.normal_ref, "width": 1.25, "dash": "dot"},
                    hoverinfo="skip",
                    showlegend=False,
                ),
                col=2,
            )
        # Mirror subtle Bias / LoA reference lines across the marginal strip
        if bayes_only:
            assert b_bias is not None and b_lo is not None and b_hi is not None
            _hline(b_hi["mean"], t.secondary, 1.1, "dash", col=2, xr=[0.0, marg_xmax])
            _hline(b_lo["mean"], t.secondary, 1.1, "dash", col=2, xr=[0.0, marg_xmax])
            _hline(b_bias["mean"], t.text, 1.4, "solid", col=2, xr=[0.0, marg_xmax])
        else:
            _hline(ba.loa_upper, t.accent, 1.1, "dash", col=2, xr=[0.0, marg_xmax])
            _hline(ba.loa_lower, t.accent, 1.1, "dash", col=2, xr=[0.0, marg_xmax])
            _hline(ba.bias, t.text, 1.4, "solid", col=2, xr=[0.0, marg_xmax])

    # 6. Right-edge direct annotations with smart collision spacing
    eff_k = b_k if (bayes_only and b_k is not None) else ba.k
    loa_tag = (
        "95% LoA"
        if abs(eff_k - Z_95) < 0.02 or abs(eff_k - 1.96) < 0.02
        else f"LoA (±{eff_k:.2f} SD)"
    )

    raw_labels: list[tuple[float, str, str]] = []
    if bayes_only:
        assert b_bias is not None and b_lo is not None and b_hi is not None
        raw_labels = [
            (
                b_hi["mean"],
                (
                    f"<b>Upper {loa_tag}</b>  {_fmt_num(b_hi['mean'], signed=True)}{us}"
                    f"<br><span style='color:{t.secondary};font-size:10px'>"
                    f"Bayes {hdi_pct} HDI "
                    f"[{_fmt_num(b_hi['hdi_low'], signed=True)}, "
                    f"{_fmt_num(b_hi['hdi_high'], signed=True)}]</span>"
                ),
                t.secondary,
            ),
            (
                b_bias["mean"],
                (
                    f"<b>Bias</b>  {_fmt_num(b_bias['mean'], signed=True)}{us}"
                    f"<br><span style='color:{t.secondary};font-size:10px'>"
                    f"Bayes {hdi_pct} HDI "
                    f"[{_fmt_num(b_bias['hdi_low'], signed=True)}, "
                    f"{_fmt_num(b_bias['hdi_high'], signed=True)}]</span>"
                ),
                t.text,
            ),
            (
                b_lo["mean"],
                (
                    f"<b>Lower {loa_tag}</b>  {_fmt_num(b_lo['mean'], signed=True)}{us}"
                    f"<br><span style='color:{t.secondary};font-size:10px'>"
                    f"Bayes {hdi_pct} HDI "
                    f"[{_fmt_num(b_lo['hdi_low'], signed=True)}, "
                    f"{_fmt_num(b_lo['hdi_high'], signed=True)}]</span>"
                ),
                t.secondary,
            ),
        ]
    elif bayes_compare:
        assert b_bias is not None and b_lo is not None and b_hi is not None
        raw_labels = [
            (
                ba.loa_upper,
                (
                    f"<b>Upper {loa_tag} (Freq)</b>  {_fmt_num(ba.loa_upper, signed=True)}{us}"
                    f"<br><span style='color:{t.secondary};font-size:10px'>"
                    f"Bayes {hdi_pct}: {_fmt_num(b_hi['mean'], signed=True)} "
                    f"[{_fmt_num(b_hi['hdi_low'], signed=True)}, "
                    f"{_fmt_num(b_hi['hdi_high'], signed=True)}]</span>"
                ),
                t.accent,
            ),
            (
                ba.bias,
                (
                    f"<b>Bias (Freq)</b>  {_fmt_num(ba.bias, signed=True)}{us}"
                    f"<br><span style='color:{t.secondary};font-size:10px'>"
                    f"Bayes {hdi_pct}: {_fmt_num(b_bias['mean'], signed=True)} "
                    f"[{_fmt_num(b_bias['hdi_low'], signed=True)}, "
                    f"{_fmt_num(b_bias['hdi_high'], signed=True)}]</span>"
                ),
                t.text,
            ),
            (
                ba.loa_lower,
                (
                    f"<b>Lower {loa_tag} (Freq)</b>  {_fmt_num(ba.loa_lower, signed=True)}{us}"
                    f"<br><span style='color:{t.secondary};font-size:10px'>"
                    f"Bayes {hdi_pct}: {_fmt_num(b_lo['mean'], signed=True)} "
                    f"[{_fmt_num(b_lo['hdi_low'], signed=True)}, "
                    f"{_fmt_num(b_lo['hdi_high'], signed=True)}]</span>"
                ),
                t.accent,
            ),
        ]
    else:
        ci_pct = round(100 * ba.confidence)
        raw_labels = [
            (
                ba.loa_upper,
                (
                    f"<b>Upper {loa_tag}</b>  {_fmt_num(ba.loa_upper, signed=True)}{us}"
                    f"<br><span style='color:{t.muted};font-size:10px'>"
                    f"{ci_pct}% CI "
                    f"[{_fmt_num(ba.loa_upper_ci[0], signed=True)}, "
                    f"{_fmt_num(ba.loa_upper_ci[1], signed=True)}]</span>"
                ),
                t.accent,
            ),
            (
                ba.bias,
                (
                    f"<b>Bias</b>  {_fmt_num(ba.bias, signed=True)}{us}"
                    f"<br><span style='color:{t.muted};font-size:10px'>"
                    f"{ci_pct}% CI "
                    f"[{_fmt_num(ba.bias_ci[0], signed=True)}, "
                    f"{_fmt_num(ba.bias_ci[1], signed=True)}]</span>"
                ),
                t.text,
            ),
            (
                ba.loa_lower,
                (
                    f"<b>Lower {loa_tag}</b>  {_fmt_num(ba.loa_lower, signed=True)}{us}"
                    f"<br><span style='color:{t.muted};font-size:10px'>"
                    f"{ci_pct}% CI "
                    f"[{_fmt_num(ba.loa_lower_ci[0], signed=True)}, "
                    f"{_fmt_num(ba.loa_lower_ci[1], signed=True)}]</span>"
                ),
                t.accent,
            ),
        ]

    spaced_y = _resolve_label_positions(
        [item[0] for item in raw_labels],
        y_range[0],
        y_range[1],
        min_gap_frac=0.115,
    )
    annotations: list[dict[str, Any]] = []
    leader_shapes: list[dict[str, Any]] = []
    for (orig_y, text_html, color), placed_y in zip(raw_labels, spaced_y):
        # Use paper x right outside plot edge so labels never collide with histogram
        annotations.append(
            {
                "x": 1.015,
                "xref": "paper",
                "y": placed_y,
                "yref": "y",
                "xanchor": "left",
                "yanchor": "middle",
                "text": text_html,
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 11, "color": color},
            }
        )
        # Subtle short leader line if collision spacing nudged the label noticeably
        if abs(placed_y - orig_y) > 0.015 * y_span:
            leader_shapes.append(
                {
                    "type": "line",
                    "x0": 1.001,
                    "x1": 1.012,
                    "xref": "paper",
                    "y0": orig_y,
                    "y1": placed_y,
                    "yref": "y",
                    "line": {"color": t.axis_line, "width": 0.9},
                }
            )

    # Whisper-quiet inline key strip at bottom-left (replaces boxed legend)
    key_parts = [
        f"<span style='color:{t.accent}'>●</span> Inside LoA ({int(np.sum(~out_mask)):,})",
    ]
    if n_out > 0:
        key_parts.append(
            f"<span style='color:{t.scatter_out_border}'>○</span> Outside LoA ({n_out:,})"
        )
    if n_flagged > 0:
        key_parts.append(
            f"<span style='color:{t.alert}'>●</span> Flagged ({n_flagged:,})"
        )
    if bayes_only:
        band_glyph = "rgba(165,180,252,0.58)" if t.name == "dark" else "rgba(71,85,105,0.48)"
        key_parts.append(
            f"<span style='color:{t.text}'>──</span> Bias · "
            f"<span style='color:{t.secondary}'>- -</span> LoA"
        )
        key_parts.append(f"<span style='color:{band_glyph}'>■</span> Bayes {hdi_pct} HDI")
    elif bayes_compare:
        key_parts.append(
            f"<span style='color:{t.text}'>──</span> Freq Bias · "
            f"<span style='color:{t.accent}'>- -</span> Freq LoA"
        )
        key_parts.append(f"<span style='color:{t.secondary}'>┄</span> Bayes {hdi_pct} HDI")
    else:
        band_glyph = "rgba(88,166,255,0.58)" if t.name == "dark" else "rgba(3,105,161,0.48)"
        key_parts.append(
            f"<span style='color:{t.text}'>──</span> Bias · "
            f"<span style='color:{t.accent}'>- -</span> LoA"
        )
        key_parts.append(
            f"<span style='color:{band_glyph}'>■</span> {round(100 * ba.confidence)}% CI"
        )
    if has_contours:
        key_parts.append(
            f"<span style='color:{t.contour_p50}'>—</span> P50 / "
            f"<span style='color:{t.contour_p95}'>- -</span> P95 contour"
        )
    if show_marginal:
        key_parts.append(f"<span style='color:{t.normal_ref}'>⋯</span> Normal ref")
    annotations.append(
        {
            "x": 0.0,
            "xref": "paper",
            "y": -0.145,
            "yref": "paper",
            "xanchor": "left",
            "yanchor": "top",
            "text": "   ·   ".join(key_parts),
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
        }
    )

    layout = _base_layout(
        t,
        title=title,
        subtitle=subtitle,
        height=560,
        margin={"l": 72, "r": 224, "t": 88, "b": 82},
    )
    layout["annotations"] = annotations
    if leader_shapes:
        layout["shapes"] = leader_shapes

    if show_marginal:
        xaxis_cfg = _style_axis(t, title=_axis_title("Mean of methods", unit))
        xaxis_cfg["range"] = x_range
        yaxis_cfg = _style_axis(t, title=_axis_title("Difference (device − ref)", unit))
        yaxis_cfg["range"] = y_range
        layout["xaxis"] = xaxis_cfg
        layout["yaxis"] = yaxis_cfg

        marg_x_cfg = _style_axis(t, title="Density", show_grid=False, show_line=True)
        marg_x_cfg["range"] = [0.0, marg_xmax]
        marg_x_cfg["showticklabels"] = False
        marg_x_cfg["ticks"] = ""
        marg_y_cfg = _style_axis(t, title="", show_grid=True, show_line=False)
        marg_y_cfg["range"] = y_range
        marg_y_cfg["showticklabels"] = False
        marg_y_cfg["ticks"] = ""
        layout["xaxis2"] = marg_x_cfg
        layout["yaxis2"] = marg_y_cfg
    else:
        xaxis_cfg = _style_axis(t, title=_axis_title("Mean of methods", unit))
        xaxis_cfg["range"] = x_range
        yaxis_cfg = _style_axis(t, title=_axis_title("Difference (device − ref)", unit))
        yaxis_cfg["range"] = y_range
        layout["xaxis"] = xaxis_cfg
        layout["yaxis"] = yaxis_cfg

    fig.update_layout(layout)
    return fig


# ---------------------------------------------------------------------------
# 2. Variance Components Decomposition
# ---------------------------------------------------------------------------


def plot_variance_components(
    vc: VarianceComponents | None = None,
    *,
    title: str = "Variance Components",
    unit: str = "",
    theme: ThemeName = "dark",
    bayes_summary: BayesianBlandAltmanSummary | Mapping[str, Any] | None = None,
    compare_freq: bool = False,
):
    """Visualize within-subject vs. between-subject variance with an ICC callout.

    Matches :func:`plot_bland_altman`'s single-mode vs. bake-off contract:

    - ``bayes_summary=None``: frequentist ANOVA only (hero KPIs, stacked share
      bar, horizontal SD lollipops).
    - ``bayes_summary=...``, ``compare_freq=False`` (default): Bayesian only
      (posterior mean ``ICC`` + HDI, ``σ_total`` posterior mean + HDI, stacked
      share bar from ``σ_between² / (σ_between² + σ_within²)``, horizontal HDI
      bars with posterior mean dots — no ANOVA diamonds). ``vc`` may be
      ``None`` in this mode.
    - ``bayes_summary=...``, ``compare_freq=True``: opt-in side-by-side bake-off
      overlay comparing ANOVA (``◆``) against Bayesian HDI bars (``●─``).
    """
    go, _, _ = _require_plotly()
    t = _get_theme(theme)
    us = _unit_suffix(unit)

    b_icc = _extract_param(bayes_summary, "icc")
    b_sb = _extract_param(bayes_summary, "sigma_between")
    b_sw = _extract_param(bayes_summary, "sigma_within")
    b_st = _extract_param(bayes_summary, "sigma_total")
    has_bayes = b_sb is not None and b_sw is not None and b_st is not None

    if vc is None and not has_bayes:
        raise ValueError(
            "Provide either vc or a bayes_summary containing "
            "sigma_between, sigma_within, and sigma_total"
        )
    if compare_freq and has_bayes and vc is None:
        raise ValueError("vc is required when compare_freq=True")

    bayes_only = has_bayes and not compare_freq
    bayes_compare = has_bayes and compare_freq
    b_family, b_hdi_prob, _ = (
        _extract_bayes_meta(bayes_summary) if (has_bayes or b_icc is not None) else ("", 0.94, None)
    )
    hdi_pct = f"{100 * b_hdi_prob:.0f}%"

    # Extract sample counts without leaking ANOVA statistics into pure Bayesian mode
    raw_b_n_obs = (
        bayes_summary.get("n_obs")
        if isinstance(bayes_summary, Mapping)
        else getattr(bayes_summary, "n_obs", None)
    )
    raw_b_n_subj = (
        bayes_summary.get("n_subjects")
        if isinstance(bayes_summary, Mapping)
        else getattr(bayes_summary, "n_subjects", None)
    )
    if bayes_only:
        n_obs = int(raw_b_n_obs) if raw_b_n_obs is not None else (int(vc.n_obs) if vc is not None else None)
        n_subjects = (
            int(raw_b_n_subj)
            if raw_b_n_subj is not None
            else (int(vc.n_subjects) if vc is not None else None)
        )
        n_eff = float("nan")
        unseparable = n_obs is not None and n_subjects is not None and n_obs == n_subjects
    else:
        assert vc is not None
        n_obs = int(vc.n_obs)
        n_subjects = int(vc.n_subjects)
        n_eff = float(vc.n_effective) if math.isfinite(vc.n_effective) else float("nan")
        unseparable = n_obs == n_subjects

    if bayes_only:
        assert b_sb is not None and b_sw is not None and b_st is not None
        sd_b = float(b_sb["mean"]) if math.isfinite(b_sb["mean"]) else 0.0
        sd_w = float(b_sw["mean"]) if math.isfinite(b_sw["mean"]) else 0.0
        sd_tot = float(b_st["mean"]) if math.isfinite(b_st["mean"]) else 0.0
        var_b = max(sd_b, 0.0) ** 2
        var_w = max(sd_w, 0.0) ** 2
        var_tot = var_b + var_w
        share_b = max(0.0, min(1.0, var_b / var_tot)) if var_tot > 0 else 0.0
        share_w = 1.0 - share_b if var_tot > 0 else 0.0
        icc = float(b_icc["mean"]) if (b_icc is not None and math.isfinite(b_icc["mean"])) else share_b
        show_icc_bracket = b_icc is not None
    else:
        assert vc is not None
        var_b = float(vc.var_between) if math.isfinite(vc.var_between) else 0.0
        var_w = float(vc.var_within) if math.isfinite(vc.var_within) else 0.0
        var_tot = float(vc.var_total) if math.isfinite(vc.var_total) else max(var_b + var_w, 0.0)
        sd_b = math.sqrt(max(var_b, 0.0))
        sd_w = math.sqrt(max(var_w, 0.0))
        sd_tot = math.sqrt(max(var_tot, 0.0))
        icc = float(vc.icc) if math.isfinite(vc.icc) else float("nan")
        share_b = max(0.0, min(1.0, var_b / var_tot)) if var_tot > 0 else 0.0
        share_w = 1.0 - share_b if var_tot > 0 else 0.0
        show_icc_bracket = bayes_compare and b_icc is not None

    # Subtitle
    sub_parts: list[str] = []
    if n_obs is not None:
        sub_parts.append(f"n = {n_obs:,}")
    if n_subjects is not None:
        sub_parts.append(f"{n_subjects:,} subjects")
    if not bayes_only and math.isfinite(n_eff):
        sub_parts.append(f"n_eff = {n_eff:.1f}")
    if unseparable:
        sub_parts.append(_badge_span("1 obs/subject · within unseparable", t.alert, t.alert_band))
    elif n_subjects is not None and n_subjects < _SMALL_N_THRESHOLD:
        sub_parts.append(_badge_span(f"N = {n_subjects} < 30", t.alert, t.alert_band))
    if bayes_only:
        sub_parts.append(
            f"<span style='color:{t.secondary};font-weight:500'>"
            f"Bayes {b_family} {hdi_pct} HDI</span>"
        )
    elif bayes_compare:
        sub_parts.append(
            f"<span style='color:{t.secondary};font-weight:500'>"
            f"ANOVA vs. Bayes {b_family} {hdi_pct} HDI</span>"
        )
    else:
        sub_parts.append(
            f"<span style='color:{t.accent};font-weight:500'>Freq ANOVA</span>"
        )
    subtitle = "  ·  ".join(sub_parts)

    fig = go.Figure()

    # --- Top axis (x2, y2): 100% stacked variance share bar ---
    share_prefix = "Bayes " if bayes_only else ""
    fig.add_trace(
        go.Bar(
            x=[share_b * 100.0],
            y=["Share"],
            orientation="h",
            xaxis="x2",
            yaxis="y2",
            marker={"color": t.accent, "line": {"color": t.paper_bg, "width": 1.5}},
            hovertemplate=(
                f"<b>Between-subject variance ({share_prefix}mean share)</b><br>"
                f"Share: {100 * share_b:.1f}%<br>"
                f"SD: {_fmt_num(sd_b)}{us}  ·  Var: {_fmt_num(var_b)}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Bar(
            x=[share_w * 100.0],
            y=["Share"],
            orientation="h",
            xaxis="x2",
            yaxis="y2",
            marker={"color": t.secondary, "line": {"color": t.paper_bg, "width": 1.5}},
            hovertemplate=(
                f"<b>Within-subject variance ({share_prefix}mean share)</b><br>"
                f"Share: {100 * share_w:.1f}%<br>"
                f"SD: {_fmt_num(sd_w)}{us}  ·  Var: {_fmt_num(var_w)}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # Overlay Bayesian ICC HDI bracket directly along stacked bar
    if show_icc_bracket:
        assert b_icc is not None
        icc_lo = b_icc["hdi_low"] * 100.0
        icc_hi = b_icc["hdi_high"] * 100.0
        icc_mu = b_icc["mean"] * 100.0
        fig.add_trace(
            go.Scatter(
                x=[icc_lo, icc_hi],
                y=["Share", "Share"],
                xaxis="x2",
                yaxis="y2",
                mode="lines",
                line={"color": t.paper_bg, "width": 4.2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[icc_lo, icc_hi],
                y=["Share", "Share"],
                xaxis="x2",
                yaxis="y2",
                mode="lines+markers",
                line={"color": t.text, "width": 1.8},
                marker={"symbol": "line-ns-open", "size": 10, "color": t.text, "line": {"width": 1.8}},
                hovertemplate=(
                    f"<b>Bayes ICC ({hdi_pct} HDI)</b><br>"
                    f"Mean: {b_icc['mean']:.3f}<br>"
                    f"HDI: [{b_icc['hdi_low']:.3f}, {b_icc['hdi_high']:.3f}]<extra></extra>"
                ),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[icc_mu],
                y=["Share"],
                xaxis="x2",
                yaxis="y2",
                mode="markers",
                marker={
                    "symbol": "circle",
                    "size": 8.5,
                    "color": t.text,
                    "line": {"color": t.paper_bg, "width": 1.1},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # --- Bottom axis (x, y): SD component comparison ---
    labels = ["Total SD", "Within-subject SD", "Between-subject SD"]
    comp_colors = [t.text, t.secondary, t.accent]
    anova_vals = [sd_tot, sd_w, sd_b]
    bayes_items = [b_st, b_sw, b_sb]

    if bayes_only:
        x_max_cand = max((bi["hdi_high"] for bi in bayes_items if bi is not None), default=1.0)
    else:
        x_max_cand = max(anova_vals) if anova_vals else 1.0
        if bayes_compare:
            for bi in bayes_items:
                if bi is not None:
                    x_max_cand = max(x_max_cand, bi["hdi_high"])
    sd_xmax = max(x_max_cand * 1.16, 1e-6)

    # Subtle baseline track bars for crisp horizontal readability
    for lbl, val, col, bi in zip(labels, anova_vals, comp_colors, bayes_items):
        fig.add_trace(
            go.Bar(
                x=[sd_xmax],
                y=[lbl],
                orientation="h",
                marker={"color": t.track_bg, "line": {"width": 0}},
                width=0.42,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if bayes_only and bi is not None:
            # Horizontal 94% HDI bar in component accent + posterior mean circle dot
            fig.add_trace(
                go.Scatter(
                    x=[bi["hdi_low"], bi["hdi_high"]],
                    y=[lbl, lbl],
                    mode="lines",
                    line={"color": col, "width": 5.4},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[bi["mean"]],
                    y=[lbl],
                    mode="markers",
                    marker={
                        "size": 11,
                        "color": col,
                        "symbol": "circle",
                        "line": {"color": t.paper_bg, "width": 1.6},
                    },
                    customdata=[[lbl, bi["hdi_low"], bi["hdi_high"]]],
                    hovertemplate=(
                        f"<b>%{{customdata[0]}} (Bayes {hdi_pct} HDI)</b><br>"
                        f"Posterior mean: %{{x:.3f}}{us}<br>"
                        f"HDI: [%{{customdata[1]:.3f}}, %{{customdata[2]:.3f}}]{us}<extra></extra>"
                    ),
                    showlegend=False,
                )
            )
        elif not bayes_compare:
            # Clean lollipop stem + marker for frequentist ANOVA SD
            fig.add_trace(
                go.Scatter(
                    x=[0.0, val],
                    y=[lbl, lbl],
                    mode="lines",
                    line={"color": col, "width": 5.0},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    if not bayes_only:
        # ANOVA point markers (diamond strictly in opt-in compare_freq=True bake-off)
        fig.add_trace(
            go.Scatter(
                x=anova_vals,
                y=labels,
                mode="markers",
                marker={
                    "size": 12 if not bayes_compare else 10,
                    "color": comp_colors,
                    "symbol": "circle" if not bayes_compare else "diamond",
                    "line": {"color": t.paper_bg, "width": 1.6},
                },
                hovertemplate=(
                    "<b>%{y} (ANOVA)</b><br>"
                    f"SD: %{{x:.3f}}{us}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # Bayesian HDI overlay bars (opt-in compare_freq=True; shifted vertically for separation)
    if bayes_compare:
        y_num = {"Total SD": 0, "Within-subject SD": 1, "Between-subject SD": 2}
        for lbl, bi in zip(labels, bayes_items):
            if bi is None:
                continue
            y_pos = y_num[lbl] - 0.24
            fig.add_trace(
                go.Scatter(
                    x=[bi["hdi_low"], bi["hdi_high"]],
                    y=[y_pos, y_pos],
                    yaxis="y3",
                    mode="lines",
                    line={"color": t.secondary, "width": 4.8},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[bi["mean"]],
                    y=[y_pos],
                    yaxis="y3",
                    mode="markers",
                    marker={
                        "size": 8.5,
                        "color": t.secondary,
                        "symbol": "circle",
                        "line": {"color": t.paper_bg, "width": 1.3},
                    },
                    customdata=[[lbl, bi["hdi_low"], bi["hdi_high"]]],
                    hovertemplate=(
                        f"<b>%{{customdata[0]}} (Bayes {hdi_pct} HDI)</b><br>"
                        f"Mean: %{{x:.3f}}{us}<br>"
                        f"HDI: [%{{customdata[1]:.3f}}, %{{customdata[2]:.3f}}]{us}<extra></extra>"
                    ),
                    showlegend=False,
                )
            )

    # Annotations: hero KPI row + stacked bar direct labels + right-edge SD readouts
    annotations: list[dict[str, Any]] = []

    icc_str = f"{icc:.2f}" if math.isfinite(icc) else "n/a"
    if bayes_only and b_icc is not None:
        icc_sub = (
            f"<span style='color:{t.secondary}'>"
            f"{hdi_pct} HDI [{b_icc['hdi_low']:.2f}, {b_icc['hdi_high']:.2f}]</span>"
        )
    else:
        icc_sub = f"between-subject share ({100 * icc:.1f}%)" if math.isfinite(icc) else "undefined"
        if bayes_compare and b_icc is not None:
            icc_sub += f"  ·  Bayes [{b_icc['hdi_low']:.2f}, {b_icc['hdi_high']:.2f}]"

    if bayes_only:
        assert b_st is not None
        kpi2_html = (
            f"<span style='font-size:26px;font-weight:600;color:{t.text}'>"
            f"{_fmt_num(b_st['mean'])}{us}</span>"
            f"<br><span style='font-size:10.5px;color:{t.secondary}'>"
            f"{hdi_pct} HDI [{_fmt_num(b_st['hdi_low'])}, {_fmt_num(b_st['hdi_high'])}]</span>"
        )
        kpi3_label = "SUBJECTS"
        subj_str = f"{n_subjects:,}" if n_subjects is not None else "n/a"
        obs_tail = (
            f"<span style='font-size:11.5px;color:{t.muted}'> / {n_obs:,} obs</span>"
            if n_obs is not None
            else ""
        )
        kpi3_html = (
            f"<span style='font-size:26px;font-weight:600;color:{t.text}'>{subj_str}</span>"
            f"{obs_tail}"
        )
    else:
        kpi2_html = (
            f"<span style='font-size:26px;font-weight:600;color:{t.text}'>"
            f"{_fmt_num(sd_tot)}{us}</span>"
        )
        kpi3_label = "EFFECTIVE N"
        kpi3_html = (
            f"<span style='font-size:26px;font-weight:600;color:{t.text}'>"
            f"{f'{n_eff:.1f}' if math.isfinite(n_eff) else 'n/a'}</span>"
            f"<span style='font-size:11.5px;color:{t.muted}'> / {n_obs}</span>"
        )

    kpi2_x = 0.56 if bayes_only else 0.62
    kpi3_x = 0.81 if bayes_only else 0.84

    # Split label and hero value into separate annotations so mixed font sizes never collide.
    annotations.extend(
        [
            {
                "x": 0.0,
                "xref": "paper",
                "y": 0.935,
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "bottom",
                "text": "ICC (CLUSTER RATIO)",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
            },
            {
                "x": 0.0,
                "xref": "paper",
                "y": 0.920,
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "top",
                "text": (
                    f"<span style='font-size:31px;font-weight:700;color:{t.accent}'>{icc_str}</span>"
                    f"<span style='font-size:11.5px;color:{t.muted}'>&nbsp;&nbsp;{icc_sub}</span>"
                ),
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK},
            },
            {
                "x": kpi2_x,
                "xref": "paper",
                "y": 0.935,
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "bottom",
                "text": "TOTAL SD (σ<sub>total</sub>)",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
            },
            {
                "x": kpi2_x,
                "xref": "paper",
                "y": 0.920,
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "top",
                "text": kpi2_html,
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK},
            },
            {
                "x": kpi3_x,
                "xref": "paper",
                "y": 0.935,
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "bottom",
                "text": kpi3_label,
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
            },
            {
                "x": kpi3_x,
                "xref": "paper",
                "y": 0.920,
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "top",
                "text": kpi3_html,
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK},
            },
        ]
    )

    # Stacked bar section label, practical takeaway hint & direct percentage labels
    bracket_key = ""
    if show_icc_bracket:
        bracket_lbl = f"ICC {hdi_pct} HDI" if bayes_only else f"Bayes ICC {hdi_pct} HDI"
        bracket_key = (
            f"  &nbsp;&nbsp;&nbsp;  <span style='color:{t.text};font-size:10.5px'>"
            f"●─┤ {bracket_lbl}</span>"
        )
    annotations.append(
        {
            "x": 0.0,
            "xref": "paper",
            "y": 0.735,
            "yref": "paper",
            "xanchor": "left",
            "yanchor": "bottom",
            "text": (
                f"<span style='color:{t.accent};font-weight:600'>■ Between-subject</span> "
                f"{100 * share_b:.1f}%  &nbsp;&nbsp;&nbsp;  "
                f"<span style='color:{t.secondary};font-weight:600'>■ Within-subject</span> "
                f"{100 * share_w:.1f}%"
                + bracket_key
            ),
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 11.5, "color": t.muted},
        }
    )
    annotations.append(
        {
            "x": 0.0,
            "xref": "paper",
            "y": 0.585,
            "yref": "paper",
            "xanchor": "left",
            "yanchor": "top",
            "text": (
                "<i>Describes how total disagreement splits across people (between) "
                "vs. repeat measurements (within).</i>"
            ),
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
        }
    )

    # Inside-bar labels when segment is wide enough and clear of the Bayes HDI bracket
    b_lo_pct = b_icc["hdi_low"] * 100.0 if show_icc_bracket and b_icc is not None else float("inf")
    b_hi_pct = b_icc["hdi_high"] * 100.0 if show_icc_bracket and b_icc is not None else float("-inf")
    b_label_x = share_b * 50.0
    if share_b >= 0.16 and not (b_lo_pct - 6.0 <= b_label_x <= b_hi_pct + 6.0):
        annotations.append(
            {
                "x": b_label_x,
                "xref": "x2",
                "y": "Share",
                "yref": "y2",
                "text": f"<b>{100 * share_b:.1f}%</b>",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 11.5, "color": t.paper_bg},
            }
        )
    w_label_x = share_b * 100.0 + share_w * 50.0
    if share_w >= 0.16 and not (b_lo_pct - 6.0 <= w_label_x <= b_hi_pct + 6.0):
        annotations.append(
            {
                "x": w_label_x,
                "xref": "x2",
                "y": "Share",
                "yref": "y2",
                "text": f"<b>{100 * share_w:.1f}%</b>",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 11.5, "color": t.paper_bg},
            }
        )

    # Section title for SD panel
    if bayes_only:
        sd_key_suffix = (
            f"   <span style='color:{t.muted};font-weight:400'>·   "
            f"●─ Posterior mean &amp; {hdi_pct} HDI</span>"
        )
    elif bayes_compare:
        sd_key_suffix = (
            f"   <span style='color:{t.muted};font-weight:400'>·   "
            f"◆ ANOVA   <span style='color:{t.secondary}'>●─</span> Bayes {hdi_pct} HDI</span>"
        )
    else:
        sd_key_suffix = ""
    annotations.append(
        {
            "x": 0.0,
            "xref": "paper",
            "y": 0.490,
            "yref": "paper",
            "xanchor": "left",
            "yanchor": "bottom",
            "text": "STANDARD DEVIATION COMPONENTS" + sd_key_suffix,
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 11, "color": t.muted},
        }
    )

    # Right-edge exact SD readouts
    for lbl, val, bi in zip(labels, anova_vals, bayes_items):
        if bayes_only and bi is not None:
            txt = (
                f"<b>{_fmt_num(bi['mean'])}{us}</b>"
                f"<br><span style='color:{t.secondary};font-size:10px'>"
                f"{hdi_pct} HDI [{_fmt_num(bi['hdi_low'])}, {_fmt_num(bi['hdi_high'])}]</span>"
            )
        elif bayes_compare and bi is not None:
            txt = (
                f"<b>{_fmt_num(val)}{us}</b>"
                f"<br><span style='color:{t.secondary};font-size:10px'>"
                f"Bayes {_fmt_num(bi['mean'])} [{_fmt_num(bi['hdi_low'])}, {_fmt_num(bi['hdi_high'])}]</span>"
            )
        else:
            txt = f"<b>{_fmt_num(val)}{us}</b>"
        annotations.append(
            {
                "x": 1.018,
                "xref": "paper",
                "y": lbl,
                "yref": "y",
                "xanchor": "left",
                "yanchor": "middle",
                "text": txt,
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 11.5, "color": t.text},
            }
        )

    layout = _base_layout(
        t,
        title=title,
        subtitle=subtitle,
        height=520,
        margin={"l": 146, "r": 182, "t": 88, "b": 62},
    )
    layout["barmode"] = "stack"
    layout["annotations"] = annotations
    layout["shapes"] = [
        {
            "type": "line",
            "x0": 0.0,
            "x1": 1.0,
            "xref": "paper",
            "y0": 0.768,
            "y1": 0.768,
            "yref": "paper",
            "line": {"color": t.border, "width": 1},
        }
    ]

    # Top stacked share bar domain
    layout["xaxis2"] = {
        "domain": [0.0, 1.0],
        "anchor": "y2",
        "range": [0.0, 100.0],
        "showgrid": False,
        "showline": False,
        "showticklabels": False,
        "ticks": "",
    }
    layout["yaxis2"] = {
        "domain": [0.605, 0.718],
        "anchor": "x2",
        "showgrid": False,
        "showline": False,
        "showticklabels": False,
        "ticks": "",
    }

    # Bottom SD comparison domain
    x_cfg = _style_axis(t, title=_axis_title("Standard deviation", unit), show_grid=True)
    x_cfg["domain"] = [0.0, 1.0]
    x_cfg["anchor"] = "y"
    x_cfg["range"] = [0.0, sd_xmax]
    y_cfg = _style_axis(t, title="", show_grid=False, show_line=False)
    y_cfg["domain"] = [0.025, 0.460]
    y_cfg["anchor"] = "x"
    y_cfg["categoryorder"] = "array"
    y_cfg["categoryarray"] = labels
    y_cfg["tickfont"] = {"size": 12, "color": t.text, "family": FONT_STACK}
    layout["xaxis"] = x_cfg
    layout["yaxis"] = y_cfg

    if bayes_compare:
        layout["yaxis3"] = {
            "domain": [0.025, 0.460],
            "overlaying": "y",
            "anchor": "x",
            "range": [-0.5, 2.5],
            "showgrid": False,
            "showline": False,
            "zeroline": False,
            "showticklabels": False,
            "ticks": "",
        }

    fig.update_layout(layout)
    return fig


# ---------------------------------------------------------------------------
# 3. Sadler Variance Function Diagnostic
# ---------------------------------------------------------------------------


def _binned_empirical_sd(u: np.ndarray, d: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute quantile-binned sample SD of differences across magnitude u."""
    quantiles = np.linspace(0.0, 1.0, max(3, n_bins + 1))
    edges = np.unique(np.quantile(u, quantiles))
    if edges.size < 3:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    centers, sds, counts, los, his = [], [], [], [], []
    for i in range(edges.size - 1):
        if i == edges.size - 2:
            mask = (u >= edges[i]) & (u <= edges[i + 1])
        else:
            mask = (u >= edges[i]) & (u < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt < 4:
            continue
        centers.append(float(np.median(u[mask])))
        sds.append(float(np.std(d[mask], ddof=1)))
        counts.append(cnt)
        los.append(float(edges[i]))
        his.append(float(edges[i + 1]))
    return (
        np.asarray(centers, float),
        np.asarray(sds, float),
        np.asarray(counts, int),
        np.asarray(los, float),
        np.asarray(his, float),
    )


def plot_sadler_variance(
    fit: VarianceFunctionFit | SadlerBlandAltman,
    u,
    diff,
    *,
    title: str = "Sadler Variance Function",
    x_label: str = "Magnitude",
    unit: str = "",
    theme: ThemeName = "dark",
    n_bins: int = 8,
):
    """Plot empirical ``|diff|``, binned SDs, and fitted Sadler SD curve + 95% CI.

    Accepts either a :class:`agreekit.VarianceFunctionFit` or a full
    :class:`agreekit.SadlerBlandAltman` result.
    """
    go, _, _ = _require_plotly()
    t = _get_theme(theme)
    us = _unit_suffix(unit)

    if isinstance(fit, SadlerBlandAltman):
        vf = fit.fit
        bp_raw: BreuschPaganResult = fit.bp_raw
        bp_norm: BreuschPaganResult = fit.bp_normalized
    else:
        vf = fit
        try:
            bp_raw = breusch_pagan_test(diff, u)
        except ValueError:
            bp_raw = BreuschPaganResult(statistic=float("nan"), p_value=float("nan"), df=1, n=0)
        try:
            bp_norm = breusch_pagan_test(diff, u, vf)
        except ValueError:
            bp_norm = BreuschPaganResult(statistic=float("nan"), p_value=float("nan"), df=1, n=0)

    uu = _clean_1d(u, "u")
    dd = _clean_1d(diff, "diff")
    if uu.shape != dd.shape:
        raise ValueError("u and diff must have the same length")

    abs_d = np.abs(dd - np.mean(dd))
    homo_sd = float(np.std(dd, ddof=1))

    # Smooth curve grid over observed magnitude domain
    u_min, u_max = float(uu.min()), float(uu.max())
    u_span = max(u_max - u_min, 1e-6)
    u_grid = np.linspace(u_min, u_max, 140)
    sd_curve = vf.predict_sd(u_grid)
    sd_hw = vf.sd_uncertainty(u_grid)
    valid_curve = np.isfinite(sd_curve) & np.isfinite(sd_hw)
    n_invalid = int(np.sum(~valid_curve))
    ci_lo = np.where(valid_curve, np.maximum(sd_curve - sd_hw, 0.0), np.nan)
    ci_hi = np.where(valid_curve, sd_curve + sd_hw, np.nan)

    # Binned empirical SDs
    bin_x, bin_sd, bin_n, bin_lo, bin_hi = _binned_empirical_sd(uu, dd, n_bins)

    # Honest y-range scaling: keep the Sadler curve & binned SDs legible even
    # when a handful of extreme artifacts (e.g. BIDMC |diff| = 39) exist, while
    # explicitly annotating any points above the viewport (all remain zoomable!).
    curve_top = float(np.nanmax(ci_hi)) if np.any(valid_curve) else homo_sd
    bin_top = float(bin_sd.max()) if bin_sd.size else homo_sd
    ref_top = max(curve_top, bin_top, homo_sd, 1e-6)
    raw_top = float(abs_d.max())
    if raw_top > 3.2 * ref_top:
        # Expand generously to show most whisper points without flattening the curve
        p97 = float(np.quantile(abs_d, 0.97))
        y_max = max(ref_top * 1.48, min(raw_top * 1.05, p97 * 1.18))
    else:
        y_max = max(raw_top * 1.08, ref_top * 1.25)
    n_clipped = int(np.sum(abs_d > y_max))

    model_label = _MODEL_LABELS.get(vf.model, vf.model.replace("_", " ").title())
    ci_pct = round(100 * vf.confidence)

    # Subtitle
    sub_parts = [
        f"n = {dd.size:,}",
        f"{model_label} model",
        f"φ = {vf.dispersion:.2f}",
    ]
    if bp_raw.p_value < 0.05:
        sub_parts.append(
            _badge_span(
                f"heteroscedastic (raw BP p = {_fmt_p(bp_raw.p_value, html_sup=False)})",
                t.alert,
                t.alert_band,
            )
        )
    else:
        sub_parts.append("no strong raw heteroscedasticity")
    if n_invalid > 0:
        sub_parts.append(
            _badge_span(f"{n_invalid} grid pts f(U) < 0", t.alert, t.alert_band)
        )
    subtitle = "  ·  ".join(sub_parts)

    fig = go.Figure()

    # 1. Empirical |diff - bias| whisper scatter
    fig.add_trace(
        go.Scatter(
            x=uu,
            y=abs_d,
            mode="markers",
            marker={
                "size": 4.2 if dd.size > 400 else 5.8,
                "color": t.scatter_whisper,
                "line": {"width": 0},
            },
            customdata=dd,
            hovertemplate=(
                f"<b>{html.escape(x_label)}</b>: %{{x:.2f}}{us}<br>"
                f"<b>|d − bias|</b>: %{{y:.2f}}{us}<br>"
                f"<b>Raw diff</b>: %{{customdata:+.2f}}{us}<extra></extra>"
            ),
            showlegend=False,
        )
    )

    # 2. Homoscedastic baseline
    x_range = [u_min - 0.03 * u_span, u_max + 0.03 * u_span]
    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=[homo_sd, homo_sd],
            mode="lines",
            line={"color": t.ref_line, "width": 1.5, "dash": "dash"},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # 3. Sadler 95% CI ribbon + curve (split cleanly across any NaN gaps)
    if np.any(valid_curve):
        # Find contiguous valid segments
        idx = np.where(valid_curve)[0]
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for seg in np.split(idx, splits):
            if seg.size < 2:
                continue
            ug = u_grid[seg]
            lo_s = ci_lo[seg]
            hi_s = ci_hi[seg]
            sc = sd_curve[seg]
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([ug, ug[::-1]]),
                    y=np.concatenate([hi_s, lo_s[::-1]]),
                    fill="toself",
                    fillcolor=t.accent_band,
                    line={"width": 0},
                    mode="lines",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=ug,
                    y=sc,
                    mode="lines",
                    line={"color": t.accent, "width": 2.6},
                    customdata=np.column_stack([lo_s, hi_s]),
                    hovertemplate=(
                        f"<b>{html.escape(x_label)}</b>: %{{x:.2f}}{us}<br>"
                        f"<b>Sadler SD</b>: %{{y:.2f}}{us}<br>"
                        f"<b>{ci_pct}% CI</b>: [%{{customdata[0]:.2f}}, %{{customdata[1]:.2f}}]{us}"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                )
            )

    # 4. Binned empirical SD markers
    if bin_x.size > 0:
        bin_pred = vf.predict_sd(bin_x)
        fig.add_trace(
            go.Scatter(
                x=bin_x,
                y=bin_sd,
                mode="markers",
                marker={
                    "size": 9.5,
                    "color": t.secondary,
                    "symbol": "diamond",
                    "line": {"color": t.paper_bg, "width": 1.3},
                },
                customdata=np.column_stack([bin_lo, bin_hi, bin_n, bin_pred]),
                hovertemplate=(
                    f"<b>Bin</b>: [%{{customdata[0]:.1f}}, %{{customdata[1]:.1f}}]{us}<br>"
                    "<b>n</b>: %{customdata[2]:d}<br>"
                    f"<b>Empirical SD</b>: %{{y:.2f}}{us}<br>"
                    f"<b>Model SD</b>: %{{customdata[3]:.2f}}{us}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    # 5. Direct right-edge annotations with collision spacing
    if np.any(valid_curve):
        end_sd = float(sd_curve[valid_curve][-1])
    else:
        end_sd = homo_sd
    raw_labels = [
        (
            end_sd,
            (
                "<b>Sadler SD curve</b>"
                f"<br><span style='color:{t.muted};font-size:10px'>{model_label} · {ci_pct}% CI</span>"
            ),
            t.accent,
        ),
        (
            homo_sd,
            f"<b>Homoscedastic</b>  {_fmt_num(homo_sd)}{us}",
            t.muted,
        ),
    ]
    spaced_y = _resolve_label_positions([item[0] for item in raw_labels], 0.0, y_max, min_gap_frac=0.11)
    annotations: list[dict[str, Any]] = []
    leader_shapes: list[dict[str, Any]] = []
    for (orig_y, text_html, col), py in zip(raw_labels, spaced_y):
        annotations.append(
            {
                "x": 1.016,
                "xref": "paper",
                "y": py,
                "yref": "y",
                "xanchor": "left",
                "yanchor": "middle",
                "text": text_html,
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 11, "color": col},
            }
        )
        if abs(py - orig_y) > 0.015 * y_max:
            leader_shapes.append(
                {
                    "type": "line",
                    "x0": 1.001,
                    "x1": 1.012,
                    "xref": "paper",
                    "y0": orig_y,
                    "y1": py,
                    "yref": "y",
                    "line": {"color": t.axis_line, "width": 0.9},
                }
            )

    # 6. Direct Breusch–Pagan callout placed in the quieter upper corner
    first_sd = float(sd_curve[valid_curve][0]) if np.any(valid_curve) else homo_sd
    bp_x = 0.025 if first_sd < end_sd else 0.975
    bp_xanchor = "left" if first_sd < end_sd else "right"
    raw_color = t.alert if bp_raw.p_value < 0.05 else t.text
    if not math.isfinite(bp_norm.p_value):
        norm_color = t.muted
        norm_status = "n/a"
    elif bp_norm.p_value >= 0.05:
        norm_color = t.good
        norm_status = "stabilized"
    else:
        norm_color = t.alert
        norm_status = "residual trend"
    annotations.append(
        {
            "x": bp_x,
            "xref": "paper",
            "y": 0.96,
            "yref": "paper",
            "xanchor": bp_xanchor,
            "yanchor": "top",
            "align": "left",
            "bgcolor": t.surface_bg,
            "bordercolor": t.border,
            "borderwidth": 1,
            "borderpad": 8,
            "text": (
                f"<span style='font-size:10px;font-weight:600;color:{t.muted}'>"
                "BREUSCH–PAGAN TEST</span><br>"
                f"<span style='color:{raw_color}'><b>Raw:</b> χ² = {_fmt_num(bp_raw.statistic, 2)}, "
                f"p = {_fmt_p(bp_raw.p_value)}</span><br>"
                f"<span style='color:{norm_color}'><b>Normalized:</b> χ² = {_fmt_num(bp_norm.statistic, 2)}, "
                f"p = {_fmt_p(bp_norm.p_value)} ({norm_status})</span>"
            ),
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 11, "color": t.text},
        }
    )

    if n_clipped > 0:
        annotations.append(
            {
                "x": 0.985 if bp_xanchor == "left" else 0.015,
                "xref": "paper",
                "y": 0.96,
                "yref": "paper",
                "xanchor": "right" if bp_xanchor == "left" else "left",
                "yanchor": "top",
                "text": (
                    f"<span style='color:{t.alert};font-weight:500'>"
                    f"↑ {n_clipped} artifact pts &gt; {_fmt_num(y_max)}{us}</span>"
                    f"<br><span style='color:{t.muted};font-size:10px'>"
                    f"max |d−bias| = {_fmt_num(raw_top)}{us} (zoom out to view)</span>"
                ),
                "align": "right" if bp_xanchor == "left" else "left",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
            }
        )

    # Inline whisper key strip
    annotations.append(
        {
            "x": 0.0,
            "xref": "paper",
            "y": -0.155,
            "yref": "paper",
            "xanchor": "left",
            "yanchor": "top",
            "text": (
                f"<span style='color:{t.muted}'>•</span> |d − bias|   ·   "
                f"<span style='color:{t.secondary}'>◆</span> Binned SD   ·   "
                f"<span style='color:{t.accent}'>──</span> Sadler SD + {ci_pct}% CI   ·   "
                f"<span style='color:{t.ref_line}'>┄</span> Homoscedastic SD"
            ),
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
        }
    )

    layout = _base_layout(
        t,
        title=title,
        subtitle=subtitle,
        height=540,
        margin={"l": 70, "r": 212, "t": 88, "b": 84},
    )
    layout["annotations"] = annotations
    if leader_shapes:
        layout["shapes"] = leader_shapes
    x_cfg = _style_axis(t, title=_axis_title(x_label, unit))
    x_cfg["range"] = x_range
    y_cfg = _style_axis(t, title=_axis_title("Absolute residual / SD", unit))
    y_cfg["range"] = [0.0, y_max]
    layout["xaxis"] = x_cfg
    layout["yaxis"] = y_cfg
    fig.update_layout(layout)
    return fig


# ---------------------------------------------------------------------------
# 4. Aggressor False-Alarm Rates & Clopper–Pearson Upper Bounds
# ---------------------------------------------------------------------------


def plot_aggressor_bounds(
    metrics: AggressorResult | Mapping[str, AggressorResult],
    *,
    target_rate: float | None = None,
    title: str = "Aggressor False-Alarm Bounds",
    theme: ThemeName = "dark",
):
    """Plot observed false-alarm rates and exact Clopper–Pearson upper bounds.

    Accepts a single :class:`agreekit.AggressorResult` (comparing ``Gated False
    Alarm`` and ``Total False Alarm``) or a mapping ``{label: AggressorResult}``
    for side-by-side scenario inspection.
    """
    go, _, _ = _require_plotly()
    t = _get_theme(theme)

    if target_rate is not None and not (math.isfinite(target_rate) and 0.0 < target_rate < 1.0):
        raise ValueError("target_rate must lie strictly between 0 and 1")

    if isinstance(metrics, AggressorResult):
        single = metrics
        rows = [
            (
                "Total False Alarm",
                single.total_false_alarm_rate,
                single.total_upper_bound,
                single.n_false_alarms,
                single.n_total,
                single.confidence,
            ),
            (
                "Gated False Alarm",
                single.false_alarm_rate,
                single.upper_bound,
                single.n_false_alarms,
                single.n_gated,
                single.confidence,
            ),
        ]
        conf_pct = round(100 * single.confidence)
        any_breach = target_rate is not None and any(r[2] > target_rate for r in rows)
        sub_parts = [
            f"{single.n_false_alarms} false alarms",
            f"{single.n_gated:,} / {single.n_total:,} gated",
            f"Clopper–Pearson {conf_pct}% upper bound",
        ]
        if target_rate is not None:
            if any_breach:
                sub_parts.append(_badge_span(f"EXCEEDS {_fmt_pct(target_rate)} TARGET", t.alert, t.alert_band))
            else:
                sub_parts.append(_badge_span(f"WITHIN {_fmt_pct(target_rate)} TARGET", t.good, t.good_band))
        subtitle = "  ·  ".join(sub_parts)
    elif isinstance(metrics, Mapping) and metrics:
        single = None
        rows = []
        confs = set()
        for label, res in reversed(list(metrics.items())):
            confs.add(res.confidence)
            rows.append(
                (
                    f"{label} · Total",
                    res.total_false_alarm_rate,
                    res.total_upper_bound,
                    res.n_false_alarms,
                    res.n_total,
                    res.confidence,
                )
            )
            rows.append(
                (
                    f"{label} · Gated",
                    res.false_alarm_rate,
                    res.upper_bound,
                    res.n_false_alarms,
                    res.n_gated,
                    res.confidence,
                )
            )
        conf_pct = round(100 * next(iter(confs)))
        any_breach = target_rate is not None and any(r[2] > target_rate for r in rows)
        subtitle = f"{len(metrics)} scenarios  ·  Clopper–Pearson {conf_pct}% one-sided upper bounds"
        if target_rate is not None:
            badge = (
                _badge_span(f"BREACH > {_fmt_pct(target_rate)}", t.alert, t.alert_band)
                if any_breach
                else _badge_span(f"ALL ≤ {_fmt_pct(target_rate)}", t.good, t.good_band)
            )
            subtitle += f"  ·  {badge}"
    else:
        raise ValueError("metrics must be an AggressorResult or non-empty mapping of AggressorResult")

    # Compute x-axis range (percent scale for instant human scanning!)
    max_val = max(r[2] for r in rows)
    if target_rate is not None:
        max_val = max(max_val, target_rate)
    x_max_pct = max(max_val * 100.0 * 1.24, 1.0)
    x_max_pct = min(105.0, x_max_pct) if max_val <= 1.0 else x_max_pct

    fig = go.Figure()
    labels = [r[0] for r in rows]

    for lbl, rate, upper, n_fa, denom, conf in rows:
        breach = target_rate is not None and upper > target_rate
        bar_col = t.alert if breach else t.accent
        band_col = t.alert_band if breach else t.accent_band_strong
        obs_pct = rate * 100.0 if math.isfinite(rate) else 0.0
        up_pct = upper * 100.0
        cp_pct = round(100 * conf)

        # Subtle background track
        fig.add_trace(
            go.Bar(
                x=[x_max_pct],
                y=[lbl],
                orientation="h",
                width=0.40,
                marker={"color": t.track_bg, "line": {"width": 0}},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # CI span (0 -> Clopper-Pearson upper bound)
        fig.add_trace(
            go.Bar(
                x=[up_pct],
                y=[lbl],
                orientation="h",
                width=0.40,
                marker={"color": band_col, "line": {"width": 0}},
                hovertemplate=(
                    f"<b>{html.escape(lbl)}</b><br>"
                    f"Observed: {n_fa} / {denom:,} ({_fmt_pct(rate, 2) if math.isfinite(rate) else 'n/a'})<br>"
                    f"{cp_pct}% upper bound: <b>{up_pct:.2f}%</b>"
                    + (
                        f"<br><span style='color:{t.alert}'><b>Exceeds target {_fmt_pct(target_rate)}</b></span>"
                        if breach and target_rate is not None
                        else ""
                    )
                    + "<extra></extra>"
                ),
                showlegend=False,
            )
        )
        # Solid observed rate bar if > 0
        if math.isfinite(rate) and obs_pct > 0:
            fig.add_trace(
                go.Bar(
                    x=[obs_pct],
                    y=[lbl],
                    orientation="h",
                    width=0.40,
                    marker={"color": bar_col, "line": {"width": 0}},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        # Halo behind upper bound cap when breaching target
        if breach:
            fig.add_trace(
                go.Scatter(
                    x=[up_pct],
                    y=[lbl],
                    mode="markers",
                    marker={"size": 19, "color": t.alert_halo, "line": {"width": 0}},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        # Upper bound crisp vertical cap marker
        fig.add_trace(
            go.Scatter(
                x=[up_pct],
                y=[lbl],
                mode="markers",
                marker={
                    "symbol": "diamond",
                    "size": 10.5,
                    "color": bar_col,
                    "line": {"color": t.paper_bg, "width": 1.3},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Observed rate dot
        if math.isfinite(rate):
            fig.add_trace(
                go.Scatter(
                    x=[obs_pct],
                    y=[lbl],
                    mode="markers",
                    marker={
                        "symbol": "circle",
                        "size": 10.0,
                        "color": t.paper_bg,
                        "line": {"color": bar_col, "width": 2.4},
                    },
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # Target rate vertical threshold line
    shapes: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    if target_rate is not None:
        tr_pct = target_rate * 100.0
        shapes.append(
            {
                "type": "line",
                "x0": tr_pct,
                "x1": tr_pct,
                "xref": "x",
                "y0": 0.0,
                "y1": 1.0,
                "yref": "y domain",
                "line": {"color": t.alert if any_breach else t.good, "width": 1.8, "dash": "dash"},
            }
        )
        annotations.append(
            {
                "x": tr_pct,
                "xref": "x",
                "y": 1.02,
                "yref": "y domain",
                "xanchor": "center",
                "yanchor": "bottom",
                "text": f"<b>Target {tr_pct:.1f}%</b>",
                "showarrow": False,
                "font": {
                    "family": FONT_STACK,
                    "size": 11,
                    "color": t.alert if any_breach else t.good,
                },
            }
        )

    # Hero KPI strip for single AggressorResult
    has_hero = single is not None
    if single is not None:
        shapes.append(
            {
                "type": "line",
                "x0": 0.0,
                "x1": 1.0,
                "xref": "paper",
                "y0": 0.72,
                "y1": 0.72,
                "yref": "paper",
                "line": {"color": t.border, "width": 1},
            }
        )
        annotations.extend(
            [
                {
                    "x": 0.0,
                    "xref": "paper",
                    "y": 0.915,
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "text": "SUPPRESSION EFFICIENCY",
                    "showarrow": False,
                    "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
                },
                {
                    "x": 0.0,
                    "xref": "paper",
                    "y": 0.895,
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "top",
                    "text": (
                        f"<span style='font-size:28px;font-weight:700;color:{t.accent}'>"
                        f"{100 * single.suppression_efficiency:.1f}%</span>"
                        f"<span style='font-size:11px;color:{t.muted}'>  ({single.n_suppressed:,} rejected)</span>"
                    ),
                    "align": "left",
                    "showarrow": False,
                    "font": {"family": FONT_STACK},
                },
                {
                    "x": 0.44,
                    "xref": "paper",
                    "y": 0.915,
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "text": "GATING YIELD",
                    "showarrow": False,
                    "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
                },
                {
                    "x": 0.44,
                    "xref": "paper",
                    "y": 0.895,
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "top",
                    "text": (
                        f"<span style='font-size:28px;font-weight:600;color:{t.text}'>"
                        f"{100 * single.gating_yield:.1f}%</span>"
                        f"<span style='font-size:11px;color:{t.muted}'>  ({single.n_gated:,} passed)</span>"
                    ),
                    "align": "left",
                    "showarrow": False,
                    "font": {"family": FONT_STACK},
                },
                {
                    "x": 0.80,
                    "xref": "paper",
                    "y": 0.915,
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "text": "FALSE ALARMS",
                    "showarrow": False,
                    "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
                },
                {
                    "x": 0.80,
                    "xref": "paper",
                    "y": 0.895,
                    "yref": "paper",
                    "xanchor": "left",
                    "yanchor": "top",
                    "text": (
                        f"<span style='font-size:28px;font-weight:600;"
                        f"color:{t.alert if any_breach else t.text}'>{single.n_false_alarms}</span>"
                        f"<span style='font-size:11px;color:{t.muted}'>  of {single.n_total:,} windows</span>"
                    ),
                    "align": "left",
                    "showarrow": False,
                    "font": {"family": FONT_STACK},
                },
            ]
        )

    # Right-edge direct numeric annotations
    for lbl, rate, upper, n_fa, denom, conf in rows:
        breach = target_rate is not None and upper > target_rate
        up_col = t.alert if breach else t.text
        obs_str = f"{100 * rate:.2f}%" if math.isfinite(rate) else "n/a"
        cp_pct = round(100 * conf)
        annotations.append(
            {
                "x": 1.018,
                "xref": "paper",
                "y": lbl,
                "yref": "y",
                "xanchor": "left",
                "yanchor": "middle",
                "text": (
                    f"<b style='color:{up_col}'>{100 * upper:.2f}% upper</b>"
                    f"<br><span style='color:{t.muted};font-size:10px'>"
                    f"obs {obs_str} ({n_fa}/{denom:,}) · {cp_pct}% CP</span>"
                ),
                "align": "left",
                "showarrow": False,
                "font": {"family": FONT_STACK, "size": 11.5, "color": t.text},
            }
        )

    # Whisper key strip
    annotations.append(
        {
            "x": 0.0,
            "xref": "paper",
            "y": -0.19 if has_hero else -0.16,
            "yref": "paper",
            "xanchor": "left",
            "yanchor": "top",
            "text": (
                f"<span style='color:{t.accent}'>○</span> Observed rate   ·   "
                f"<span style='color:{t.accent}'>◆</span> Clopper–Pearson upper bound   ·   "
                f"<span style='color:{t.alert}'>◆</span> Exceeds target"
            ),
            "showarrow": False,
            "font": {"family": FONT_STACK, "size": 10.5, "color": t.muted},
        }
    )

    fig_height = 420 if has_hero else max(380, 180 + 52 * len(rows))
    layout = _base_layout(
        t,
        title=title,
        subtitle=subtitle,
        height=fig_height,
        margin={"l": 152, "r": 182, "t": 88, "b": 80},
    )
    layout["barmode"] = "overlay"
    layout["shapes"] = shapes
    layout["annotations"] = annotations

    x_cfg = _style_axis(t, title="False-alarm rate (%)", show_grid=True)
    x_cfg["range"] = [0.0, x_max_pct]
    x_cfg["ticksuffix"] = "%"
    y_cfg = _style_axis(t, title="", show_grid=False, show_line=False)
    y_cfg["domain"] = [0.02, 0.56] if has_hero else [0.02, 0.88]
    y_cfg["categoryorder"] = "array"
    y_cfg["categoryarray"] = labels
    y_cfg["tickfont"] = {"size": 12, "color": t.text, "family": FONT_STACK}
    layout["xaxis"] = x_cfg
    layout["yaxis"] = y_cfg
    fig.update_layout(layout)
    return fig


# ---------------------------------------------------------------------------
# Gallery HTML Exporter
# ---------------------------------------------------------------------------


def _plain_title(fig: Any, fallback: str) -> str:
    raw = ""
    if getattr(fig, "layout", None) is not None and getattr(fig.layout, "title", None) is not None:
        raw = str(fig.layout.title.text or "")
    first_line = raw.split("<br>", 1)[0]
    cleaned = _TAG_RE.sub("", first_line).strip()
    return cleaned or fallback


def save_gallery_html(
    figures: Mapping[str, Any] | Sequence[Any],
    path: str | Path,
    *,
    title: str = "agreekit · Interactive Visualization Gallery",
    subtitle: str = (
        "Standardized Plotly agreement diagnostics · Blueprint Obsidian & Editorial Paper themes"
    ),
    theme: ThemeName = "dark",
    include_plotlyjs: bool | str = True,
) -> Path:
    """Write a sleek, self-contained HTML gallery combining interactive figures.

    Each figure card adopts its own ``paper_bgcolor`` so mixed dark/light
    showcases frame cleanly on the page canvas.
    """
    _, _, pio = _require_plotly()
    t = _get_theme(theme)

    if isinstance(figures, Mapping):
        items = list(figures.items())
    else:
        items = [(_plain_title(fig, f"Figure {i + 1}"), fig) for i, fig in enumerate(figures)]

    if not items:
        raise ValueError("figures cannot be empty")

    cards_html: list[str] = []
    plotly_js_emitted = False
    for idx, (label, fig) in enumerate(items):
        card_bg = getattr(getattr(fig, "layout", None), "paper_bgcolor", None) or t.paper_bg
        # Detect light card vs dark card for crisp border styling
        is_light_card = str(card_bg).strip().lower() in {"#fff", "#ffffff", "#f8fafc", "white"}
        card_border = "rgba(15,23,42,0.12)" if is_light_card else t.border
        chip_color = "#0369A1" if is_light_card else t.accent
        chip_text = "LIGHT" if is_light_card else "DARK"

        inc_js: bool | str
        if not plotly_js_emitted:
            inc_js = include_plotlyjs
            plotly_js_emitted = True
        else:
            inc_js = False

        fragment = pio.to_html(
            fig,
            include_plotlyjs=inc_js,
            full_html=False,
            div_id=f"agreekit-fig-{idx + 1}",
            config={
                "displaylogo": False,
                "responsive": True,
                "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
            },
        )
        cards_html.append(
            f"""
            <section class="ak-card" style="background:{card_bg};border-color:{card_border}">
              <div class="ak-card-bar" style="border-color:{card_border}">
                <span class="ak-card-label" style="color:{'#475569' if is_light_card else t.muted}">
                  {html.escape(str(label))}
                </span>
                <span class="ak-chip" style="color:{chip_color};border-color:{card_border}">
                  {chip_text}
                </span>
              </div>
              <div class="ak-plot">{fragment}</div>
            </section>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #080B10;
      --paper: {t.paper_bg};
      --text: {t.text};
      --muted: {t.muted};
      --accent: {t.accent};
      --border: {t.border};
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: {'#F1F5F9' if theme == 'light' else '#080B10'};
      color: var(--text);
      font-family: {FONT_STACK};
      -webkit-font-smoothing: antialiased;
    }}
    .ak-shell {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 36px 28px 64px;
    }}
    .ak-header {{
      margin-bottom: 28px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 20px;
      flex-wrap: wrap;
    }}
    .ak-kicker {{
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--accent);
      font-weight: 600;
      margin-bottom: 6px;
    }}
    h1 {{
      margin: 0;
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .ak-sub {{
      margin: 6px 0 0;
      font-size: 14px;
      color: var(--muted);
    }}
    .ak-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 24px;
    }}
    .ak-card {{
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: {'0 10px 28px rgba(15,23,42,0.06)' if theme == 'light' else '0 16px 40px rgba(0,0,0,0.42)'};
    }}
    .ak-card-bar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 18px;
      border-bottom: 1px solid var(--border);
    }}
    .ak-card-label {{
      font-size: 11.5px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    .ak-chip {{
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.08em;
      padding: 2px 8px;
      border: 1px solid;
      border-radius: 999px;
    }}
    .ak-plot {{
      padding: 6px 10px 10px;
    }}
    .ak-footer {{
      margin-top: 32px;
      font-size: 12px;
      color: var(--muted);
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="ak-shell">
    <header class="ak-header">
      <div>
        <div class="ak-kicker">agreekit · viz extra</div>
        <h1>{html.escape(title)}</h1>
        <p class="ak-sub">{html.escape(subtitle)}</p>
      </div>
      <div style="font-size:12px;color:var(--muted)">{len(items)} interactive figures</div>
    </header>
    <main class="ak-grid">
      {"".join(cards_html)}
    </main>
    <footer class="ak-footer">
      Generated with <b>agreekit.plots</b> · Hover points for exact values · Scroll or drag to zoom
    </footer>
  </div>
</body>
</html>
"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


__all__ = [
    "AGREEKIT_THEMES",
    "AgreekitTheme",
    "plot_aggressor_bounds",
    "plot_bland_altman",
    "plot_sadler_variance",
    "plot_variance_components",
    "save_gallery_html",
]
