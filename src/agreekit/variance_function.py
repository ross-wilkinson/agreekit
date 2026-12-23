"""Sadler (2018, 2019) variance-function Bland-Altman analysis.

Classical limits of agreement assume the variance of the paired differences
``d = Y - X`` is constant. When it is not (photometric redshift errors grow as
``1 + z``; assay imprecision grows with concentration), a single ``bias +/- k SD``
band is too wide at one end and too narrow at the other. Sadler's remedy:

1. Fit a smooth *variance function* ``f(U; theta)`` to the squared differences
   across a magnitude axis ``U`` (Sadler 2018, Eqs. 1-2), with a full parameter
   covariance matrix ``M`` so the fitted curve carries its own uncertainty.
2. Normalize ``z_i = d_i / f(U_i)^(1/2)``. If the model is adequate the ``z_i``
   are homoscedastic, which is checked with a Breusch-Pagan type test.
3. Summarize bias and spread on the normalized scale, then back-transform to
   smooth bias / LoA curves ``(B +/- k s_z) f(U)^(1/2)`` with confidence bands
   that propagate both the normalized-bias uncertainty and the variance-function
   uncertainty (Sadler 2018 Eq. 3; zero-safe absolute form, Eq. 5).

Sadler (2019) adds two guardrails implemented here:

* **Choice of U.** Plotting against the pair mean ``(X + Y)/2`` manufactures a
  proportional-bias slope whenever the two methods have different measurement
  uncertainties (``sigma_Y^2 >> sigma_X^2``), because the mean then contains
  half of Y's own error. Against a near-error-free reference ``U = X`` the slope
  vanishes. :func:`sadler_bland_altman` exposes ``u_axis`` and reports the OLS
  slope of ``d`` on ``U`` so the artefact can be diagnosed directly.
* **Low-end censoring.** Results near a detection floor are censored (clipped,
  reported as "< LoD", or silently dropped), which distorts both bias and
  variance. ``U_excl = U_floor + 2.5 f(U_floor)^(1/2)`` marks the zone where
  censoring can contaminate the analysis.

References
----------
Sadler WA. Using the variance function to generalize Bland-Altman analysis.
    Ann Clin Biochem 2019;56(2):198-203.
Sadler WA. Variance functions for precision profiles (VFP software, 2018).
Hawkins DM. Diagnostics for conformity of paired quantitative measurements.
    Stat Med 2002;21:1913-35.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from .variance import codes_for, variance_components

VarianceModelType = Literal["rocke_lorenzato", "power", "turning_point", "linear", "constant_cv"]
UAxis = Literal["reference", "mean"]
Interval = tuple[float, float]

_MODELS: tuple[str, ...] = get_args(VarianceModelType)
#: Models whose exponent ``J`` is profiled when not supplied.
_EXPONENT_MODELS = ("power", "turning_point")
_DEFAULT_J_GRID = np.round(np.arange(0.25, 6.0 + 1e-9, 0.25), 2)
Z_95 = 1.959963984540054
CENSORING_SD_MULTIPLIER = 2.5


# ---------------------------------------------------------------------------
# Model algebra
# ---------------------------------------------------------------------------


def _n_params(model: str) -> int:
    return {"rocke_lorenzato": 2, "power": 2, "turning_point": 3, "linear": 2, "constant_cv": 1}[
        model
    ]


def _evaluate(model: str, theta: np.ndarray, u: np.ndarray, j: float) -> np.ndarray:
    if model == "rocke_lorenzato":
        return theta[0] + theta[1] * u**2
    if model == "power":
        g = theta[0] + theta[1] * u
        with np.errstate(invalid="ignore"):
            return np.where(g > 0, np.abs(g) ** j, np.nan)
    if model == "turning_point":
        return theta[0] + theta[1] * u + theta[2] * np.abs(u) ** j
    if model == "linear":
        return theta[0] + theta[1] * u
    if model == "constant_cv":
        return theta[0] * u**2
    raise ValueError(f"unknown variance model {model!r}")


def _gradient(model: str, theta: np.ndarray, u: np.ndarray, j: float) -> np.ndarray:
    """Jacobian ``df/dtheta`` with shape ``(len(u), p)``."""
    if model == "rocke_lorenzato":
        return np.column_stack([np.ones_like(u), u**2])
    if model == "power":
        g = np.maximum(theta[0] + theta[1] * u, 1e-300)
        dg = j * g ** (j - 1.0)
        return np.column_stack([dg, dg * u])
    if model == "turning_point":
        return np.column_stack([np.ones_like(u), u, np.abs(u) ** j])
    if model == "linear":
        return np.column_stack([np.ones_like(u), u])
    if model == "constant_cv":
        return (u**2)[:, None]
    raise ValueError(f"unknown variance model {model!r}")


def _start(model: str, u: np.ndarray, y: np.ndarray, j: float) -> np.ndarray:
    """Least-squares starting values on the squared differences."""
    mean_y = float(np.mean(y))
    if model == "power":
        # Match the mean level with a flat curve, then let scoring find the slope.
        return np.array([mean_y ** (1.0 / j), 0.0])
    x = _gradient(model, np.zeros(_n_params(model)), u, j)
    theta, *_ = np.linalg.lstsq(x, y, rcond=None)
    if model == "constant_cv":
        return np.maximum(theta, 1e-12)
    # Fall back to a flat, positive curve if the LS start is not positive everywhere.
    if np.any(_evaluate(model, theta, u, j) <= 0):
        theta = np.zeros(_n_params(model))
        theta[0] = mean_y
    return theta


def _objective(f: np.ndarray, y: np.ndarray) -> float:
    """Gaussian negative log-likelihood (up to constants) of ``d ~ N(0, f)``."""
    if np.any(~np.isfinite(f)) or np.any(f <= 0):
        return np.inf
    return float(np.sum(y / f + np.log(f)))


def _irls(
    model: str, u: np.ndarray, y: np.ndarray, j: float, max_iter: int, tol: float
) -> tuple[np.ndarray, float, int, bool]:
    """Fisher scoring == IRLS of ``y = d^2`` on ``f(U)`` with weights ``1 / f^2``."""
    theta = _start(model, u, y, j)
    f = _evaluate(model, theta, u, j)
    obj = _objective(f, y)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        grad = _gradient(model, theta, u, j)
        w = 1.0 / f**2
        info = grad.T @ (grad * w[:, None])
        score = grad.T @ (w * (y - f))
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(info, score, rcond=None)[0]
        lam = 1.0
        while lam > 1e-10:
            cand = theta + lam * step
            f_new = _evaluate(model, cand, u, j)
            obj_new = _objective(f_new, y)
            if obj_new <= obj:
                break
            lam /= 2.0
        else:
            converged = True  # no improving step exists: stationary point
            break
        rel = abs(obj - obj_new) / max(1.0, abs(obj))
        theta, f, obj = cand, f_new, obj_new
        if rel < tol:
            converged = True
            break
    return theta, obj, it, converged


# ---------------------------------------------------------------------------
# Fitted variance function
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VarianceFunctionFit:
    """Fitted variance function ``f(U; theta)`` with parameter covariance ``M``.

    ``covariance`` is the quasi-likelihood covariance ``phi (J' W J)^-1`` with the
    dispersion ``phi`` estimated from the Pearson residuals, so it stays honest
    when the differences are heavier-tailed than Gaussian. For ``power`` and
    ``turning_point`` the exponent ``J`` is either fixed by the caller or chosen by
    profile likelihood; ``M`` is conditional on that ``J``.
    """

    model: str
    params: np.ndarray
    covariance: np.ndarray
    exponent: float
    dispersion: float
    n_obs: int
    n_params: int
    confidence: float
    converged: bool
    n_iter: int
    neg_log_likelihood: float

    @property
    def df_resid(self) -> int:
        return self.n_obs - self.n_params

    @property
    def t_crit(self) -> float:
        return float(stats.t.ppf(1.0 - (1.0 - self.confidence) / 2.0, max(self.df_resid, 1)))

    def predict(self, u: ArrayLike) -> np.ndarray:
        """Predicted variance ``f(U)``."""
        return _evaluate(self.model, self.params, np.asarray(u, dtype=float), self.exponent)

    def predict_sd(self, u: ArrayLike) -> np.ndarray:
        """Predicted SD ``f(U)^(1/2)``; returns ``NaN`` where ``f(U)`` is negative or non-finite."""
        var = self.predict(u)
        valid = np.isfinite(var) & (var >= 0.0)
        out = np.full(var.shape, np.nan, dtype=float)
        np.sqrt(var, out=out, where=valid)
        return out

    def gradient(self, u: ArrayLike) -> np.ndarray:
        return _gradient(self.model, self.params, np.asarray(u, dtype=float), self.exponent)

    def ci_halfwidth(self, u: ArrayLike) -> np.ndarray:
        """``delta f(U) = t_{1-a/2, N-p} sqrt(grad' M grad)`` (variance scale)."""
        g = self.gradient(u)
        var = np.einsum("ij,jk,ik->i", g, self.covariance, g)
        return self.t_crit * np.sqrt(np.maximum(var, 0.0))

    def sd_uncertainty(self, u: ArrayLike) -> np.ndarray:
        """``delta f(U)^(1/2) = delta f(U) / (2 f(U)^(1/2))`` (delta method, SD scale)."""
        sd = self.predict_sd(u)
        hw = self.ci_halfwidth(u)
        out = np.full(sd.shape, np.nan, dtype=float)
        pos = np.isfinite(sd) & (sd > 0.0) & np.isfinite(hw)
        np.divide(hw, 2.0 * sd, out=out, where=pos)
        zero_exact = np.isfinite(sd) & (sd == 0.0) & np.isfinite(hw) & (hw == 0.0)
        out[zero_exact] = 0.0
        return out


def fit_variance_function(
    diff: ArrayLike,
    u: ArrayLike,
    *,
    model: VarianceModelType = "rocke_lorenzato",
    exponent: float | None = None,
    center: bool = True,
    confidence: float = 0.95,
    exponent_grid: ArrayLike | None = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> VarianceFunctionFit:
    """Fit Sadler's variance function to paired differences ``diff`` across ``u``.

    Parameters
    ----------
    diff
        Paired differences ``d_i = Y_i - X_i``.
    u
        Magnitude axis ``U_i`` (reference value or pair mean).
    model
        One of ``rocke_lorenzato`` (``b1 + b2 U^2``), ``power``
        (``(b1 + b2 U)^J``), ``turning_point`` (``b1 + b2 U + b3 U^J``), ``linear``
        (``b1 + b2 U``) or ``constant_cv`` (``b1 U^2``).
    exponent
        Fixed ``J`` for ``power`` / ``turning_point``. ``None`` profiles ``J`` over
        ``exponent_grid`` (default 0.25..6 in steps of 0.25).
    center
        Fit the variance of ``d - mean(d)`` (default) rather than the raw second
        moment, so a constant bias is not absorbed into ``f``.
    """
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}, got {model!r}")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    if exponent is not None and not (math.isfinite(exponent) and exponent > 0.0):
        raise ValueError("exponent must be finite and positive")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError("tol must be finite and positive")
    d = np.asarray(diff, dtype=float)
    uu = np.asarray(u, dtype=float)
    if d.ndim != 1:
        raise ValueError("diff and u must be 1-dimensional")
    if d.shape != uu.shape:
        raise ValueError("diff and u must have the same shape")
    keep = np.isfinite(d) & np.isfinite(uu)
    d, uu = d[keep], uu[keep]
    p = _n_params(model)
    if d.size <= p + 1:
        raise ValueError(f"need more than {p + 1} finite pairs to fit {model!r}")
    y = (d - d.mean()) ** 2 if center else d**2
    if np.all(y == 0.0):
        raise ValueError("differences have zero variance; cannot fit a variance function")
    # Guard exact zeros (e.g. integer-valued data) which break log-likelihood.
    y = np.maximum(y, np.finfo(float).tiny)

    if model in _EXPONENT_MODELS and exponent is None:
        grid = np.asarray(_DEFAULT_J_GRID if exponent_grid is None else exponent_grid, float)
        if grid.size == 0 or not np.all(np.isfinite(grid) & (grid > 0.0)):
            raise ValueError("exponent_grid must contain finite positive values")
        best: tuple[float, np.ndarray, float, int, bool] | None = None
        for j in grid:
            theta, obj, it, conv = _irls(model, uu, y, float(j), max_iter, tol)
            if np.isfinite(obj) and (best is None or obj < best[2]):
                best = (float(j), theta, obj, it, conv)
        if best is None:
            raise RuntimeError(f"variance function {model!r} failed for every exponent")
        j, theta, obj, it, conv = best
    else:
        j = float(exponent) if exponent is not None else 2.0
        theta, obj, it, conv = _irls(model, uu, y, j, max_iter, tol)
        if not np.isfinite(obj):
            raise RuntimeError(f"variance function {model!r} did not reach a positive fit")

    f = _evaluate(model, theta, uu, j)
    grad = _gradient(model, theta, uu, j)
    w = 1.0 / f**2
    info = grad.T @ (grad * w[:, None])
    dispersion = float(np.sum(w * (y - f) ** 2) / max(d.size - p, 1))
    covariance = dispersion * np.linalg.pinv(info)
    return VarianceFunctionFit(
        model=model,
        params=np.asarray(theta, dtype=float),
        covariance=covariance,
        exponent=j,
        dispersion=dispersion,
        n_obs=int(d.size),
        n_params=p,
        confidence=confidence,
        converged=bool(conv),
        n_iter=int(it),
        neg_log_likelihood=float(obj),
    )


# ---------------------------------------------------------------------------
# Homoscedasticity test
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BreuschPaganResult:
    """Hawkins (2002) / Breusch-Pagan score test of constant variance along ``U``."""

    statistic: float
    p_value: float
    df: int
    n: int


def breusch_pagan_test(
    diff: ArrayLike,
    u: ArrayLike,
    variance: ArrayLike | VarianceFunctionFit | None = None,
) -> BreuschPaganResult:
    """Score test that ``d / f(U)^(1/2)`` has constant variance across ``U``.

    ``z_i = d_i / f(U_i)^(1/2)``, ``h_i = z_i - mean(z)``, ``D = mean(h^2)``.
    Regress ``h_i^2 / D`` on ``U_i``; ``chi2_1 = SS_reg / 2``.

    ``variance`` may be a fitted :class:`VarianceFunctionFit`, an array of
    ``f(U_i)`` values, or ``None`` (test the raw differences, ``f = 1``).
    """
    d = np.asarray(diff, dtype=float)
    uu = np.asarray(u, dtype=float)
    if d.ndim != 1:
        raise ValueError("diff and u must be 1-dimensional")
    if d.shape != uu.shape:
        raise ValueError("diff and u must have the same shape")
    if variance is None:
        f = np.ones_like(d)
    elif isinstance(variance, VarianceFunctionFit):
        f = variance.predict(uu)
    else:
        f = np.broadcast_to(np.asarray(variance, dtype=float), d.shape)
    keep = np.isfinite(d) & np.isfinite(uu) & np.isfinite(f) & (f > 0)
    z = d[keep] / np.sqrt(f[keep])
    uu = uu[keep]
    n = int(z.size)
    if n < 3:
        raise ValueError("need at least 3 finite pairs")
    h = z - z.mean()
    dd = float(np.mean(h**2))
    if dd <= 0:
        return BreuschPaganResult(statistic=0.0, p_value=1.0, df=1, n=n)
    g = h**2 / dd
    x = np.column_stack([np.ones(n), uu])
    beta, *_ = np.linalg.lstsq(x, g, rcond=None)
    fitted = x @ beta
    ss_reg = float(np.sum((fitted - g.mean()) ** 2))
    chi2 = ss_reg / 2.0
    return BreuschPaganResult(
        statistic=chi2, p_value=float(stats.chi2.sf(chi2, 1)), df=1, n=n
    )


# ---------------------------------------------------------------------------
# Back-transformed Bland-Altman envelope
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SadlerBlandAltman:
    """Smooth variance-function limits of agreement on a grid ``u_grid``.

    Scalars live on the normalized ``z = d / f(U)^(1/2)`` scale; arrays are
    back-transformed to the original difference scale.
    """

    fit: VarianceFunctionFit
    u_axis: str
    k: float
    confidence: float
    normalized_bias: float
    normalized_sd: float
    delta_bias: float
    n_effective: float
    df: float
    u_grid: np.ndarray
    sd: np.ndarray
    sd_ci_halfwidth: np.ndarray
    bias: np.ndarray
    bias_ci_lower: np.ndarray
    bias_ci_upper: np.ndarray
    loa_lower: np.ndarray
    loa_upper: np.ndarray
    loa_lower_ci: tuple[np.ndarray, np.ndarray]
    loa_upper_ci: tuple[np.ndarray, np.ndarray]
    censoring_floor: float
    censoring_exclusion_threshold: float
    bp_raw: BreuschPaganResult
    bp_normalized: BreuschPaganResult
    bias_slope: float
    bias_slope_ci: Interval
    bias_slope_p_value: float


def _ols_slope(d: np.ndarray, u: np.ndarray, confidence: float) -> tuple[float, Interval, float]:
    """OLS slope of ``d`` on ``U``: the classical proportional-bias diagnostic."""
    n = d.size
    um = u - u.mean()
    sxx = float(np.sum(um**2))
    if n < 3 or sxx <= 0:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    slope = float(np.sum(um * (d - d.mean())) / sxx)
    resid = d - d.mean() - slope * um
    se = float(np.sqrt(np.sum(resid**2) / (n - 2) / sxx))
    t = float(stats.t.ppf(1 - (1 - confidence) / 2, n - 2))
    p = float(2 * stats.t.sf(abs(slope / se), n - 2)) if se > 0 else 0.0
    return slope, (slope - t * se, slope + t * se), p


def sadler_bland_altman(
    reference: ArrayLike,
    test: ArrayLike,
    *,
    model: VarianceModelType = "rocke_lorenzato",
    u_axis: UAxis = "reference",
    exponent: float | None = None,
    subject: ArrayLike | None = None,
    k: float = Z_95,
    confidence: float = 0.95,
    u_grid: ArrayLike | None = None,
    n_grid: int = 60,
    u_floor: float | None = None,
) -> SadlerBlandAltman:
    """Variance-function Bland-Altman analysis of ``test - reference``.

    Parameters
    ----------
    reference, test
        ``X`` (comparison / reference method) and ``Y`` (method under test).
    u_axis
        ``"reference"`` uses ``U = X``; ``"mean"`` uses ``U = (X + Y)/2``.
        With ``sigma_Y >> sigma_X`` the mean axis induces a false proportional
        slope (Sadler 2019); compare ``bias_slope`` across both settings.
    subject
        Optional cluster labels. The normalized bias CI then uses the clustered
        effective sample size and ``n_subjects - 1`` degrees of freedom.
    u_floor
        Lowest reportable ``U`` (detection floor). Defaults to ``min(U)``.

    Notes
    -----
    ``delta_R_bias(U) = sqrt((dB f^(1/2))^2 + (B df^(1/2))^2)`` (Sadler Eq. 3 in its
    zero-safe absolute form, Eq. 5). LoA CIs use the ``sqrt(3)`` Bland-Altman
    approximation ``SE(LoA) ~= sqrt(3) SE(bias)``.
    """
    x = np.asarray(reference, dtype=float)
    y = np.asarray(test, dtype=float)
    if x.ndim != 1:
        raise ValueError("reference and test must be 1-dimensional")
    if x.shape != y.shape:
        raise ValueError("reference and test must have the same shape")
    if u_axis not in ("reference", "mean"):
        raise ValueError("u_axis must be 'reference' or 'mean'")
    if not (math.isfinite(k) and k >= 0.0):
        raise ValueError("k must be finite and non-negative")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    if u_grid is None and (
        isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)) or n_grid < 1
    ):
        raise ValueError("n_grid must be at least 1")
    if u_floor is not None and not math.isfinite(u_floor):
        raise ValueError("u_floor must be finite")
    keep = np.isfinite(x) & np.isfinite(y)
    if subject is not None:
        sub_all = np.asarray(subject)
        if sub_all.shape != x.shape:
            raise ValueError("subject must have the same shape as reference and test")
        sub = sub_all[keep]
    else:
        sub = None
    x, y = x[keep], y[keep]
    d = y - x
    u = x if u_axis == "reference" else (x + y) / 2.0

    fit = fit_variance_function(d, u, model=model, exponent=exponent, confidence=confidence)
    f_i = fit.predict(u)
    z = d / np.sqrt(f_i)
    bias_z = float(np.mean(z))
    sd_z = float(np.std(z, ddof=1))

    if sub is not None:
        vc = variance_components(z, codes_for(sub, z.size))
        if vc.n_subjects < 2:
            raise ValueError("at least two subjects are needed")
        n_eff = float(vc.n_effective)
        df = float(vc.n_subjects - 1)
    else:
        n_eff = float(z.size)
        df = float(z.size - 1)
    t = float(stats.t.ppf(1 - (1 - confidence) / 2, df))
    delta_b = t * sd_z / np.sqrt(n_eff)

    grid = (
        np.linspace(float(u.min()), float(u.max()), n_grid)
        if u_grid is None
        else np.asarray(u_grid, dtype=float)
    )
    var_g = fit.predict(grid)
    invalid_var = ~np.isfinite(var_g) | (var_g < 0.0)
    sd_g = fit.predict_sd(grid)
    dsd_g = fit.sd_uncertainty(grid)
    if np.any(invalid_var):
        finite_neg = var_g[np.isfinite(var_g) & (var_g < 0.0)]
        detail = (
            f"min f(U) = {float(finite_neg.min()):.4g}"
            if finite_neg.size > 0
            else "non-finite f(U)"
        )
        warnings.warn(
            f"Predicted variance f(U) is negative or undefined ({detail}) at "
            f"{int(np.sum(invalid_var))} of {grid.size} u_grid point(s); setting SD, bias, "
            "and LoA to NaN there instead of clamping to zero. Restrict u_grid to the "
            "positive-variance domain or consider a log-scale variance model (agreekit[bayes]).",
            UserWarning,
            stacklevel=2,
        )
    bias_g = bias_z * sd_g
    delta_r = np.sqrt((delta_b * sd_g) ** 2 + (bias_z * dsd_g) ** 2)
    z_lo = bias_z - k * sd_z
    z_hi = bias_z + k * sd_z
    loa_lo = z_lo * sd_g
    loa_hi = z_hi * sd_g
    half_lo = np.sqrt((np.sqrt(3.0) * delta_b * sd_g) ** 2 + (z_lo * dsd_g) ** 2)
    half_hi = np.sqrt((np.sqrt(3.0) * delta_b * sd_g) ** 2 + (z_hi * dsd_g) ** 2)

    floor = float(u.min()) if u_floor is None else float(u_floor)
    var_floor = float(fit.predict(np.array([floor]))[0])
    if not math.isfinite(var_floor) or var_floor < 0.0:
        warnings.warn(
            f"Predicted variance f(U_floor) = {var_floor:.4g} at u_floor = {floor:g} is "
            "negative or undefined; setting censoring_exclusion_threshold to NaN.",
            UserWarning,
            stacklevel=2,
        )
        excl = float("nan")
    else:
        excl = floor + CENSORING_SD_MULTIPLIER * math.sqrt(var_floor)
    slope, slope_ci, slope_p = _ols_slope(d, u, confidence)

    return SadlerBlandAltman(
        fit=fit,
        u_axis=u_axis,
        k=k,
        confidence=confidence,
        normalized_bias=bias_z,
        normalized_sd=sd_z,
        delta_bias=float(delta_b),
        n_effective=n_eff,
        df=df,
        u_grid=grid,
        sd=sd_g,
        sd_ci_halfwidth=dsd_g,
        bias=bias_g,
        bias_ci_lower=bias_g - delta_r,
        bias_ci_upper=bias_g + delta_r,
        loa_lower=loa_lo,
        loa_upper=loa_hi,
        loa_lower_ci=(loa_lo - half_lo, loa_lo + half_lo),
        loa_upper_ci=(loa_hi - half_hi, loa_hi + half_hi),
        censoring_floor=floor,
        censoring_exclusion_threshold=excl,
        bp_raw=breusch_pagan_test(d, u),
        bp_normalized=breusch_pagan_test(d, u, f_i),
        bias_slope=slope,
        bias_slope_ci=slope_ci,
        bias_slope_p_value=slope_p,
    )

