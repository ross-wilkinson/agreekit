"""ISO 11843-1:1997 capability of detection around a basic state ``z_0``.

ISO 11843 asks: starting from a reference *basic state* ``z_0`` (a blank, a
baseline redshift, a pre-intervention heart rate), how large must a true change
be before the measurement system reliably notices it?

With a locally linear calibration ``eta(z) = mu_0 + beta_1 (z - z_0)`` and a
response SD ``sigma_Y(z) = sqrt(f(z) / m)`` from a fitted variance function
(``m`` replicate readings averaged), for Type I / II error rates ``alpha`` and
``beta``:

* critical value of the response   ``y_C = mu_0 + z_{1-a} sigma_Y(z_0)``
* critical value of the net state  ``x_C = z_{1-a} sigma_Y(z_0) / beta_1``
* minimum detectable net state     ``x_D`` solving
  ``beta_1 x_D = z_{1-a} sigma_Y(z_0) + z_{1-b} sigma_Y(z_0 + x_D)``

Under homoscedasticity ``x_D = (z_{1-a} + z_{1-b}) sigma_0 / beta_1``; a variance
that grows with ``z`` inflates ``x_D`` beyond that, which ``detection_inflation_ratio``
reports.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import optimize, stats

from .variance_function import VarianceFunctionFit

VarianceLike = VarianceFunctionFit | Callable[[float], float] | float


@dataclass(frozen=True)
class DetectionCapability:
    """ISO 11843-1 detection limits around basic state ``z_0``.

    ``x_c`` / ``x_d`` are net-state changes (same units as ``z``); ``y_c`` is on the
    response scale. ``detection_inflation_ratio = x_d / x_d_homoscedastic`` where
    ``x_d_homoscedastic = (z_{1-a} + z_{1-b}) sigma_0 / slope``; ``inf`` when no
    finite detectable difference exists (noise outgrows the signal).
    """

    z_0: float
    y_c: float
    x_c: float
    x_d: float
    slope: float
    sigma_0: float
    sigma_d: float
    alpha: float
    beta: float
    detection_inflation_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _variance_callable(variance: VarianceLike) -> Callable[[float], float]:
    if isinstance(variance, VarianceFunctionFit):
        return lambda z: float(variance.predict(np.array([z], dtype=float))[0])
    if callable(variance):
        return lambda z: float(variance(z))
    const = float(variance)
    return lambda _z: const


def detection_capability(
    variance: VarianceLike,
    z_0: float,
    *,
    slope: float = 1.0,
    mu_0: float | None = None,
    alpha: float = 0.05,
    beta: float = 0.05,
    m: int = 1,
    x_max: float | None = None,
) -> DetectionCapability:
    """Critical values and minimum detectable difference at basic state ``z_0``.

    Parameters
    ----------
    variance
        Variance function ``f(z)`` of a single reading: a fitted
        :class:`~agreekit.variance_function.VarianceFunctionFit`, any callable,
        or a constant (homoscedastic).
    slope
        Local calibration slope ``beta_1 = d eta / d z`` (must be positive).
    mu_0
        Expected response at ``z_0``; defaults to ``slope * z_0`` (unbiased
        through-origin calibration).
    m
        Number of replicate readings averaged per decision.
    x_max
        Upper search bound for ``x_D``. Defaults to an expanding bracket.
    """
    if not math.isfinite(z_0):
        raise ValueError("z_0 must be finite")
    if mu_0 is not None and not math.isfinite(mu_0):
        raise ValueError("mu_0 must be finite")
    if not (math.isfinite(slope) and slope > 0):
        raise ValueError("slope must be positive")
    if not (0 < alpha < 1 and 0 < beta < 1):
        raise ValueError("alpha and beta must lie in (0, 1)")
    if alpha + beta >= 1.0:
        raise ValueError("alpha + beta must be less than 1")
    if isinstance(m, bool) or not math.isfinite(m) or m < 1:
        raise ValueError("m must be >= 1")
    if x_max is not None and not (math.isfinite(x_max) and x_max > 0):
        raise ValueError("x_max must be positive")
    f = _variance_callable(variance)
    z_a = float(stats.norm.ppf(1 - alpha))
    z_b = float(stats.norm.ppf(1 - beta))
    if z_a + z_b <= 0.0:
        raise ValueError("alpha + beta must be less than 1")

    def sigma(z: float) -> float:
        v = f(z)
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"variance function is not positive at z = {z:g}")
        return float(np.sqrt(v / m))

    sigma_0 = sigma(z_0)
    mu = slope * z_0 if mu_0 is None else float(mu_0)
    y_c = mu + z_a * sigma_0
    x_c = z_a * sigma_0 / slope
    x_d_homo = (z_a + z_b) * sigma_0 / slope

    def gap(x: float) -> float:
        return slope * x - z_a * sigma_0 - z_b * sigma(z_0 + x)

    hi = x_d_homo if x_max is None else float(x_max)
    x_d = float("inf")
    sigma_d = float("inf")
    try:
        bracketed = False
        if x_max is None:
            for _ in range(60):
                if not math.isfinite(hi):
                    break
                g_hi = gap(hi)
                if not math.isfinite(g_hi):
                    break
                if g_hi > 0:
                    bracketed = True
                    break
                hi *= 2.0
        else:
            g_hi = gap(hi)
            bracketed = math.isfinite(g_hi) and g_hi > 0
        if bracketed:
            x_d = float(optimize.brentq(gap, 0.0, hi, xtol=1e-12, rtol=1e-10))
            sigma_d = sigma(z_0 + x_d)
    except ValueError:
        # Variance undefined beyond the fitted range: treat as not detectable.
        x_d, sigma_d = float("inf"), float("inf")

    return DetectionCapability(
        z_0=float(z_0),
        y_c=float(y_c),
        x_c=float(x_c),
        x_d=x_d,
        slope=float(slope),
        sigma_0=sigma_0,
        sigma_d=sigma_d,
        alpha=float(alpha),
        beta=float(beta),
        detection_inflation_ratio=x_d / x_d_homo if x_d_homo > 0 else float("nan"),
    )


def detection_curve(
    variance: VarianceLike,
    z_grid: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> list[DetectionCapability]:
    """:func:`detection_capability` evaluated at every basic state in ``z_grid``."""
    return [detection_capability(variance, float(z), **kwargs) for z in np.asarray(z_grid)]

