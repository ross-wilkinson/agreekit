"""Optional hierarchical Bayesian repeated-measures Bland-Altman modeling.

Heavy dependencies (`pymc`, `nutpie`, `arviz`) are imported lazily inside
functions so importing `agreekit` or `agreekit.bayes` has zero MCMC overhead.
Install the optional extras with::

    pip install "agreekit[bayes]"
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .design import Z_95
from .variance import codes_for

DEFAULT_RANDOM_SEED = sum(map(ord, "agreekit-bayes-ba"))
ModelFamily = Literal["normal", "student_t"]
VALID_FAMILIES = ("normal", "student_t")
SUMMARY_VARS = (
    "bias",
    "sigma_between",
    "sigma_within",
    "sigma_total",
    "loa_lower",
    "loa_upper",
    "icc",
)


@dataclass(frozen=True)
class ParameterSummary:
    """Posterior summary for a scalar parameter."""

    mean: float
    sd: float
    median: float
    hdi_low: float
    hdi_high: float
    hdi_prob: float
    r_hat: float | None = None
    ess_bulk: float | None = None
    ess_tail: float | None = None
    mcse_mean: float | None = None


@dataclass(frozen=True)
class BayesianBlandAltmanSummary:
    """Structured posterior summary for hierarchical Bland-Altman models."""

    family: str
    k: float
    hdi_prob: float
    n_obs: int | None
    n_subjects: int | None
    bias: ParameterSummary
    sigma_between: ParameterSummary
    sigma_within: ParameterSummary
    sigma_total: ParameterSummary
    loa_lower: ParameterSummary
    loa_upper: ParameterSummary
    icc: ParameterSummary
    nu: ParameterSummary | None = None
    sigma_within_marginal_sd: ParameterSummary | None = None
    prob_bias_gt_zero: float | None = None
    n_divergences: int | None = None
    n_chains: int | None = None
    n_draws: int | None = None
    random_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return asdict(self)


def _require_bayes() -> tuple[Any, Any]:
    """Lazily import PyMC and ArviZ, raising a clear install error if missing."""
    try:
        import arviz as az
        import pymc as pm
    except ImportError as exc:
        raise ImportError(
            "Hierarchical Bayesian Bland-Altman requires optional dependencies. "
            'Install them with: pip install "agreekit[bayes]"'
        ) from exc
    return pm, az


def _require_nutpie() -> Any:
    """Lazily check that nutpie is installed."""
    try:
        import nutpie
    except ImportError as exc:
        raise ImportError(
            "The nutpie NUTS sampler is required for fit_bayesian_bland_altman. "
            'Install it with: pip install "agreekit[bayes]"'
        ) from exc
    return nutpie


def _validate_inputs(
    diffs: Any,
    subjects: Any | None,
    *,
    family: str,
    k: float,
    prior_scale: float | None,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Validate paired differences, subject labels, and model configuration."""
    if family not in VALID_FAMILIES:
        raise ValueError(f"family must be one of {VALID_FAMILIES!r}, got {family!r}")
    if isinstance(k, bool) or not math.isfinite(k) or k <= 0:
        raise ValueError("k must be a finite positive number")

    diff_raw = np.asarray(diffs, dtype=float)
    if diff_raw.ndim != 1:
        raise ValueError("diffs must be 1-dimensional")
    diff = diff_raw
    if diff.size == 0:
        raise ValueError("diffs cannot be empty")
    if np.isnan(diff).any():
        raise ValueError("diffs contains missing values; drop them before calling")
    if np.isinf(diff).any():
        raise ValueError("diffs contains non-finite values; drop them before calling")

    if subjects is None:
        subject_arr = np.arange(diff.size)
    else:
        subject_arr = np.asarray(subjects)
        if subject_arr.ndim != 1:
            raise ValueError("subjects must be 1-dimensional")
        if subject_arr.size != diff.size:
            raise ValueError("subjects must have the same length as diffs")

    codes = codes_for(subject_arr, diff.size)
    unique_labels = [str(label) for label in np.unique(subject_arr)]
    n_subjects = len(unique_labels)
    if n_subjects < 2:
        raise ValueError("at least two subjects are needed")
    if diff.size <= n_subjects:
        raise ValueError(
            "repeated observations within subjects are required to separate "
            "between- and within-subject variance components"
        )

    if prior_scale is None:
        scale = float(np.std(diff, ddof=1))
    else:
        if isinstance(prior_scale, bool):
            raise ValueError("prior_scale (or empirical SD of diffs) must be finite and positive")
        scale = float(prior_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("prior_scale (or empirical SD of diffs) must be finite and positive")

    return diff, codes.astype(int), unique_labels, scale


def _validate_sampler_args(
    *,
    draws: int,
    tune: int,
    target_accept: float,
    prior_draws: int,
    include_prior_predictive: bool,
) -> None:
    """Validate MCMC sampler hyperparameters before compilation or sampling."""
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be an integer >= 1")
    if isinstance(tune, bool) or not isinstance(tune, (int, np.integer)) or tune < 0:
        raise ValueError("tune must be an integer >= 0")
    if (
        isinstance(target_accept, bool)
        or not isinstance(target_accept, (int, float, np.integer, np.floating))
        or not (math.isfinite(target_accept) and 0.0 < float(target_accept) < 1.0)
    ):
        raise ValueError("target_accept must be a finite number strictly between 0 and 1")
    if include_prior_predictive and (
        isinstance(prior_draws, bool)
        or not isinstance(prior_draws, (int, np.integer))
        or prior_draws < 1
    ):
        raise ValueError("prior_draws must be an integer >= 1")


def build_bayesian_bland_altman_model(
    diffs: Any,
    subjects: Any | None,
    *,
    family: ModelFamily = "normal",
    k: float = Z_95,
    prior_scale: float | None = None,
):
    """Build a non-centered hierarchical repeated-measures Bland-Altman PyMC model.

    Decomposes paired differences ``y_i = device_i - reference_i`` into a grand
    bias ``mu``, subject-level random intercepts ``u_j = sigma_between * z_j``
    (non-centered to avoid funnel geometry), and within-subject residual error
    with scale ``sigma_within``:

        bias          ~ Normal(0, 2 * s)
        sigma_between ~ Gamma(2, 2 / s)       # zero-avoiding scale prior
        sigma_within  ~ Gamma(2, 2 / s)       # zero-avoiding scale prior
        z_subject[j]  ~ Normal(0, 1)
        u_subject[j]  = sigma_between * z_subject[j]
        mu_i          = bias + u_subject[subject_idx[i]]

    For ``family="normal"``: ``y_i ~ Normal(mu_i, sigma_within)``.
    For ``family="student_t"``: ``nu ~ Gamma(2, 0.1)``,
    ``y_i ~ StudentT(nu, mu_i, sigma_within)``.

    Parameters
    ----------
    diffs:
        1D sequence of paired differences (device - reference).
    subjects:
        1D sequence of subject identifiers matching ``diffs``.
    family:
        Likelihood family: ``"normal"`` or ``"student_t"``.
    k:
        Limit-of-agreement multiplier (default ``Z_95``; pass ``1.96`` to match
        Bland & Altman 2007 printed constants).
    prior_scale:
        Positive scale ``s`` used to parameterize weakly informative priors.
        Defaults to the sample SD of ``diffs`` (empirical-Bayes weakly
        informative scaling). Pass an explicit domain scale to make priors
        fully independent of the sample spread.

    Returns
    -------
    pymc.Model
        Configured PyMC model with ``coords={"subject": ..., "obs": ...}`` and
        ``pm.Data`` containers ready for prior/posterior predictive checks and
        sampling.
    """
    pm, _ = _require_bayes()
    diff, codes, subject_labels, scale = _validate_inputs(
        diffs, subjects, family=family, k=k, prior_scale=prior_scale
    )

    coords = {
        "subject": subject_labels,
        "obs": np.arange(diff.size),
    }
    gamma_rate = 2.0 / scale

    with pm.Model(coords=coords) as model:
        # Data containers enable out-of-sample checks with pm.set_data().
        subject_idx = pm.Data("subject_idx", codes, dims="obs")
        diff_obs = pm.Data("diff_obs", diff, dims="obs")

        # --- Priors ---
        # Weakly informative bias prior centered at zero (no systematic offset a priori),
        # SD = 2 * s covers plausible bias shifts up to several outcome SDs.
        bias = pm.Normal("bias", mu=0.0, sigma=2.0 * scale)

        # Gamma(2, 2/s) scale priors avoid the near-zero funnel region (unlike
        # HalfCauchy/HalfFlat) with mean = s, mode = 0.5 * s, and smooth right tail.
        sigma_between = pm.Gamma("sigma_between", alpha=2.0, beta=gamma_rate)
        sigma_within = pm.Gamma("sigma_within", alpha=2.0, beta=gamma_rate)

        # Non-centered subject random effects eliminate hierarchical funnel geometry.
        z_subject = pm.Normal("z_subject", mu=0.0, sigma=1.0, dims="subject")
        u_subject = pm.Deterministic(
            "u_subject", sigma_between * z_subject, dims="subject"
        )

        # --- Derived Bland-Altman quantities ---
        sigma_total = pm.Deterministic(
            "sigma_total", pm.math.sqrt(sigma_between**2 + sigma_within**2)
        )
        pm.Deterministic("loa_lower", bias - k * sigma_total)
        pm.Deterministic("loa_upper", bias + k * sigma_total)
        pm.Deterministic(
            "icc", sigma_between**2 / (sigma_between**2 + sigma_within**2)
        )

        expected = bias + u_subject[subject_idx]

        # --- Likelihood ---
        if family == "normal":
            pm.Normal("diff", mu=expected, sigma=sigma_within, observed=diff_obs, dims="obs")
        else:
            # Gamma(2, 0.1) keeps degrees of freedom away from 0 and extreme infinity
            # (mean=20, mode=10), letting the data pull nu low if tails are heavy.
            nu = pm.Gamma("nu", alpha=2.0, beta=0.1)
            pm.StudentT(
                "diff", nu=nu, mu=expected, sigma=sigma_within, observed=diff_obs, dims="obs"
            )

    return model


def fit_bayesian_bland_altman(
    diffs: Any,
    subjects: Any | None,
    *,
    family: ModelFamily = "normal",
    k: float = Z_95,
    prior_scale: float | None = None,
    draws: int = 1500,
    tune: int = 1000,
    target_accept: float = 0.95,
    random_seed: int | None = None,
    prior_draws: int = 500,
    include_prior_predictive: bool = True,
    include_posterior_predictive: bool = True,
    compute_log_lik: bool = True,
    compute_log_prior: bool = True,
    compile_kwargs: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
    return_model: bool = False,
):
    """Fit a hierarchical repeated-measures Bland-Altman model via nutpie NUTS.

    Follows the ``bayesian-workflow`` guardrails:
    - Descriptive reproducible seed derived from the module name by default.
    - Does not hardcode the number of chains (defers to platform default).
    - Runs prior predictive checks before sampling.
    - Saves InferenceData immediately after sampling when ``save_path`` is set.
    - Explicitly computes ``log_likelihood`` and ``log_prior`` (because nutpie
      ignores ``idata_kwargs`` for those groups).

    Parameters
    ----------
    diffs, subjects, family, k, prior_scale:
        Passed directly to :func:`build_bayesian_bland_altman_model`.
    draws, tune, target_accept:
        Sampler controls passed to ``pm.sample(nuts_sampler="nutpie", ...)``.
    random_seed:
        Integer seed. Defaults to ``sum(map(ord, "agreekit-bayes-ba"))``.
    prior_draws:
        Number of draws for ``pm.sample_prior_predictive``.
    include_prior_predictive, include_posterior_predictive:
        Whether to attach prior and posterior predictive groups.
    compute_log_lik, compute_log_prior:
        Whether to explicitly compute ``log_likelihood`` and ``log_prior``.
    compile_kwargs:
        Optional dict passed to ``pm.sample``, ``pm.compute_log_likelihood``,
        and ``pm.compute_log_prior`` (e.g. ``{"mode": "NUMBA"}`` on Windows
        without a C++ compiler).
    save_path:
        If provided, write the InferenceData NetCDF immediately after sampling
        and again once post-sampling groups are attached.
    return_model:
        When ``True``, return ``(idata, model)`` instead of ``idata``.
    """
    _validate_sampler_args(
        draws=draws,
        tune=tune,
        target_accept=target_accept,
        prior_draws=prior_draws,
        include_prior_predictive=include_prior_predictive,
    )
    pm, _ = _require_bayes()
    _require_nutpie()

    seed = DEFAULT_RANDOM_SEED if random_seed is None else int(random_seed)
    rng = np.random.default_rng(seed)

    model = build_bayesian_bland_altman_model(
        diffs, subjects, family=family, k=k, prior_scale=prior_scale
    )

    sample_kwargs: dict[str, Any] = {
        "draws": draws,
        "tune": tune,
        "target_accept": target_accept,
        "nuts_sampler": "nutpie",
        "random_seed": rng,
    }
    if compile_kwargs is not None:
        sample_kwargs["compile_kwargs"] = compile_kwargs

    with model:
        prior_pred = None
        if include_prior_predictive:
            prior_pred = pm.sample_prior_predictive(draws=prior_draws, random_seed=rng)

        idata = pm.sample(**sample_kwargs)

        # Save immediately after sampling so late post-processing failures
        # cannot destroy completed MCMC draws.
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            idata.to_netcdf(out_path)

        if prior_pred is not None:
            idata.extend(prior_pred)

        if include_posterior_predictive:
            post_pred = pm.sample_posterior_predictive(idata, random_seed=rng)
            idata.extend(post_pred)

        ll_kwargs: dict[str, Any] = {"model": model}
        if compile_kwargs is not None:
            ll_kwargs["compile_kwargs"] = compile_kwargs

        if compute_log_lik:
            pm.compute_log_likelihood(idata, **ll_kwargs)
        if compute_log_prior:
            pm.compute_log_prior(idata, **ll_kwargs)

    # Record provenance attributes on posterior dataset for downstream summaries.
    idata.posterior.attrs["agreekit_family"] = str(family)
    idata.posterior.attrs["agreekit_k"] = float(k)
    idata.posterior.attrs["agreekit_random_seed"] = int(seed)

    if save_path is not None:
        out_path = Path(save_path)
        idata.to_netcdf(out_path)

    if return_model:
        return idata, model
    return idata


def _arviz_summary(az: Any, idata: Any, var_names: list[str], hdi_prob: float):
    """Call az.summary across both ArviZ 0.23.x and ArviZ 1.x."""
    try:
        return az.summary(idata, var_names=var_names, hdi_prob=hdi_prob)
    except TypeError:
        return az.summary(idata, var_names=var_names, ci_prob=hdi_prob, ci_kind="hdi")


def _hdi_bounds(az: Any, values: np.ndarray, hdi_prob: float) -> tuple[float, float]:
    """Compute scalar HDI bounds using ArviZ."""
    bounds = np.asarray(az.hdi(np.asarray(values, dtype=float), hdi_prob=hdi_prob), dtype=float)
    return float(bounds[0]), float(bounds[1])


def _extract_param_summary(
    az: Any,
    idata: Any,
    summary_df: Any,
    name: str,
    hdi_prob: float,
) -> ParameterSummary:
    """Extract scalar summary stats directly from xarray posterior + az.summary."""
    da = idata.posterior[name]
    mean = float(da.mean(dim=("chain", "draw")).item())
    sd = float(da.std(dim=("chain", "draw"), ddof=1).item())
    median = float(da.median(dim=("chain", "draw")).item())
    hdi_low, hdi_high = _hdi_bounds(az, da.to_numpy().ravel(), hdi_prob)

    def _opt(col: str) -> float | None:
        if summary_df is not None and name in summary_df.index and col in summary_df.columns:
            val = float(summary_df.loc[name, col])
            return val if math.isfinite(val) else None
        return None

    return ParameterSummary(
        mean=mean,
        sd=sd,
        median=median,
        hdi_low=hdi_low,
        hdi_high=hdi_high,
        hdi_prob=float(hdi_prob),
        r_hat=_opt("r_hat"),
        ess_bulk=_opt("ess_bulk"),
        ess_tail=_opt("ess_tail"),
        mcse_mean=_opt("mcse_mean"),
    )


def summarize_bayesian_ba(
    idata: Any,
    *,
    hdi_prob: float = 0.94,
    family: str | None = None,
    k: float | None = None,
) -> BayesianBlandAltmanSummary:
    """Summarize a fitted hierarchical Bland-Altman InferenceData/DataTree.

    Computes posterior means, SDs, medians, and HDIs (default 94%) for bias,
    variance components (``sigma_between``, ``sigma_within``, ``sigma_total``),
    limits of agreement (``loa_lower``, ``loa_upper``), ICC, and (when present)
    Student-t degrees of freedom ``nu`` and the implied marginal within-subject
    SD ``sigma_within * sqrt(nu / (nu - 2))`` across draws with ``nu > 2``.
    """
    if not (math.isfinite(hdi_prob) and 0.0 < hdi_prob < 1.0):
        raise ValueError("hdi_prob must lie strictly between 0 and 1")
    if family is not None and family not in VALID_FAMILIES:
        raise ValueError(f"family must be one of {VALID_FAMILIES!r}, got {family!r}")
    if k is not None and (isinstance(k, bool) or not math.isfinite(k) or k <= 0):
        raise ValueError("k must be a finite positive number")
    _, az = _require_bayes()

    posterior = idata.posterior
    var_names = [name for name in SUMMARY_VARS if name in posterior.data_vars]
    has_nu = "nu" in posterior.data_vars
    if has_nu:
        var_names.append("nu")

    summary_df = _arviz_summary(az, idata, var_names, hdi_prob)

    inferred_family = family or str(
        posterior.attrs.get("agreekit_family", "student_t" if has_nu else "normal")
    )
    inferred_k = k if k is not None else posterior.attrs.get("agreekit_k", Z_95)
    seed_attr = posterior.attrs.get("agreekit_random_seed")
    random_seed = int(seed_attr) if seed_attr is not None else None

    n_obs = int(posterior.sizes["obs"]) if "obs" in posterior.sizes else None
    if n_obs is None and hasattr(idata, "observed_data") and "diff" in idata.observed_data:
        n_obs = int(idata.observed_data["diff"].sizes["obs"])
    n_subjects = int(posterior.sizes["subject"]) if "subject" in posterior.sizes else None
    n_chains = int(posterior.sizes["chain"]) if "chain" in posterior.sizes else None
    n_draws = int(posterior.sizes["draw"]) if "draw" in posterior.sizes else None

    n_divergences: int | None = None
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        n_divergences = int(idata.sample_stats["diverging"].sum().item())

    prob_bias_gt_zero = float((posterior["bias"] > 0).mean(dim=("chain", "draw")).item())

    nu_summary = (
        _extract_param_summary(az, idata, summary_df, "nu", hdi_prob) if has_nu else None
    )

    sigma_within_marginal: ParameterSummary | None = None
    if has_nu:
        nu_vals = posterior["nu"].to_numpy().ravel()
        sw_vals = posterior["sigma_within"].to_numpy().ravel()
        valid = nu_vals > 2.0
        if np.any(valid):
            marginal = sw_vals[valid] * np.sqrt(nu_vals[valid] / (nu_vals[valid] - 2.0))
            lo, hi = _hdi_bounds(az, marginal, hdi_prob)
            sigma_within_marginal = ParameterSummary(
                mean=float(np.mean(marginal)),
                sd=float(np.std(marginal, ddof=1)) if marginal.size > 1 else float("nan"),
                median=float(np.median(marginal)),
                hdi_low=lo,
                hdi_high=hi,
                hdi_prob=float(hdi_prob),
            )

    return BayesianBlandAltmanSummary(
        family=inferred_family,
        k=float(inferred_k),
        hdi_prob=float(hdi_prob),
        n_obs=n_obs,
        n_subjects=n_subjects,
        bias=_extract_param_summary(az, idata, summary_df, "bias", hdi_prob),
        sigma_between=_extract_param_summary(az, idata, summary_df, "sigma_between", hdi_prob),
        sigma_within=_extract_param_summary(az, idata, summary_df, "sigma_within", hdi_prob),
        sigma_total=_extract_param_summary(az, idata, summary_df, "sigma_total", hdi_prob),
        loa_lower=_extract_param_summary(az, idata, summary_df, "loa_lower", hdi_prob),
        loa_upper=_extract_param_summary(az, idata, summary_df, "loa_upper", hdi_prob),
        icc=_extract_param_summary(az, idata, summary_df, "icc", hdi_prob),
        nu=nu_summary,
        sigma_within_marginal_sd=sigma_within_marginal,
        prob_bias_gt_zero=prob_bias_gt_zero,
        n_divergences=n_divergences,
        n_chains=n_chains,
        n_draws=n_draws,
        random_seed=random_seed,
    )


__all__ = [
    "DEFAULT_RANDOM_SEED",
    "BayesianBlandAltmanSummary",
    "ParameterSummary",
    "build_bayesian_bland_altman_model",
    "fit_bayesian_bland_altman",
    "summarize_bayesian_ba",
]
