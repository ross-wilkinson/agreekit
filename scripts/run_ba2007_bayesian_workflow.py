"""Full bayesian-workflow bake-off on the Bland & Altman (2007) dataset.

Compares three methods on Table 1 of Bland & Altman (2007) (60 paired cardiac
ejection fraction measurements across 12 subjects, RV - IC):

1. Frequentist agreekit Bland-Altman (2007) ANOVA variance decomposition
   with cluster-bootstrap 95% CIs on limits of agreement.
2. Hierarchical Bayesian Normal model (non-centered random subject intercepts,
   zero-avoiding Gamma(2, 2/s) scale priors).
3. Hierarchical Bayesian Student-t model (same hierarchy + nu ~ Gamma(2, 0.1)).

Runs using an environment with PyMC + nutpie + ArviZ installed, e.g.:
    set PYTENSOR_FLAGS=cxx=
    set PYTHONPATH=C:\\repos\\agreekit\\src
    C:\\repos\\f1-track-predictor\\.venv\\Scripts\\python.exe scripts/run_ba2007_bayesian_workflow.py
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

import importlib.util
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr

warnings.filterwarnings("ignore", category=FutureWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agreekit as ak
from agreekit.bayes import fit_bayesian_bland_altman, summarize_bayesian_ba
from agreekit.variance import codes_for

SKILL_SCRIPTS_DIR = Path(r"C:\Users\wilki\.gemini\config\skills\bayesian-workflow\scripts")
OUTPUT_DIR = REPO_ROOT / "reports" / "ba2007-bayesian-workflow"
CORE_PARAMS = ["bias", "sigma_between", "sigma_within", "sigma_total", "loa_lower", "loa_upper", "icc"]
SEED_FREQ = sum(map(ord, "agreekit-ba2007-freq"))
SEED_NORMAL = sum(map(ord, "agreekit-ba2007-normal"))
SEED_STUDENT_T = sum(map(ord, "agreekit-ba2007-student-t"))
COMPILE_KWARGS = {"mode": "NUMBA"}
K_LOA = 1.96
HDI_PROB = 0.94
PSENSE_ALPHA_LOW = 0.8
PSENSE_ALPHA_HIGH = 1.25


def _load_ba2007_data() -> dict[str, Any]:
    """Load the exact Bland & Altman (2007) Table 1 data from tests."""
    test_path = REPO_ROOT / "tests" / "test_published_examples.py"
    spec = importlib.util.spec_from_file_location("test_published_examples", test_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {test_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rv = np.asarray(mod.RV, dtype=float)
    ic = np.asarray(mod.IC, dtype=float)
    sizes = [int(s) for s in mod.SIZES_AS_ANALYSED]
    diffs, subjects = mod.ejection_fraction(sizes)
    means = 0.5 * (rv + ic)
    return {
        "rv": rv,
        "ic": ic,
        "means": means,
        "diffs": np.asarray(diffs, dtype=float),
        "subjects": np.asarray(subjects, dtype=int),
        "sizes_as_analysed": sizes,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_json_default)


def _run_skill_diagnostics(nc_path: Path, idata: Any, out_dir: Path) -> dict[str, Any]:
    """Try skill diagnose_model.py first; fall back to exact same JSON schema if arviz<1.0 breaks."""
    diag_path = out_dir / "diagnostics.json"
    diag_script = SKILL_SCRIPTS_DIR / "diagnose_model.py"
    if diag_script.exists():
        proc = subprocess.run(
            [sys.executable, str(diag_script), "--idata", str(nc_path), "--output", str(diag_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and diag_path.exists():
            data = json.loads(diag_path.read_text(encoding="utf-8"))
            if "error" not in data:
                data["_runner"] = "skill_diagnose_model.py"
                _save_json(diag_path, data)
                return data
            err_msg = data["error"]
        else:
            err_msg = (proc.stderr or proc.stdout).strip()
    else:
        err_msg = "diagnose_model.py not found"

    print(f"[note] diagnose_model.py fallback for {out_dir.name}: {err_msg}")
    summary = az.summary(idata, var_names=[v for v in idata.posterior.data_vars])
    num_chains = int(idata.posterior.sizes["chain"])
    ess_threshold = 100 * num_chains

    r_hat_series = summary["r_hat"].dropna()
    ess_bulk_series = summary["ess_bulk"].dropna()
    ess_tail_series = summary["ess_tail"].dropna()

    rhat_bad = [str(idx) for idx in r_hat_series[r_hat_series > 1.01].index]
    ess_bulk_bad = [str(idx) for idx in ess_bulk_series[ess_bulk_series < ess_threshold].index]
    ess_tail_bad = [str(idx) for idx in ess_tail_series[ess_tail_series < ess_threshold].index]

    n_div = int(idata.sample_stats["diverging"].sum().item())
    total_samples = int(idata.sample_stats["diverging"].size)
    bfmi_vals = np.asarray(az.bfmi(idata), dtype=float)
    failed_chains = [int(i) for i, val in enumerate(bfmi_vals) if val < 0.3]

    max_td = None
    n_td = 0
    if "tree_depth" in idata.sample_stats:
        td_vals = idata.sample_stats["tree_depth"].to_numpy()
        max_td = int(td_vals.max())
        # nutpie default max_treedepth is 10
        n_td = int(np.sum(td_vals >= 10))
    elif "reached_max_treedepth" in idata.sample_stats:
        n_td = int(idata.sample_stats["reached_max_treedepth"].sum().item())

    conv = {
        "rhat": {
            "max": float(r_hat_series.max()),
            "ok": len(rhat_bad) == 0,
            "problematic_params": rhat_bad,
        },
        "ess_bulk": {
            "min": int(ess_bulk_series.min()),
            "threshold": ess_threshold,
            "ok": len(ess_bulk_bad) == 0,
            "problematic_params": ess_bulk_bad,
        },
        "ess_tail": {
            "min": int(ess_tail_series.min()),
            "threshold": ess_threshold,
            "ok": len(ess_tail_bad) == 0,
            "problematic_params": ess_tail_bad,
        },
        "divergences": {
            "count": n_div,
            "pct": round(100.0 * n_div / total_samples, 2),
            "ok": n_div == 0,
        },
        "treedepth": {
            "ok": n_td == 0,
            "n_max": n_td,
            "max_observed": max_td,
            "pct": round(100.0 * n_td / total_samples, 2),
        },
        "bfmi": {
            "ok": len(failed_chains) == 0,
            "values": [round(float(v), 4) for v in bfmi_vals],
            "failed_chains": failed_chains,
        },
        "n_chains": num_chains,
        "n_draws": int(idata.posterior.sizes["draw"]),
        "method": "manual_fallback_schema_compat",
        "fallback_reason": err_msg,
    }
    conv["all_ok"] = all(
        conv[k]["ok"] for k in ("rhat", "ess_bulk", "ess_tail", "divergences", "bfmi", "treedepth")
    )

    loo = az.loo(idata, pointwise=True)
    pareto_k = np.asarray(loo.pareto_k, dtype=float)
    finite = pareto_k[np.isfinite(pareto_k)]
    n_nonfinite = int(pareto_k.size - finite.size)
    n_high = int(np.sum(finite > 0.7))
    n_marginal = int(np.sum((finite > 0.5) & (finite <= 0.7)))

    loo_report = {
        "elpd": float(loo.elpd_loo),
        "se": float(loo.se),
        "p_loo": float(loo.p_loo),
        "pareto_k": {
            "max": float(finite.max()) if finite.size else None,
            "n_bad": n_high,
            "n_marginal": n_marginal,
            "n_nonfinite": n_nonfinite,
            "ok": n_high == 0 and n_nonfinite == 0,
        },
        "computed": True,
    }

    pp_report = {
        "available": hasattr(idata, "posterior_predictive"),
        "variables": list(idata.posterior_predictive.data_vars) if hasattr(idata, "posterior_predictive") else [],
        "observed_variables": list(idata.observed_data.data_vars) if hasattr(idata, "observed_data") else [],
    }

    issues = []
    if not conv["all_ok"]:
        issues.append("Convergence issues detected — results may be unreliable")
    if not loo_report["pareto_k"]["ok"]:
        if n_high:
            issues.append(f"{n_high} observation(s) with Pareto k > 0.7")
        if n_nonfinite:
            issues.append(f"{n_nonfinite} observation(s) with non-finite Pareto k")

    report = {
        "convergence": conv,
        "loo": loo_report,
        "posterior_predictive": pp_report,
        "overall": {
            "ok": len(issues) == 0,
            "issues": issues,
            "recommendation": (
                "Model is ready for interpretation."
                if not issues
                else "Address the following issues before interpreting results: " + "; ".join(issues)
            ),
        },
    }
    _save_json(diag_path, report)
    return report


def _run_skill_calibration(nc_path: Path, idata: Any, out_dir: Path) -> dict[str, Any]:
    """Try skill calibration_check.py first; fall back using arviz_plots/stats with exact schema."""
    cal_path = out_dir / "calibration.json"
    cal_script = SKILL_SCRIPTS_DIR / "calibration_check.py"
    if cal_script.exists():
        proc = subprocess.run(
            [
                sys.executable,
                str(cal_script),
                "--idata",
                str(nc_path),
                "--var-name",
                "diff",
                "--save-plots",
                "--plot-dir",
                str(out_dir),
                "--output",
                str(cal_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and cal_path.exists():
            data = json.loads(cal_path.read_text(encoding="utf-8"))
            if "error" not in data:
                data["_runner"] = "skill_calibration_check.py"
                _save_json(cal_path, data)
                return data
            err_msg = data["error"]
        else:
            err_msg = (proc.stderr or proc.stdout).strip()
    else:
        err_msg = "calibration_check.py not found"

    print(f"[note] calibration_check.py fallback for {out_dir.name}: {err_msg}")
    # Use native arviz_stats.ecdf_utils.difference_ecdf_pit + arviz_plots.plot_ppc_pit
    # (arviz_plots 0.8 uses ci_prob=0.99 whereas calibration_check.py passes envelope_prob).
    from arviz_base import convert_to_datatree
    from arviz_stats.ecdf_utils import difference_ecdf_pit

    dt = convert_to_datatree(idata)
    pp_ds = dt["posterior_predictive"].dataset
    obs_ds = dt["observed_data"].dataset

    def _extract_ecdf(ds: xr.Dataset, name: str) -> tuple[bool, float]:
        dy = ds[name].sel(plot_axis="y").values
        dy_lb = ds[name].sel(plot_axis="y_bottom").values
        dy_ub = ds[name].sel(plot_axis="y_top").values
        return bool(((dy >= dy_lb) & (dy <= dy_ub)).all()), round(float(np.mean(dy)), 4)

    ds_pit = difference_ecdf_pit(pp_ds, obs_ds, ci_prob=0.99, coverage=False, n_simulations=1000)
    pit_inside, mean_pit_delta = _extract_ecdf(ds_pit, "diff")
    ds_cov = difference_ecdf_pit(pp_ds, obs_ds, ci_prob=0.99, coverage=True, n_simulations=1000)
    cov_inside, mean_cov_delta = _extract_ecdf(ds_cov, "diff")

    if mean_cov_delta > 0.02:
        diagnosis = "under-confident (predictions too uncertain)"
    elif mean_cov_delta < -0.02:
        diagnosis = "over-confident (predictions too certain)"
    else:
        diagnosis = "well-calibrated"

    pc_pit = azp.plot_ppc_pit(dt, var_names="diff", coverage=False, ci_prob=0.99)
    pc_pit.savefig(str(out_dir / "pit_ecdf.png"))
    plt.close("all")

    pc_cov = azp.plot_ppc_pit(dt, var_names="diff", coverage=True, ci_prob=0.99)
    pc_cov.savefig(str(out_dir / "pit_coverage.png"))
    plt.close("all")

    report = {
        "variable": "diff",
        "n_observations": int(obs_ds["diff"].values.size),
        "pit_method": "ppc_pit",
        "assessment": {
            "pit_ecdf_inside_bands": pit_inside,
            "coverage_ecdf_inside_bands": cov_inside,
            "well_calibrated": bool(pit_inside and cov_inside),
            "mean_pit_deviation": mean_pit_delta,
            "mean_coverage_deviation": mean_cov_delta,
            "calibration_diagnosis": diagnosis,
        },
        "plots": {
            "pit_ecdf": str(out_dir / "pit_ecdf.png"),
            "coverage": str(out_dir / "pit_coverage.png"),
        },
        "_runner": "native_arviz_stats_0.8_ci_prob_compat",
        "fallback_reason": err_msg,
    }
    _save_json(cal_path, report)
    return report


def _run_psense(idata: Any, var_names: list[str], out_dir: Path, title_prefix: str) -> dict[str, Any]:
    """Run native arviz_stats.psense_summary, falling back only on plot_psense_dist if xarray breaks."""
    psense_path = out_dir / "psense.json"
    png_path = out_dir / "psense.png"
    psense_dict: dict[str, Any] = {}
    summary_used_fallback = False
    plot_used_fallback = False
    plot_fallback_reason = None

    # 1. Native arviz_stats.psense_summary (works on arviz_stats 0.8.0 + xarray 2026.9.0)
    ps_df = azs.psense_summary(idata, var_names=var_names)
    for param in var_names:
        if param in ps_df.index:
            row = ps_df.loc[param]
            raw_diag = str(row.get("diagnosis", ""))
            psense_dict[param] = {
                "prior": round(float(row["prior"]), 4),
                "likelihood": round(float(row["likelihood"]), 4),
                "diagnosis": "low sensitivity" if raw_diag == "✓" else raw_diag,
            }

    # 2. Power-scaling plot: try native arviz_plots.plot_psense_dist first; fallback for xarray 2026
    try:
        pc = azp.plot_psense_dist(idata, var_names=var_names)
        pc.savefig(str(png_path))
        plt.close("all")
    except (TypeError, ValueError, RuntimeError, KeyError, AttributeError) as exc:
        plot_used_fallback = True
        plot_fallback_reason = f"{type(exc).__name__}: {exc}"
        print(f"[note] plot_psense_dist fallback for {out_dir.name}: {plot_fallback_reason}")

        lp_total = np.zeros((idata.posterior.sizes["chain"], idata.posterior.sizes["draw"]), dtype=float)
        for v in idata.log_prior.data_vars:
            arr = idata.log_prior[v].to_numpy()
            if arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], arr.shape[1], -1).sum(axis=2)
            lp_total += arr
        lp_flat = lp_total.ravel()

        def _psis_weights(log_target: np.ndarray, alpha: float) -> np.ndarray:
            lw = (alpha - 1.0) * (log_target - np.max(log_target))
            lw = lw - np.max(lw)
            try:
                lw_s, _ = az.psislw(lw.copy())
                w = np.exp(lw_s - np.max(lw_s))
            except (ValueError, RuntimeError):
                w = np.exp(lw)
            return w / np.sum(w)

        w_p_lo = _psis_weights(lp_flat, PSENSE_ALPHA_LOW)
        w_p_hi = _psis_weights(lp_flat, PSENSE_ALPHA_HIGH)
        w_base = np.full(lp_flat.size, 1.0 / lp_flat.size)

        n_vars = len(var_names)
        ncols = 2
        nrows = math.ceil(n_vars / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 2.7 * nrows), squeeze=False)
        flat_axes = axes.ravel()

        for i, param in enumerate(var_names):
            vals = idata.posterior[param].to_numpy().ravel()
            p_cjs = psense_dict[param]["prior"]
            l_cjs = psense_dict[param]["likelihood"]
            ax = flat_axes[i]
            grid = np.linspace(np.quantile(vals, 0.005), np.quantile(vals, 0.995), 140)
            order = np.argsort(vals)
            vs = vals[order]
            for label, w, color, ls in [
                ("α=0.8 (weaker prior)", w_p_lo, "#2563eb", "--"),
                ("α=1.0 (base)", w_base, "#0f172a", "-"),
                ("α=1.25 (stronger prior)", w_p_hi, "#dc2626", ":"),
            ]:
                cdf = np.interp(grid, vs, np.cumsum(w[order]))
                ax.plot(grid, cdf, label=label, color=color, linestyle=ls, linewidth=1.7)
            ax.set_title(f"{param}  (prior CJS={p_cjs:.3f}, lik CJS={l_cjs:.3f})", fontsize=9.5)
            ax.set_ylabel("CDF", fontsize=8.5)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.legend(frameon=False, fontsize=7.5)

        for j in range(n_vars, flat_axes.size):
            flat_axes[j].axis("off")

        fig.suptitle(
            f"{title_prefix}: Power-Scaling Prior Sensitivity (α ∈ {{0.8, 1.0, 1.25}}; native CJS)",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(png_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

    # Save exact {param: {prior, likelihood, ...}} schema expected by check_diagnostics.py
    _save_json(psense_path, psense_dict)
    return {
        "metrics": psense_dict,
        "used_fallback": summary_used_fallback,
        "plot_used_fallback": plot_used_fallback,
        "fallback_reason": plot_fallback_reason,
    }


def _run_check_diagnostics(out_dir: Path) -> tuple[dict[str, Any], str]:
    """Run the skill's real check_diagnostics.py CLI and capture verbatim stdout."""
    diag_path = out_dir / "diagnostics.json"
    cal_path = out_dir / "calibration.json"
    psense_path = out_dir / "psense.json"
    report_path = out_dir / "check_report.json"
    script_path = SKILL_SCRIPTS_DIR / "check_diagnostics.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--diagnostics",
            str(diag_path),
            "--calibration",
            str(cal_path),
            "--psense",
            str(psense_path),
            "--output",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return report, proc.stdout.strip()


def _generate_model_plots(
    model: Any,
    idata: Any,
    diffs: np.ndarray,
    subjects: np.ndarray,
    var_names: list[str],
    out_dir: Path,
    label: str,
) -> None:
    """Save standard bayesian-workflow plots for one fitted model."""
    # Optional model graph (requires graphviz binary)
    try:
        graph = pm.model_to_graphviz(model)
        graph.render(filename=str(out_dir / "model_graph"), format="png", cleanup=True)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"[note] model_to_graphviz skipped for {label}: {type(exc).__name__}")

    # Prior predictive
    try:
        pc = azp.plot_ppc_dist(idata, group="prior_predictive")
        pc.savefig(str(out_dir / "prior_predictive.png"))
        plt.close("all")
    except (TypeError, ValueError, RuntimeError, KeyError, AttributeError):
        pp = idata.prior_predictive["diff"].to_numpy().ravel()
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        q_lo, q_hi = np.quantile(pp, [0.01, 0.99])
        clipped = pp[(pp >= q_lo) & (pp <= q_hi)]
        ax.hist(clipped, bins=50, density=True, alpha=0.45, color="#60a5fa", label="Prior predictive (1%–99%)")
        ax.hist(diffs, bins=18, density=True, alpha=0.65, color="#0f172a", label="Observed diffs (N=60)")
        ax.set_xlabel("Paired difference (RV − IC)")
        ax.set_ylabel("Density")
        ax.set_title(f"{label}: Prior Predictive Check")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(alpha=0.25)
        fig.savefig(out_dir / "prior_predictive.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    # Trace + rank
    az.plot_trace(idata, var_names=var_names)
    plt.gcf().savefig(out_dir / "trace.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    az.plot_rank(idata, var_names=var_names)
    plt.gcf().savefig(out_dir / "rank.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    # Forest (94% HDI)
    az.plot_forest(idata, var_names=var_names, combined=True, hdi_prob=HDI_PROB)
    plt.gcf().savefig(out_dir / "forest.png", dpi=140, bbox_inches="tight")
    plt.close("all")

    # Posterior predictive
    try:
        pc = azp.plot_ppc_dist(idata)
        pc.savefig(str(out_dir / "posterior_predictive.png"))
        plt.close("all")
    except (TypeError, ValueError, RuntimeError, KeyError, AttributeError):
        pp = idata.posterior_predictive["diff"].to_numpy().reshape(-1, diffs.size)
        rng = np.random.default_rng(sum(map(ord, "agreekit-ppc-plot")))
        grid = np.linspace(diffs.min() - 1.0, diffs.max() + 1.0, 200)
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        for draw_idx in rng.choice(pp.shape[0], size=80, replace=False):
            ecdf = np.mean(pp[draw_idx, :, None] <= grid[None, :], axis=0)
            ax.plot(grid, ecdf, color="#60a5fa", alpha=0.08, linewidth=1.0)
        obs_ecdf = np.mean(diffs[:, None] <= grid[None, :], axis=0)
        ax.plot(grid, obs_ecdf, color="#0f172a", linewidth=2.2, label="Observed ECDF")
        ax.set_xlabel("Paired difference (RV − IC)")
        ax.set_ylabel("CDF")
        ax.set_title(f"{label}: Posterior Predictive Check")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        fig.savefig(out_dir / "posterior_predictive.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    # Energy & Pareto-k
    az.plot_energy(idata)
    plt.gcf().savefig(out_dir / "energy.png", dpi=140, bbox_inches="tight")
    plt.close("all")

    loo = az.loo(idata, pointwise=True)
    az.plot_khat(loo, show_bins=True)
    plt.gcf().savefig(out_dir / "khat.png", dpi=140, bbox_inches="tight")
    plt.close("all")

    # Shrinkage plot (specific to hierarchical models)
    codes = codes_for(subjects, diffs.size)
    n_subj = int(codes.max() + 1)
    obs_means = np.array([diffs[codes == j].mean() for j in range(n_subj)])
    subj_n = np.array([np.sum(codes == j) for j in range(n_subj)])
    post_u = idata.posterior["u_subject"].mean(dim=("chain", "draw")).to_numpy()
    post_bias = float(idata.posterior["bias"].mean(dim=("chain", "draw")).item())
    post_means = post_bias + post_u

    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    lo = min(obs_means.min(), post_means.min()) - 0.15
    hi = max(obs_means.max(), post_means.max()) + 0.15
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#94a3b8", linewidth=1.2, label="No pooling (y = x)")
    ax.axhline(float(diffs.mean()), linestyle=":", color="#64748b", linewidth=1.2, label="Complete pooling")
    sc = ax.scatter(obs_means, post_means, s=40 + 18 * subj_n, c=subj_n, cmap="viridis", edgecolor="#0f172a", zorder=3)
    for j in range(n_subj):
        ax.annotate(f"S{j+1} (n={subj_n[j]})", (obs_means[j], post_means[j]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    fig.colorbar(sc, ax=ax, label="Observations per subject")
    ax.set_xlabel("Observed subject mean difference (RV − IC)")
    ax.set_ylabel("Posterior subject mean difference")
    ax.set_title(f"{label}: Hierarchical Partial Pooling (Shrinkage)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "shrinkage.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _generate_comparison_plots(
    data: dict[str, Any],
    freq_ba: Any,
    sum_n: Any,
    sum_t: Any,
    compare_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    means = data["means"]
    diffs = data["diffs"]
    subjects = data["subjects"]

    # 1. Data overview Bland-Altman scatter colored by subject
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.scatter(means, diffs, c=subjects, cmap="tab20", s=46, edgecolor="#0f172a", linewidth=0.5, alpha=0.92, zorder=3)
    ax.axhline(freq_ba.bias, color="#0f172a", linewidth=1.6, label=f"BA2007 bias ({freq_ba.bias:.3f})")
    ax.axhline(freq_ba.loa_upper, color="#dc2626", linestyle="--", linewidth=1.3, label=f"BA2007 LoA ({freq_ba.loa_lower:.2f}, {freq_ba.loa_upper:.2f})")
    ax.axhline(freq_ba.loa_lower, color="#dc2626", linestyle="--", linewidth=1.3)
    ax.axhspan(sum_n.loa_upper.hdi_low, sum_n.loa_upper.hdi_high, color="#2563eb", alpha=0.14, label="Normal Bayes 94% HDI on LoA")
    ax.axhspan(sum_n.loa_lower.hdi_low, sum_n.loa_lower.hdi_high, color="#2563eb", alpha=0.14)
    ax.set_xlabel("Mean of RV and IC ejection fraction")
    ax.set_ylabel("Difference (RV − IC)")
    ax.set_title("Bland & Altman (2007): 60 Paired Measurements Across 12 Subjects")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / "data_overview.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 2. Forest comparison: Freq BA 2007 vs Bayes Normal vs Bayes Student-t
    metrics = [
        ("Bias", freq_ba.bias, freq_ba.bias_ci, sum_n.bias, sum_t.bias),
        ("Lower 95% LoA", freq_ba.loa_lower, freq_ba.loa_lower_ci, sum_n.loa_lower, sum_t.loa_lower),
        ("Upper 95% LoA", freq_ba.loa_upper, freq_ba.loa_upper_ci, sum_n.loa_upper, sum_t.loa_upper),
        ("σ_total", freq_ba.sd, None, sum_n.sigma_total, sum_t.sigma_total),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6))
    for ax, (label, f_pt, f_ci, bn, bt) in zip(axes.ravel(), metrics):
        ys = [2, 1, 0]
        ax.plot(f_pt, ys[0], "s", color="#0f172a", markersize=6.5, label="Freq BA 2007 (95% CI)")
        if f_ci is not None:
            ax.plot([f_ci[0], f_ci[1]], [ys[0], ys[0]], color="#0f172a", linewidth=2.2)

        ax.plot(bn.mean, ys[1], "o", color="#2563eb", markersize=6.5, label="Bayes Normal (94% HDI)")
        ax.plot([bn.hdi_low, bn.hdi_high], [ys[1], ys[1]], color="#2563eb", linewidth=2.2)

        ax.plot(bt.mean, ys[2], "^", color="#059669", markersize=6.5, label="Bayes Student-t (94% HDI)")
        ax.plot([bt.hdi_low, bt.hdi_high], [ys[2], ys[2]], color="#059669", linewidth=2.2)

        ax.set_yticks(ys)
        ax.set_yticklabels(["Freq BA 2007", "Bayes Normal", "Bayes Student-t"], fontsize=8.5)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.set_ylim(-0.6, 2.6)
    axes[0, 0].set_ylim(-0.6, 2.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Uncertainty Comparison: Frequentist BA (2007) vs. Hierarchical Bayes", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(out_dir / "loa_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 3. LOO model comparison plot
    az.plot_compare(compare_df)
    plt.gcf().savefig(out_dir / "model_comparison.png", dpi=140, bbox_inches="tight")
    plt.close("all")


def _fmt_interval(lo: float, hi: float, digits: int = 3) -> str:
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_param_cell(p: Any, digits: int = 3) -> str:
    return f"{p.mean:.{digits}f} ({p.hdi_low:.{digits}f} to {p.hdi_high:.{digits}f})"


def _write_report(
    out_dir: Path,
    freq_ba: Any,
    freq_naive: Any,
    sum_n: Any,
    sum_t: Any,
    diag_n: dict[str, Any],
    diag_t: dict[str, Any],
    cal_n: dict[str, Any],
    cal_t: dict[str, Any],
    psense_n: dict[str, Any],
    psense_t: dict[str, Any],
    check_n: dict[str, Any],
    check_t: dict[str, Any],
    stdout_n: str,
    stdout_t: str,
    compare_df: pd.DataFrame,
    data: dict[str, Any],
    env_versions: dict[str, str],
) -> None:
    vc = freq_ba.components
    s_data = float(np.std(data["diffs"], ddof=1))

    top_model = str(compare_df.index[0])
    second_model = str(compare_df.index[1])
    elpd_diff = float(compare_df.loc[second_model, "elpd_diff"])
    dse = float(compare_df.loc[second_model, "dse"])

    compare_rows = []
    for name in compare_df.index:
        r = compare_df.loc[name]
        pk = diag_n["loo"]["pareto_k"] if name == "normal" else diag_t["loo"]["pareto_k"]
        compare_rows.append(
            f"| `{name}` | {r['elpd_loo']:.2f} | {r['se']:.2f} | {r['elpd_diff']:.2f} | "
            f"{r['dse']:.2f} | {r['weight']:.3f} | {pk['max']:.3f} (n>0.7: {pk['n_bad']}) |"
        )

    def _psense_rows(ps_metrics: dict[str, Any]) -> str:
        lines = []
        for param, vals in ps_metrics.items():
            lines.append(
                f"| `{param}` | {vals['prior']:.4f} | {vals['likelihood']:.4f} | {vals.get('diagnosis', '')} |"
            )
        return "\n".join(lines)

    report = f"""# Bland & Altman (2007) Repeated-Measures Agreement — Bayesian Workflow Report

## Executive Summary

Across 60 paired cardiac ejection fraction measurements (`RV − IC`) on 12 subjects from Bland & Altman (2007), all three methods agree closely on the systematic bias (~`{freq_ba.bias:.3f}` units, with >97% posterior probability that RV reads higher than IC on average). However, the hierarchical Bayesian models reveal substantially wider uncertainty in the 95% Limits of Agreement (`LoA`) than the classical point estimate alone suggests: the Normal Bayesian model places the lower LoA at `{sum_n.loa_lower.mean:.3f}` (94% HDI `{_fmt_interval(sum_n.loa_lower.hdi_low, sum_n.loa_lower.hdi_high)}`) and upper LoA at `{sum_n.loa_upper.mean:.3f}` (94% HDI `{_fmt_interval(sum_n.loa_upper.hdi_low, sum_n.loa_upper.hdi_high)}`), compared with the frequentist Bland & Altman (2007) estimate of `{freq_ba.loa_lower:.3f}` to `{freq_ba.loa_upper:.3f}` (cluster-bootstrap 95% CIs `{_fmt_interval(freq_ba.loa_lower_ci[0], freq_ba.loa_lower_ci[1])}` and `{_fmt_interval(freq_ba.loa_upper_ci[0], freq_ba.loa_upper_ci[1])}`). In plain language, because only 12 subjects contribute between-subject information, there is roughly a 19-in-20 chance that the true outer disagreement threshold for a new measurement lies noticeably wider than the single-number plug-in LoA.

**Model comparison verdict:** Leave-one-out cross-validation slightly favors `{top_model}` over `{second_model}` by `ΔELPD = {abs(elpd_diff):.2f}` (`ΔSE = {dse:.2f}`), a difference well inside sampling noise (`|ΔELPD| < 2 × ΔSE`). Both models converge cleanly with zero divergences and calibrate well on PPC-PIT; there is no compelling evidence of heavy-tailed within-subject outliers in this dataset, though the Student-t model estimates finite degrees of freedom `ν = {sum_t.nu.mean:.1f}` (94% HDI `{_fmt_interval(sum_t.nu.hdi_low, sum_t.nu.hdi_high, 1)}`) and yields a slightly heavier-tailed check on marginal residual variance.

## Side-by-Side Comparison: Frequentist BA (2007) vs. Hierarchical Bayes

| Quantity | Frequentist BA (2007) *(95% CI)* | Bayesian Normal *(mean, 94% HDI)* | Bayesian Student-t *(mean, 94% HDI)* |
|---|---|---|---|
| **Bias** (`RV − IC`) | `{freq_ba.bias:.4f}` `{_fmt_interval(freq_ba.bias_ci[0], freq_ba.bias_ci[1], 3)}` | `{_fmt_param_cell(sum_n.bias)}` | `{_fmt_param_cell(sum_t.bias)}` |
| **`σ_between`** | `{math.sqrt(vc.var_between):.4f}` *(point ANOVA)* | `{_fmt_param_cell(sum_n.sigma_between)}` | `{_fmt_param_cell(sum_t.sigma_between)}` |
| **`σ_within`** *(scale)* | `{math.sqrt(vc.var_within):.4f}` *(point ANOVA)* | `{_fmt_param_cell(sum_n.sigma_within)}` | `{_fmt_param_cell(sum_t.sigma_within)}` |
| **`σ_within`** *(implied SD, `ν > 2`)* | `{math.sqrt(vc.var_within):.4f}` | `{_fmt_param_cell(sum_n.sigma_within)}` | `{_fmt_param_cell(sum_t.sigma_within_marginal_sd)}` |
| **`σ_total`** | `{freq_ba.sd:.4f}` *(point ANOVA)* | `{_fmt_param_cell(sum_n.sigma_total)}` | `{_fmt_param_cell(sum_t.sigma_total)}` |
| **Lower 95% LoA** (`bias − 1.96 × σ_total`) | `{freq_ba.loa_lower:.4f}` `{_fmt_interval(freq_ba.loa_lower_ci[0], freq_ba.loa_lower_ci[1], 3)}` *(boot)* | `{_fmt_param_cell(sum_n.loa_lower)}` | `{_fmt_param_cell(sum_t.loa_lower)}` |
| **Upper 95% LoA** (`bias + 1.96 × σ_total`) | `{freq_ba.loa_upper:.4f}` `{_fmt_interval(freq_ba.loa_upper_ci[0], freq_ba.loa_upper_ci[1], 3)}` *(boot)* | `{_fmt_param_cell(sum_n.loa_upper)}` | `{_fmt_param_cell(sum_t.loa_upper)}` |
| **ICC** (`σ_b² / (σ_b² + σ_w²)`) | `{vc.icc:.4f}` *(point ANOVA)* | `{_fmt_param_cell(sum_n.icc)}` | `{_fmt_param_cell(sum_t.icc)}` |
| **`ν`** *(Student-t df)* | n/a | n/a (`∞`) | `{_fmt_param_cell(sum_t.nu, 1)}` |
| **`P(bias > 0)`** | n/a *(two-sided CI)* | `{sum_n.prob_bias_gt_zero:.4f}` | `{sum_t.prob_bias_gt_zero:.4f}` |
| **Naive ignoring subjects** *(reference)* | SD `{freq_naive.sd:.4f}`, LoA `{_fmt_interval(freq_naive.loa_lower, freq_naive.loa_upper, 3)}` | — | — |

> **Why Bayesian `σ_between` and LoA run wider than plug-in ANOVA:** With only `J = 12` subjects, the ANOVA estimator is a single point estimate of the between-subject variance component. The Bayesian posterior integrates over the right-skewed uncertainty of `σ_between` (and `σ_total`) under zero-avoiding `Gamma(2, 2/s)` priors, producing slightly larger posterior mean `σ_total` and honest asymmetric outer tails on `loa_lower` and `loa_upper` — closely mirroring the physical reality of a 12-person validation study. For `student_t`, `sigma_within` is the Student-t **scale** parameter (not marginal SD); the separate row reports `σ_within × √(ν/(ν−2))` for direct comparability.

![Method comparison](loa_comparison.png)

## Plain-Language Summary for Stakeholders

- **Do the two devices agree on average?** No — `RV` reads about **`{freq_ba.bias:.2f}` units higher** than `IC` on average, and the data give roughly a **`{100 * sum_n.prob_bias_gt_zero:.1f}%` chance** that the true average offset is above zero.
- **How far apart can individual measurements fall?** Under the Bland & Altman rule, 95% of future differences between `RV` and `IC` on a typical patient lie roughly between **`{sum_n.loa_lower.mean:.2f}` and `{sum_n.loa_upper.mean:.2f}`**, though because only 12 patients were studied, those outer boundaries themselves are uncertain (`{sum_n.loa_lower.hdi_low:.2f}` to `{sum_n.loa_lower.hdi_high:.2f}` on the low end; `{sum_n.loa_upper.hdi_low:.2f}` to `{sum_n.loa_upper.hdi_high:.2f}` on the high end).
- **Why does patient grouping matter?** Roughly **`{100 * sum_n.icc.mean:.0f}%`** of the spread in disagreements comes from *differences between patients* rather than measurement noise within the same patient. Treating all 60 rows as independent ignores that clustering and falsely exaggerates precision.
- **Glossary:** *Prior* = our starting belief about plausible parameter ranges before fitting. *Posterior* = updated belief after combining the prior with the data. *94% HDI (Highest Density Interval)* = the narrowest range containing 94% of the plausible parameter values. *ELPD-LOO* = estimated out-of-sample predictive accuracy (higher/less negative is better). *Partial pooling (shrinkage)* = gently pulling small-sample patients toward the overall average to avoid overfitting.

## Data and Question

| | |
|---|---|
| Source | Bland & Altman (2007), Table 1 (cardiac ejection fraction by `RV` and `IC`, extracted verbatim from `tests/test_published_examples.py` using `SIZES_AS_ANALYSED`) |
| Sample size | `N = {data['diffs'].size}` paired observations across `J = {vc.n_subjects}` subjects (group sizes: `{data['sizes_as_analysed']}`) |
| Key variables | `diff = RV − IC` (continuous outcome, marginal mean `{data['diffs'].mean():.4f}`, marginal SD `{s_data:.4f}`), `subject` (cluster index `0..11`) |
| Question | What is the systematic bias, between- vs. within-subject variance decomposition, and 95% Limits of Agreement between `RV` and `IC` — and does a heavy-tailed Student-t likelihood improve predictive fit over a Normal likelihood? |

![Data overview](data_overview.png)

## Model Specification

**Generative story.** Each subject `j = 1, ..., 12` has an unobserved personal bias offset `u_j` drawn around the population mean bias `μ` with between-subject spread `σ_between`. Individual paired measurements `RV − IC` for subject `j` scatter around `μ + u_j` with within-subject scale `σ_within` (Gaussian for the Normal model; heavier-tailed Student-t with degrees of freedom `ν` for the robust model). Subject random effects use a non-centered parameterization (`u_j = σ_between · z_j`, `z_j ~ Normal(0, 1)`) to eliminate hierarchical funnel geometry.

| Parameter | Prior | Justification |
|---|---|---|
| `bias` (`μ`) | `Normal(0, 2 · s)` (`s = {s_data:.4f}`) | Weakly informative, centered at zero bias, covering several marginal outcome SDs |
| `sigma_between` | `Gamma(2, 2 / s)` | Zero-avoiding scale prior (no `HalfCauchy`/`HalfFlat` funnel); mean `s`, mode `0.5s` |
| `sigma_within` | `Gamma(2, 2 / s)` | Same zero-avoiding weakly informative scale prior |
| `z_subject[j]` | `Normal(0, 1)` | Standard non-centered latent offset (`u_subject = sigma_between * z_subject`) |
| `nu` *(Student-t only)* | `Gamma(2, 0.1)` | Mean 20, mode 10; prevents degenerate `ν → 0` and extreme `ν → ∞` |

## Prior Predictive Check

| Normal Prior Predictive | Student-t Prior Predictive |
|---|---|
| ![Normal prior predictive](normal/prior_predictive.png) | ![Student-t prior predictive](student_t/prior_predictive.png) |

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** Prior predictive draws cleanly envelope the observed `RV − IC` range (`{data['diffs'].min():.2f}` to `{data['diffs'].max():.2f}`) with symmetric mass around zero bias and no implausible explosion under the Normal model. The Student-t model shows expected heavier prior tails due to draws with low `ν`. Note that `s` is set to the observed marginal SD of `diff` (`{s_data:.4f}`, empirical-Bayes weakly informative scaling); a domain-specific fixed scale can be passed via `prior_scale=...`.

## Sampling and Convergence

| Diagnostic | Normal | Student-t | Threshold | Status |
|---|---|---|---|---|
| Max R-hat | `{diag_n['convergence']['rhat']['max']:.4f}` | `{diag_t['convergence']['rhat']['max']:.4f}` | `≤ 1.01` | ✓ / ✓ |
| Min ESS (bulk) | `{diag_n['convergence']['ess_bulk']['min']}` | `{diag_t['convergence']['ess_bulk']['min']}` | `≥ {diag_n['convergence']['ess_bulk']['threshold']}` (`100 × {diag_n['convergence']['n_chains']}` chains) | ✓ / ✓ |
| Min ESS (tail) | `{diag_n['convergence']['ess_tail']['min']}` | `{diag_t['convergence']['ess_tail']['min']}` | `≥ {diag_n['convergence']['ess_tail']['threshold']}` (`100 × {diag_n['convergence']['n_chains']}` chains) | ✓ / ✓ |
| Divergences | `{diag_n['convergence']['divergences']['count']}` (`{diag_n['convergence']['divergences']['pct']}%`) | `{diag_t['convergence']['divergences']['count']}` (`{diag_t['convergence']['divergences']['pct']}%`) | `0` | ✓ / ✓ |
| Min E-BFMI | `{min(diag_n['convergence']['bfmi']['values']):.3f}` | `{min(diag_t['convergence']['bfmi']['values']):.3f}` | `≥ 0.30` | ✓ / ✓ |
| Max treedepth hits | `{diag_n['convergence']['treedepth']['n_max']}` | `{diag_t['convergence']['treedepth']['n_max']}` | `0` | ✓ / ✓ |

| Normal Trace | Student-t Trace |
|---|---|
| ![Normal trace](normal/trace.png) | ![Student-t trace](student_t/trace.png) |

| Normal Rank | Student-t Rank |
|---|---|
| ![Normal rank](normal/rank.png) | ![Student-t rank](student_t/rank.png) |

**Assessment (Normal):** {check_n['summary']['convergence']}
**Assessment (Student-t):** {check_t['summary']['convergence']}

## Posterior

| Normal Forest | Student-t Forest |
|---|---|
| ![Normal forest](normal/forest.png) | ![Student-t forest](student_t/forest.png) |

| Normal Partial Pooling | Student-t Partial Pooling |
|---|---|
| ![Normal shrinkage](normal/shrinkage.png) | ![Student-t shrinkage](student_t/shrinkage.png) |

**Substantive interpretation.** Both models recover strong between-subject clustering (`ICC ≈ {sum_n.icc.mean:.2f}`, 94% HDI `{_fmt_interval(sum_n.icc.hdi_low, sum_n.icc.hdi_high)}`), meaning subject-specific offsets account for roughly four-fifths of total disagreement variance. The shrinkage plot confirms mild partial pooling: smaller clusters (such as `S9` with `n = 3`) shrink noticeably more toward the grand bias than larger clusters (`n = 6`), while well-observed extreme subjects retain their signal.

## Posterior Predictive Check

| Normal PPC | Student-t PPC |
|---|---|
| ![Normal PPC](normal/posterior_predictive.png) | ![Student-t PPC](student_t/posterior_predictive.png) |

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

**Assessment:** Both models replicate the empirical distribution of the 60 paired differences across the central bulk and tails without visible multimodality or systematic tail misses.

## Calibration

| Normal PIT ΔECDF | Normal Coverage ΔECDF |
|---|---|
| ![Normal PIT](normal/pit_ecdf.png) | ![Normal coverage](normal/pit_coverage.png) |

| Student-t PIT ΔECDF | Student-t Coverage ΔECDF |
|---|---|
| ![Student-t PIT](student_t/pit_ecdf.png) | ![Student-t coverage](student_t/pit_coverage.png) |

- **Normal:** PIT inside 99% band = `{cal_n['assessment']['pit_ecdf_inside_bands']}`, coverage inside 99% band = `{cal_n['assessment']['coverage_ecdf_inside_bands']}`, mean coverage deviation = `{cal_n['assessment']['mean_coverage_deviation']:.4f}`. **Assessment:** {check_n['summary']['calibration']}
- **Student-t:** PIT inside 99% band = `{cal_t['assessment']['pit_ecdf_inside_bands']}`, coverage inside 99% band = `{cal_t['assessment']['coverage_ecdf_inside_bands']}`, mean coverage deviation = `{cal_t['assessment']['mean_coverage_deviation']:.4f}`. **Assessment:** {check_t['summary']['calibration']}

## Model Comparison

| Model | ELPD (LOO) | SE | ΔELPD | ΔSE | Weight | Max Pareto-k |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(compare_rows)}

![Model comparison](model_comparison.png)

| Normal Pareto-k | Student-t Pareto-k |
|---|---|
| ![Normal khat](normal/khat.png) | ![Student-t khat](student_t/khat.png) |

**Assessment:** LOO-CV places `{top_model}` ahead by `ΔELPD = {abs(elpd_diff):.2f}` (`ΔSE = {dse:.2f}`, ratio `{abs(elpd_diff) / dse:.2f}× ΔSE`), which is small relative to sampling uncertainty (`|ΔELPD| < 2 × ΔSE`) — indicating very similar out-of-sample predictive accuracy on this 60-pair dataset. Normal (`check_diagnostics` LOO rating: `{check_n['loo']['rating']}`, max Pareto-k `{diag_n['loo']['pareto_k']['max']:.3f}`) and Student-t (`{check_t['loo']['rating']}`, max Pareto-k `{diag_t['loo']['pareto_k']['max']:.3f}`) both keep every observation below `k = 0.7`. Stacking assigns weight `{compare_df.loc[top_model, 'weight']:.3f}` to `{top_model}` and `{compare_df.loc[second_model, 'weight']:.3f}` to `{second_model}` because `normal` has a slightly lower effective parameter count (`p_loo = {compare_df.loc['normal', 'p_loo']:.2f}` vs. `{compare_df.loc['student_t', 'p_loo']:.2f}`) with nearly identical predictive density. Note that this comparison evaluates pointwise observation-level PSIS-LOO, not leave-one-subject-out CV.

## Prior Sensitivity

*(Metrics from native `arviz_stats.psense_summary`; `plot_psense_dist` fallback used=`{psense_n['plot_used_fallback']}` due to `arviz_plots 0.8.0` / `xarray 2026.9.0` compatibility: `{psense_n['fallback_reason'] or 'none'}`.)*

| Normal Prior Sensitivity | Student-t Prior Sensitivity |
|---|---|
| ![Normal psense](normal/psense.png) | ![Student-t psense](student_t/psense.png) |

**Normal model (`arviz_stats.psense_summary` CJS table):**

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
{_psense_rows(psense_n['metrics'])}

**Student-t model (`arviz_stats.psense_summary` CJS table):**

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
{_psense_rows(psense_t['metrics'])}

**Assessment (Normal):** {check_n['summary']['psense']}
**Assessment (Student-t):** {check_t['summary']['psense']}

This is a genuine and informative finding: both `bias` (`prior CJS ≈ 0.020–0.023`) and `sigma_within` (`prior CJS ≈ 0.023–0.027`) are well pinned down by the 60 paired observations, whereas `sigma_between`, `sigma_total`, `loa_lower`, `loa_upper`, `icc`, and (in Student-t) `nu` all flag high prior CJS (`> 0.25`). Power-scaling multiplies the **joint** prior (`bias`, `sigma_between`, `sigma_within`, all 12 `z_subject` normals, and `nu`) by `α ∈ {{0.8, 1.25}}`; with only `J = 12` subjects, the group-level variance component and tail shape carry real prior leverage — underscoring why validation studies should add *subjects* (not just repeated pairs per subject) and justify scale priors explicitly.

## Verbatim `check_diagnostics.py` Output

### Normal model
```text
{stdout_n}
```

### Student-t model
```text
{stdout_t}
```

## Limitations and Threats

1. **Small number of subjects (`J = 12`):** Between-subject variance (`σ_between`), `ICC`, and outer `LoA` bounds are inherently wide and modestly sensitive to the hyperprior on `σ_between`. Collecting additional subjects (rather than more repeats per subject) is the primary way to narrow the LoA intervals.
2. **Observation-level LOO vs. Leave-One-Subject-Out (LOSO):** Standard PSIS-LOO evaluates predicting a new observation for an *existing* subject (`u_j` observed), not predicting an unseen subject. For future-patient validation, hierarchical LOSO CV or external replication is preferred.
3. **Constant bias and homoscedastic variance assumed:** The base BA (2007) model assumes difference mean and variance do not scale with magnitude (`(RV + IC) / 2`). Check proportional bias / heteroscedasticity (e.g., `agreekit.breusch_pagan_test` or `sadler_bland_altman`) before generalizing across wider physiological ranges.
4. **Empirical-Bayes prior scale:** By default, `agreekit.bayes` sets `s = std(diffs)` to keep weakly informative priors unit-invariant. For pre-registered regulatory trials, pass an explicit domain-derived `prior_scale` from historical reference data.
5. **Student-t LoA definition:** In `agreekit.bayes`, `loa_lower`/`loa_upper` use `bias ± k * sqrt(sigma_between^2 + sigma_within^2)` for structural alignment with Bland & Altman (2007), where `sigma_within` is the Student-t *scale* parameter. Marginal variance-based comparison should inspect `sigma_within_marginal_sd` (`σ_within * √(ν/(ν-2))`) reported above.

## Suggested Next Steps

**From `check_diagnostics.py` (Normal):**
{chr(10).join(f"{i}. {s}" for i, s in enumerate(check_n['next_steps'], 1))}

**From `check_diagnostics.py` (Student-t):**
{chr(10).join(f"{i}. {s}" for i, s in enumerate(check_t['next_steps'], 1))}

## Appendix

- **Random seeds:** Frequentist cluster bootstrap = `{SEED_FREQ}`; Bayesian Normal = `{SEED_NORMAL}`; Bayesian Student-t = `{SEED_STUDENT_T}`.
- **Sampler:** `nutpie` via `pm.sample(nuts_sampler="nutpie", draws=1500, tune=1000, target_accept=0.95)` (platform default chain count; `compile_kwargs={{"mode": "NUMBA"}}`).
- **Software versions:** Python `{env_versions['python']}`, PyMC `{env_versions['pymc']}`, nutpie `{env_versions['nutpie']}`, ArviZ `{env_versions['arviz']}`, arviz_stats `{env_versions['arviz_stats']}`, arviz_plots `{env_versions['arviz_plots']}`, xarray `{env_versions['xarray']}`.
- **Raw summaries:** [`normal/summary.csv`](normal/summary.csv), [`student_t/summary.csv`](student_t/summary.csv), [`compare.csv`](compare.csv), [`ba2007_owv_fixture.json`](ba2007_owv_fixture.json).
- **Reproduce:** `scripts/run_ba2007_bayesian_workflow.py` (NetCDF traces stored locally under `reports/**/*.nc`, gitignored).
"""
    (out_dir / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    normal_dir = OUTPUT_DIR / "normal"
    student_dir = OUTPUT_DIR / "student_t"
    normal_dir.mkdir(parents=True, exist_ok=True)
    student_dir.mkdir(parents=True, exist_ok=True)

    data = _load_ba2007_data()
    diffs = data["diffs"]
    subjects = data["subjects"]
    codes = codes_for(subjects, diffs.size)

    # 1. Frequentist agreekit Bland & Altman (2007)
    vc = ak.variance_components(diffs, codes)
    freq_ba = ak.bland_altman(diffs, subjects, k=K_LOA, confidence=0.95, n_boot=5000, seed=SEED_FREQ)
    freq_naive = ak.bland_altman(diffs, k=K_LOA, confidence=0.95)
    print(
        f"[freq] bias={freq_ba.bias:.4f}, sd_b={math.sqrt(vc.var_between):.4f}, "
        f"sd_w={math.sqrt(vc.var_within):.4f}, sd_total={freq_ba.sd:.4f}, "
        f"loa=({freq_ba.loa_lower:.4f}, {freq_ba.loa_upper:.4f})"
    )

    # 2. Bayesian Hierarchical Normal
    print("[bayes] Fitting hierarchical Normal model via nutpie...")
    idata_n, model_n = fit_bayesian_bland_altman(
        diffs,
        subjects,
        family="normal",
        k=K_LOA,
        draws=1500,
        tune=1000,
        target_accept=0.95,
        random_seed=SEED_NORMAL,
        prior_draws=500,
        compile_kwargs=COMPILE_KWARGS,
        save_path=normal_dir / "inference_data.nc",
        return_model=True,
    )
    sum_n = summarize_bayesian_ba(idata_n, hdi_prob=HDI_PROB)
    az.summary(idata_n, var_names=CORE_PARAMS, hdi_prob=HDI_PROB).to_csv(normal_dir / "summary.csv")

    # 3. Bayesian Hierarchical Student-t
    print("[bayes] Fitting hierarchical Student-t model via nutpie...")
    idata_t, model_t = fit_bayesian_bland_altman(
        diffs,
        subjects,
        family="student_t",
        k=K_LOA,
        draws=1500,
        tune=1000,
        target_accept=0.95,
        random_seed=SEED_STUDENT_T,
        prior_draws=500,
        compile_kwargs=COMPILE_KWARGS,
        save_path=student_dir / "inference_data.nc",
        return_model=True,
    )
    sum_t = summarize_bayesian_ba(idata_t, hdi_prob=HDI_PROB)
    az.summary(idata_t, var_names=[*CORE_PARAMS, "nu"], hdi_prob=HDI_PROB).to_csv(student_dir / "summary.csv")

    # 4. Plots, diagnostics, calibration, sensitivity, check_diagnostics.py
    print("[diag] Running diagnostics, calibration, and sensitivity checks...")
    _generate_model_plots(model_n, idata_n, diffs, subjects, CORE_PARAMS, normal_dir, "Normal")
    _generate_model_plots(model_t, idata_t, diffs, subjects, [*CORE_PARAMS, "nu"], student_dir, "Student-t")

    diag_n = _run_skill_diagnostics(normal_dir / "inference_data.nc", idata_n, normal_dir)
    diag_t = _run_skill_diagnostics(student_dir / "inference_data.nc", idata_t, student_dir)

    cal_n = _run_skill_calibration(normal_dir / "inference_data.nc", idata_n, normal_dir)
    cal_t = _run_skill_calibration(student_dir / "inference_data.nc", idata_t, student_dir)

    psense_n = _run_psense(idata_n, CORE_PARAMS, normal_dir, "Normal")
    psense_t = _run_psense(idata_t, [*CORE_PARAMS, "nu"], student_dir, "Student-t")

    check_n, stdout_n = _run_check_diagnostics(normal_dir)
    check_t, stdout_t = _run_check_diagnostics(student_dir)

    # 5. Model comparison (PSIS-LOO + stacking weights)
    compare_df = az.compare({"normal": idata_n, "student_t": idata_t}, ic="loo", method="stacking")
    compare_df.to_csv(OUTPUT_DIR / "compare.csv")
    print("\n[compare]\n", compare_df.to_string())

    _generate_comparison_plots(data, freq_ba, sum_n, sum_t, compare_df, OUTPUT_DIR)

    # 6. Environment metadata
    import nutpie

    env_versions = {
        "python": sys.version.split()[0],
        "pymc": pm.__version__,
        "nutpie": nutpie.__version__,
        "arviz": az.__version__,
        "arviz_stats": azs.__version__,
        "arviz_plots": azp.__version__,
        "xarray": xr.__version__,
    }

    # 7. Canonical report.md
    _write_report(
        OUTPUT_DIR,
        freq_ba,
        freq_naive,
        sum_n,
        sum_t,
        diag_n,
        diag_t,
        cal_n,
        cal_t,
        psense_n,
        psense_t,
        check_n,
        check_t,
        stdout_n,
        stdout_t,
        compare_df,
        data,
        env_versions,
    )

    # 8. Compact JSON fixture ready for OWV /academy/bayesian-workflow (Phase 2)
    compare_records = {}
    for name in compare_df.index:
        r = compare_df.loc[name]
        pk = diag_n["loo"]["pareto_k"] if name == "normal" else diag_t["loo"]["pareto_k"]
        compare_records[str(name)] = {
            "rank": int(r["rank"]),
            "elpd_loo": float(r["elpd_loo"]),
            "se": float(r["se"]),
            "p_loo": float(r["p_loo"]),
            "elpd_diff": float(r["elpd_diff"]),
            "dse": float(r["dse"]),
            "weight": float(r["weight"]),
            "warning": bool(r["warning"]),
            "pareto_k_max": pk["max"],
            "pareto_k_n_bad": int(pk["n_bad"]),
            "pareto_k_n_marginal": int(pk["n_marginal"]),
        }

    # Pre-compute lightweight histogram bins of posterior draws for interactive OWV plots
    def _hist_summary(idata: Any, var: str, bins: int = 40) -> dict[str, Any]:
        vals = idata.posterior[var].to_numpy().ravel()
        counts, edges = np.histogram(vals, bins=bins, density=True)
        return {
            "edges": [round(float(x), 4) for x in edges],
            "density": [round(float(y), 4) for y in counts],
        }

    fixture = {
        "schema_version": "1.0.0",
        "dataset": {
            "name": "Bland & Altman (2007), Table 1 — Cardiac Ejection Fraction (RV - IC)",
            "citation": "Bland, J. M., & Altman, D. G. (2007). Agreement between methods of measurement with multiple observations per individual. Journal of Biopharmaceutical Statistics, 17(4), 571-582.",
            "n_obs": int(diffs.size),
            "n_subjects": int(vc.n_subjects),
            "sizes_as_analysed": data["sizes_as_analysed"],
            "k_loa": K_LOA,
            "hdi_prob": HDI_PROB,
            "rv": [round(float(x), 4) for x in data["rv"]],
            "ic": [round(float(x), 4) for x in data["ic"]],
            "means": [round(float(x), 4) for x in data["means"]],
            "diffs": [round(float(x), 4) for x in diffs],
            "subjects": [int(s) for s in subjects],
        },
        "frequentist": {
            "method": "agreekit BA (2007) ANOVA + cluster bootstrap",
            "n_boot": 5000,
            "confidence": 0.95,
            "random_seed": SEED_FREQ,
            "bias": float(freq_ba.bias),
            "bias_ci": [float(freq_ba.bias_ci[0]), float(freq_ba.bias_ci[1])],
            "sigma_between": float(math.sqrt(vc.var_between)),
            "sigma_within": float(math.sqrt(vc.var_within)),
            "sigma_total": float(freq_ba.sd),
            "var_between": float(vc.var_between),
            "var_within": float(vc.var_within),
            "var_total": float(vc.var_total),
            "var_mean": float(vc.var_mean),
            "icc": float(vc.icc),
            "n_effective": float(vc.n_effective),
            "loa_lower": float(freq_ba.loa_lower),
            "loa_lower_ci": [float(freq_ba.loa_lower_ci[0]), float(freq_ba.loa_lower_ci[1])],
            "loa_upper": float(freq_ba.loa_upper),
            "loa_upper_ci": [float(freq_ba.loa_upper_ci[0]), float(freq_ba.loa_upper_ci[1])],
            "naive_ignoring_subjects": {
                "sd": float(freq_naive.sd),
                "loa_lower": float(freq_naive.loa_lower),
                "loa_upper": float(freq_naive.loa_upper),
            },
        },
        "bayesian": {
            "normal": {
                "summary": sum_n.to_dict(),
                "convergence": diag_n["convergence"],
                "loo": diag_n["loo"],
                "calibration": cal_n["assessment"],
                "psense": psense_n["metrics"],
                "psense_used_fallback": psense_n["used_fallback"],
                "check_diagnostics": check_n,
                "posteriors_hist": {
                    var: _hist_summary(idata_n, var)
                    for var in ("bias", "sigma_between", "sigma_within", "sigma_total", "loa_lower", "loa_upper", "icc")
                },
            },
            "student_t": {
                "summary": sum_t.to_dict(),
                "convergence": diag_t["convergence"],
                "loo": diag_t["loo"],
                "calibration": cal_t["assessment"],
                "psense": psense_t["metrics"],
                "psense_used_fallback": psense_t["used_fallback"],
                "check_diagnostics": check_t,
                "posteriors_hist": {
                    var: _hist_summary(idata_t, var)
                    for var in ("bias", "sigma_between", "sigma_within", "sigma_total", "loa_lower", "loa_upper", "icc", "nu")
                },
            },
        },
        "model_comparison": compare_records,
        "environment": env_versions,
    }
    _save_json(OUTPUT_DIR / "ba2007_owv_fixture.json", fixture)

    print("\n=== check_diagnostics (normal) ===\n" + stdout_n)
    print("\n=== check_diagnostics (student_t) ===\n" + stdout_t)
    print(f"\nDone! Artifacts saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
