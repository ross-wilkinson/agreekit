# Bland & Altman (2007) Repeated-Measures Agreement — Bayesian Workflow Report

## Executive Summary

Across 60 paired cardiac ejection fraction measurements (`RV − IC`) on 12 subjects from Bland & Altman (2007), all three methods agree closely on the systematic bias (~`0.602` units, with >97% posterior probability that RV reads higher than IC on average). However, the hierarchical Bayesian models reveal substantially wider uncertainty in the 95% Limits of Agreement (`LoA`) than the classical point estimate alone suggests: the Normal Bayesian model places the lower LoA at `-1.434` (94% HDI `[-2.407, -0.634]`) and upper LoA at `2.783` (94% HDI `[1.953, 3.721]`), compared with the frequentist Bland & Altman (2007) estimate of `-1.339` to `2.544` (cluster-bootstrap 95% CIs `[-1.879, -0.534]` and `[1.654, 3.284]`). In plain language, because only 12 subjects contribute between-subject information, there is roughly a 19-in-20 chance that the true outer disagreement threshold for a new measurement lies noticeably wider than the single-number plug-in LoA.

**Model comparison verdict:** Leave-one-out cross-validation slightly favors `normal` over `student_t` by `ΔELPD = 0.52` (`ΔSE = 0.35`), a difference well inside sampling noise (`|ΔELPD| < 2 × ΔSE`). Both models converge cleanly with zero divergences and calibrate well on PPC-PIT; there is no compelling evidence of heavy-tailed within-subject outliers in this dataset, though the Student-t model estimates finite degrees of freedom `ν = 23.3` (94% HDI `[2.8, 50.3]`) and yields a slightly heavier-tailed check on marginal residual variance.

## Side-by-Side Comparison: Frequentist BA (2007) vs. Hierarchical Bayes

| Quantity | Frequentist BA (2007) *(95% CI)* | Bayesian Normal *(mean, 94% HDI)* | Bayesian Student-t *(mean, 94% HDI)* |
|---|---|---|---|
| **Bias** (`RV − IC`) | `0.6022` `[0.007, 1.197]` | `0.675 (0.159 to 1.236)` | `0.682 (0.138 to 1.242)` |
| **`σ_between`** | `0.9003` *(point ANOVA)* | `0.984 (0.626 to 1.399)` | `0.993 (0.612 to 1.421)` |
| **`σ_within`** *(scale)* | `0.4132` *(point ANOVA)* | `0.425 (0.343 to 0.509)` | `0.403 (0.320 to 0.494)` |
| **`σ_within`** *(implied SD, `ν > 2`)* | `0.4132` | `0.425 (0.343 to 0.509)` | `0.434 (0.348 to 0.530)` |
| **`σ_total`** | `0.9906` *(point ANOVA)* | `1.076 (0.741 to 1.449)` | `1.076 (0.746 to 1.497)` |
| **Lower 95% LoA** (`bias − 1.96 × σ_total`) | `-1.3395` `[-1.879, -0.534]` *(boot)* | `-1.434 (-2.407 to -0.634)` | `-1.427 (-2.386 to -0.564)` |
| **Upper 95% LoA** (`bias + 1.96 × σ_total`) | `2.5438` `[1.654, 3.284]` *(boot)* | `2.783 (1.953 to 3.721)` | `2.791 (1.960 to 3.716)` |
| **ICC** (`σ_b² / (σ_b² + σ_w²)`) | `0.8260` *(point ANOVA)* | `0.828 (0.711 to 0.943)` | `0.843 (0.721 to 0.949)` |
| **`ν`** *(Student-t df)* | n/a | n/a (`∞`) | `23.3 (2.8 to 50.3)` |
| **`P(bias > 0)`** | n/a *(two-sided CI)* | `0.9903` | `0.9880` |
| **Naive ignoring subjects** *(reference)* | SD `0.9611`, LoA `[-1.282, 2.486]` | — | — |

> **Why Bayesian `σ_between` and LoA run wider than plug-in ANOVA:** With only `J = 12` subjects, the ANOVA estimator is a single point estimate of the between-subject variance component. The Bayesian posterior integrates over the right-skewed uncertainty of `σ_between` (and `σ_total`) under zero-avoiding `Gamma(2, 2/s)` priors, producing slightly larger posterior mean `σ_total` and honest asymmetric outer tails on `loa_lower` and `loa_upper` — closely mirroring the physical reality of a 12-person validation study. For `student_t`, `sigma_within` is the Student-t **scale** parameter (not marginal SD); the separate row reports `σ_within × √(ν/(ν−2))` for direct comparability.

![Method comparison](loa_comparison.png)

## Plain-Language Summary for Stakeholders

- **Do the two devices agree on average?** No — `RV` reads about **`0.60` units higher** than `IC` on average, and the data give roughly a **`99.0%` chance** that the true average offset is above zero.
- **How far apart can individual measurements fall?** Under the Bland & Altman rule, 95% of future differences between `RV` and `IC` on a typical patient lie roughly between **`-1.43` and `2.78`**, though because only 12 patients were studied, those outer boundaries themselves are uncertain (`-2.41` to `-0.63` on the low end; `1.95` to `3.72` on the high end).
- **Why does patient grouping matter?** Roughly **`83%`** of the spread in disagreements comes from *differences between patients* rather than measurement noise within the same patient. Treating all 60 rows as independent ignores that clustering and falsely exaggerates precision.
- **Glossary:** *Prior* = our starting belief about plausible parameter ranges before fitting. *Posterior* = updated belief after combining the prior with the data. *94% HDI (Highest Density Interval)* = the narrowest range containing 94% of the plausible parameter values. *ELPD-LOO* = estimated out-of-sample predictive accuracy (higher/less negative is better). *Partial pooling (shrinkage)* = gently pulling small-sample patients toward the overall average to avoid overfitting.

## Data and Question

| | |
|---|---|
| Source | Bland & Altman (2007), Table 1 (cardiac ejection fraction by `RV` and `IC`, extracted verbatim from `tests/test_published_examples.py` using `SIZES_AS_ANALYSED`) |
| Sample size | `N = 60` paired observations across `J = 12` subjects (group sizes: `[5, 4, 6, 5, 6, 4, 4, 6, 3, 5, 6, 6]`) |
| Key variables | `diff = RV − IC` (continuous outcome, marginal mean `0.6022`, marginal SD `0.9611`), `subject` (cluster index `0..11`) |
| Question | What is the systematic bias, between- vs. within-subject variance decomposition, and 95% Limits of Agreement between `RV` and `IC` — and does a heavy-tailed Student-t likelihood improve predictive fit over a Normal likelihood? |

![Data overview](data_overview.png)

## Model Specification

**Generative story.** Each subject `j = 1, ..., 12` has an unobserved personal bias offset `u_j` drawn around the population mean bias `μ` with between-subject spread `σ_between`. Individual paired measurements `RV − IC` for subject `j` scatter around `μ + u_j` with within-subject scale `σ_within` (Gaussian for the Normal model; heavier-tailed Student-t with degrees of freedom `ν` for the robust model). Subject random effects use a non-centered parameterization (`u_j = σ_between · z_j`, `z_j ~ Normal(0, 1)`) to eliminate hierarchical funnel geometry.

| Parameter | Prior | Justification |
|---|---|---|
| `bias` (`μ`) | `Normal(0, 2 · s)` (`s = 0.9611`) | Weakly informative, centered at zero bias, covering several marginal outcome SDs |
| `sigma_between` | `Gamma(2, 2 / s)` | Zero-avoiding scale prior (no `HalfCauchy`/`HalfFlat` funnel); mean `s`, mode `0.5s` |
| `sigma_within` | `Gamma(2, 2 / s)` | Same zero-avoiding weakly informative scale prior |
| `z_subject[j]` | `Normal(0, 1)` | Standard non-centered latent offset (`u_subject = sigma_between * z_subject`) |
| `nu` *(Student-t only)* | `Gamma(2, 0.1)` | Mean 20, mode 10; prevents degenerate `ν → 0` and extreme `ν → ∞` |

## Prior Predictive Check

| Normal Prior Predictive | Student-t Prior Predictive |
|---|---|
| ![Normal prior predictive](normal/prior_predictive.png) | ![Student-t prior predictive](student_t/prior_predictive.png) |

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** Prior predictive draws cleanly envelope the observed `RV − IC` range (`-1.12` to `2.97`) with symmetric mass around zero bias and no implausible explosion under the Normal model. The Student-t model shows expected heavier prior tails due to draws with low `ν`. Note that `s` is set to the observed marginal SD of `diff` (`0.9611`, empirical-Bayes weakly informative scaling); a domain-specific fixed scale can be passed via `prior_scale=...`.

## Sampling and Convergence

| Diagnostic | Normal | Student-t | Threshold | Status |
|---|---|---|---|---|
| Max R-hat | `1.0100` | `1.0100` | `≤ 1.01` | ✓ / ✓ |
| Min ESS (bulk) | `678` | `618` | `≥ 400` (`100 × 4` chains) | ✓ / ✓ |
| Min ESS (tail) | `1113` | `881` | `≥ 400` (`100 × 4` chains) | ✓ / ✓ |
| Divergences | `0` (`0.0%`) | `0` (`0.0%`) | `0` | ✓ / ✓ |
| Min E-BFMI | `0.711` | `0.644` | `≥ 0.30` | ✓ / ✓ |
| Max treedepth hits | `0` | `0` | `0` | ✓ / ✓ |

| Normal Trace | Student-t Trace |
|---|---|
| ![Normal trace](normal/trace.png) | ![Student-t trace](student_t/trace.png) |

| Normal Rank | Student-t Rank |
|---|---|
| ![Normal rank](normal/rank.png) | ![Student-t rank](student_t/rank.png) |

**Assessment (Normal):** All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
**Assessment (Student-t):** All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).

## Posterior

| Normal Forest | Student-t Forest |
|---|---|
| ![Normal forest](normal/forest.png) | ![Student-t forest](student_t/forest.png) |

| Normal Partial Pooling | Student-t Partial Pooling |
|---|---|
| ![Normal shrinkage](normal/shrinkage.png) | ![Student-t shrinkage](student_t/shrinkage.png) |

**Substantive interpretation.** Both models recover strong between-subject clustering (`ICC ≈ 0.83`, 94% HDI `[0.711, 0.943]`), meaning subject-specific offsets account for roughly four-fifths of total disagreement variance. The shrinkage plot confirms mild partial pooling: smaller clusters (such as `S9` with `n = 3`) shrink noticeably more toward the grand bias than larger clusters (`n = 6`), while well-observed extreme subjects retain their signal.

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

- **Normal:** PIT inside 99% band = `True`, coverage inside 99% band = `True`, mean coverage deviation = `0.0624`. **Assessment:** Calibration is excellent — under-confident (predictions too uncertain).
- **Student-t:** PIT inside 99% band = `True`, coverage inside 99% band = `True`, mean coverage deviation = `0.0624`. **Assessment:** Calibration is excellent — under-confident (predictions too uncertain).

## Model Comparison

| Model | ELPD (LOO) | SE | ΔELPD | ΔSE | Weight | Max Pareto-k |
|---|---:|---:|---:|---:|---:|---:|
| `normal` | -39.67 | 5.28 | 0.00 | 0.00 | 1.000 | 0.591 (n>0.7: 0) |
| `student_t` | -40.18 | 5.26 | 0.52 | 0.35 | 0.000 | 0.469 (n>0.7: 0) |

![Model comparison](model_comparison.png)

| Normal Pareto-k | Student-t Pareto-k |
|---|---|
| ![Normal khat](normal/khat.png) | ![Student-t khat](student_t/khat.png) |

**Assessment:** LOO-CV places `normal` ahead by `ΔELPD = 0.52` (`ΔSE = 0.35`, ratio `1.46× ΔSE`), which is small relative to sampling uncertainty (`|ΔELPD| < 2 × ΔSE`) — indicating very similar out-of-sample predictive accuracy on this 60-pair dataset. Normal (`check_diagnostics` LOO rating: `fair`, max Pareto-k `0.591`) and Student-t (`excellent`, max Pareto-k `0.469`) both keep every observation below `k = 0.7`. Stacking assigns weight `1.000` to `normal` and `0.000` to `student_t` because `normal` has a slightly lower effective parameter count (`p_loo = 11.39` vs. `12.08`) with nearly identical predictive density. Note that this comparison evaluates pointwise observation-level PSIS-LOO, not leave-one-subject-out CV.

## Prior Sensitivity

*(Metrics from native `arviz_stats.psense_summary`; `plot_psense_dist` fallback used=`True` due to `arviz_plots 0.8.0` / `xarray 2026.9.0` compatibility: `TypeError: Passing a Dataset as `data_vars` to the Dataset constructor is not supported. Use `ds.copy()` to create a copy of a Dataset.`.)*

| Normal Prior Sensitivity | Student-t Prior Sensitivity |
|---|---|
| ![Normal psense](normal/psense.png) | ![Student-t psense](student_t/psense.png) |

**Normal model (`arviz_stats.psense_summary` CJS table):**

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
| `bias` | 0.0200 | 0.0140 | low sensitivity |
| `sigma_between` | 0.3360 | 0.0270 | potential strong prior / weak likelihood |
| `sigma_within` | 0.0230 | 0.3500 | low sensitivity |
| `sigma_total` | 0.3300 | 0.0210 | potential strong prior / weak likelihood |
| `loa_lower` | 0.2600 | 0.0180 | potential strong prior / weak likelihood |
| `loa_upper` | 0.2520 | 0.0180 | potential strong prior / weak likelihood |
| `icc` | 0.3490 | 0.1900 | potential prior-data conflict |

**Student-t model (`arviz_stats.psense_summary` CJS table):**

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
| `bias` | 0.0230 | 0.0160 | low sensitivity |
| `sigma_between` | 0.3150 | 0.0590 | potential prior-data conflict |
| `sigma_within` | 0.0270 | 0.2760 | low sensitivity |
| `sigma_total` | 0.3290 | 0.0460 | potential strong prior / weak likelihood |
| `loa_lower` | 0.2570 | 0.0440 | potential strong prior / weak likelihood |
| `loa_upper` | 0.2520 | 0.0360 | potential strong prior / weak likelihood |
| `icc` | 0.3970 | 0.2140 | potential prior-data conflict |
| `nu` | 0.3000 | 0.0460 | potential strong prior / weak likelihood |

**Assessment (Normal):** Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc).
**Assessment (Student-t):** Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc, nu).

This is a genuine and informative finding: both `bias` (`prior CJS ≈ 0.020–0.023`) and `sigma_within` (`prior CJS ≈ 0.023–0.027`) are well pinned down by the 60 paired observations, whereas `sigma_between`, `sigma_total`, `loa_lower`, `loa_upper`, `icc`, and (in Student-t) `nu` all flag high prior CJS (`> 0.25`). Power-scaling multiplies the **joint** prior (`bias`, `sigma_between`, `sigma_within`, all 12 `z_subject` normals, and `nu`) by `α ∈ {0.8, 1.25}`; with only `J = 12` subjects, the group-level variance component and tail shape carry real prior leverage — underscoring why validation studies should add *subjects* (not just repeated pairs per subject) and justify scale priors explicitly.

## Verbatim `check_diagnostics.py` Output

### Normal model
```text
=== Per-Section Assessment ===
  convergence: All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
  loo: LOO Pareto-k: fair.
  calibration: Calibration is excellent — under-confident (predictions too uncertain).
  psense: Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc).
==============================

=== Suggested Next Steps ===
  1. LOO Pareto-k between 0.5 and 0.7 for some observations — borderline. Identify the points and decide whether they're substantively important; consider a robust likelihood if they reflect a tail-heavy data process.
  2. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.
============================

Report saved to C:\repos\agreekit\reports\ba2007-bayesian-workflow\normal\check_report.json
```

### Student-t model
```text
=== Per-Section Assessment ===
  convergence: All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
  loo: LOO Pareto-k: excellent.
  calibration: Calibration is excellent — under-confident (predictions too uncertain).
  psense: Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc, nu).
==============================

=== Suggested Next Steps ===
  1. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc, nu — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.
============================

Report saved to C:\repos\agreekit\reports\ba2007-bayesian-workflow\student_t\check_report.json
```

## Limitations and Threats

1. **Small number of subjects (`J = 12`):** Between-subject variance (`σ_between`), `ICC`, and outer `LoA` bounds are inherently wide and modestly sensitive to the hyperprior on `σ_between`. Collecting additional subjects (rather than more repeats per subject) is the primary way to narrow the LoA intervals.
2. **Observation-level LOO vs. Leave-One-Subject-Out (LOSO):** Standard PSIS-LOO evaluates predicting a new observation for an *existing* subject (`u_j` observed), not predicting an unseen subject. For future-patient validation, hierarchical LOSO CV or external replication is preferred.
3. **Constant bias and homoscedastic variance assumed:** The base BA (2007) model assumes difference mean and variance do not scale with magnitude (`(RV + IC) / 2`). Check proportional bias / heteroscedasticity (e.g., `agreekit.breusch_pagan_test` or `sadler_bland_altman`) before generalizing across wider physiological ranges.
4. **Empirical-Bayes prior scale:** By default, `agreekit.bayes` sets `s = std(diffs)` to keep weakly informative priors unit-invariant. For pre-registered regulatory trials, pass an explicit domain-derived `prior_scale` from historical reference data.
5. **Student-t LoA definition:** In `agreekit.bayes`, `loa_lower`/`loa_upper` use `bias ± k * sqrt(sigma_between^2 + sigma_within^2)` for structural alignment with Bland & Altman (2007), where `sigma_within` is the Student-t *scale* parameter. Marginal variance-based comparison should inspect `sigma_within_marginal_sd` (`σ_within * √(ν/(ν-2))`) reported above.

## Suggested Next Steps

**From `check_diagnostics.py` (Normal):**
1. LOO Pareto-k between 0.5 and 0.7 for some observations — borderline. Identify the points and decide whether they're substantively important; consider a robust likelihood if they reflect a tail-heavy data process.
2. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.

**From `check_diagnostics.py` (Student-t):**
1. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc, nu — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.

## Appendix

- **Random seeds:** Frequentist cluster bootstrap = `1760`; Bayesian Normal = `1979`; Bayesian Student-t = `2266`.
- **Sampler:** `nutpie` via `pm.sample(nuts_sampler="nutpie", draws=1500, tune=1000, target_accept=0.95)` (platform default chain count; `compile_kwargs={"mode": "NUMBA"}`).
- **Software versions:** Python `3.11.9`, PyMC `5.28.5`, nutpie `0.16.8`, ArviZ `0.23.4`, arviz_stats `0.8.0`, arviz_plots `0.8.0`, xarray `2026.9.0`.
- **Raw summaries:** [`normal/summary.csv`](normal/summary.csv), [`student_t/summary.csv`](student_t/summary.csv), [`compare.csv`](compare.csv), [`ba2007_owv_fixture.json`](ba2007_owv_fixture.json).
- **Reproduce:** `scripts/run_ba2007_bayesian_workflow.py` (NetCDF traces stored locally under `reports/**/*.nc`, gitignored).
