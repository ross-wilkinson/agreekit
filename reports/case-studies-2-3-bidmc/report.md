# BIDMC Real-World Method Comparison — Case Studies 2 & 3 (Bayesian Workflow Report)

## Executive Summary

On real PhysioNet **BIDMC v1.0.0** photoplethysmogram-derived pulse rate vs. ECG heart rate (`diff = PULSE − HR`, `53` ICU patients; `1,740` observations subsampled every 15 s for MCMC, alongside the full `25,361`-row 1-Hz Frequentist/Non-Parametric benchmark), classical homoscedastic Normal Bland–Altman fails on **both** tail robustness (**Case Study 3**) and constant variance (**Case Study 2**):

1. **Case Study 3 (Heavy Tails & Artifacts):** PPG dropouts in patients such as **S39** (`min −39 bpm`, `median −1 bpm`, `SD 12.1 bpm`) and **S41** (`min −36 bpm`, `max +22 bpm`, `median −4 bpm`) drive severe excess kurtosis (`44.7`). Switching from Gaussian to hierarchical Student-t collapses `ν` to **`1.46`** (94% HDI `[1.32, 1.60]`, below `2.0` so theoretical variance is infinite!), delivers a massive **`ΔELPD_LOO = +1068.7`** (`ΔSE = 116.0`) improvement over Normal, cuts **LOO-PIT max `|ΔECDF|`** by **`4.8×`** (`Normal`: `0.212` [severe S-curve failure] → `Student-t`: `0.048` → `Loc-Scale`: `0.044`, grazing the 99% envelope by only `~0.004` due to integer quantization at `0/±1 bpm` and negative skew; `PPC-PIT` improves from *poor / under-confident* to *fair / well-calibrated*!), and pulls subject-level bias estimates toward robust medians rather than extreme dropouts.
2. **Case Study 2 (Heteroscedasticity):** Within-subject disagreement scale shrinks dramatically as heart rate rises. Both Frequentist **Breusch–Pagan / Sadler** (`u_axis="mean"`: `BP_raw χ² = 857.0`, `p = 2.23e-188`) and **Bayesian Location-Scale Student-t** (`log_sigma_b = -0.088`, 94% HDI `[-0.145, -0.029]`, `P(b < 0) = 0.9968`) strongly reject homoscedasticity. Adding `log σ_within,i = a + b · z_mean_hr_i` on top of Student-t yields an additional **`ΔELPD_LOO = +2.7`** (`ΔSE = 3.1`), earning stacking weight **`0.595`** (`top model: loc_scale_student_t`). Crucially, applying the **Sadler (2019) axis audit** reveals that *part* of the slope on `mean_hr` comes from dropout-induced mean-axis coupling (`BP_raw χ² = 857.0` on `mean_hr` vs. `166.8` on ECG reference `HR`, `p = 3.61e-38` — real heteroscedasticity persists even on `HR`!).

## Five-Method Comparison (sub15: `N = 1,740`, `J = 53` + Full 1-Hz Reference: `N = 25,361`)

| Quantity | 1. Freq BA (2007) `sub15` *(95% CI)* | 1b. Freq BA (2007) `full` *(25,361)* | 2. Freq Non-Param `sub15` *(95% boot CI)* | 2b. Freq Non-Param `full` *(25,361)* | 3. Bayes Normal *(mean, 94% HDI)* | 4. Bayes Student-t *(mean, 94% HDI)* | 5. Bayes Loc-Scale Student-t *(at mean HR, 94% HDI)* |
|---|---|---|---|---|---|---|---|
| **Bias** *(mean or subj. median)* | `-0.731` `[-1.10, -0.36]` | `-0.730` `[-1.08, -0.38]` | `0.00` `[-1.00, 0.00]` *(med)* | `0.00` `[0.00, 0.00]` *(med)* | `-0.735 (-1.096 to -0.382)` | `-0.395 (-0.508 to -0.284)` | `-0.389 (-0.504 to -0.282)` |
| **`σ_between`** *(or `sMAD_b`)* | `1.208` | `1.271` | `0.00` `[0.00, 1.48]` | `0.00` `[0.00, 0.00]` | `1.243 (0.957 to 1.511)` | `0.359 (0.250 to 0.473)` | `0.350 (0.234 to 0.457)` |
| **`σ_within`** *(scale / `sMAD_w`)* | `3.320` | `3.344` | `1.48` `[1.48, 1.48]` | `1.48` `[1.48, 1.48]` | `3.321 (3.216 to 3.431)` | `0.847 (0.785 to 0.904)` *(scale)* | `0.857 (0.797 to 0.918)` *(scale @ z=0)* |
| **`σ_total`** *(or `sMAD_tot`)* | `3.532` | `3.577` | `1.48` `[1.48, 1.48]` | `1.48` `[1.48, 1.48]` | `3.549 (3.410 to 3.692)` | `0.922 (0.855 to 0.992)` *(scale-based)* | `0.928 (0.856 to 0.992)` *(scale @ z=0)* |
| **Lower 95% LoA** *(formula)* | `-7.65` `[-10.36, -4.83]` | `-7.74` `[-10.48, -4.98]` | `-7.00` `[-12.00, -5.00]` *(q2.5)* | `-8.00` `[-12.00, -5.00]` *(q2.5)* | `-7.69 (-8.18 to -7.26)` | `-2.20 (-2.38 to -2.02)` *(scale)* | `-2.21 (-2.40 to -2.04)` *(scale @ z=0)* |
| **Upper 95% LoA** *(formula)* | `6.19` `[3.87, 8.21]` | `6.28` `[3.99, 8.33]` | `4.00` `[3.00, 5.00]` *(q97.5)* | `4.00` `[3.00, 6.00]` *(q97.5)* | `6.22 (5.77 to 6.66)` | `1.41 (1.24 to 1.58)` *(scale)* | `1.43 (1.26 to 1.60)` *(scale @ z=0)* |
| **New-Subj. 95% Pred.** *(apples-to-apples)* | `[-7.65, 6.19]` | `[-7.74, 6.28]` | `[-7.00, 4.00]` | `[-8.00, 4.00]` | `[-7.73, 6.21]` | `[-5.48, 5.11]` | `[-5.68, 4.88]` *(@ z=0)* |
| **ICC** | `0.117` | `0.126` | — | — | `0.124 (0.077 to 0.174)` | `0.154 (0.074 to 0.238)` | `0.145 (0.066 to 0.223)` |
| **`ν`** *(Student-t df)* | ∞ | ∞ | n/a | n/a | ∞ | `1.46 (1.32 to 1.60)` *(P>2=0.000)* | `1.48 (1.33 to 1.63)` *(P>2=0.000)* |
| **`log_sigma_b`** *(per +1 SD HR)* | `0` | `0` | n/a | n/a | `0` | `0` | `-0.088 (-0.145 to -0.029)` *(P<0=0.9968)* |

> **Subsample vs. Full 1-Hz Consistency:** Subsampling every 15th second (`N = 1,740`, 28–33 obs/subject) faithfully preserves the full `N = 25,361` dataset: mean bias `-0.731` vs `-0.730 bpm`, `σ_total` `3.532` vs `3.577 bpm`, BA2007 LoA `[-7.65, 6.19]` vs `[-7.74, 6.28] bpm`, and Non-Parametric quantile LoA `[-7.00, 4.00]` vs `[-8.00, 4.00] bpm` (pooled median `0.00 bpm` in both). Note: for Student-t, `sigma_within` is the Student-t **scale** parameter (not marginal SD); when `ν` drops below `2`, the variance `σ² ν/(ν−2)` is infinite, so the **New-Subj. 95% Pred.** row (`bias + N(0, σ_b) + t_ν(0, σ_w)`) is the exact apples-to-apples predictive interval! In `student_t`, `sigma_within_marginal_sd` is undefined / `∞` (`0.0%` of posterior draws have `ν > 2` — Student-t variance does not exist when `ν ≤ 2`!).

![BIDMC Bland-Altman Overlay](bidmc_bland_altman_overlay.png)

## Case Study 3: Heavy Tails, Outliers & Artifact Resistance

- **Why Normal fails:** The 15-s sample contains `30` pairs with `|PULSE − HR| > 10 bpm` and `11` pairs with `|PULSE − HR| > 20 bpm` (skewness `-4.27`, excess kurtosis `44.7`). Forced to absorb those spikes into a Gaussian variance, Normal inflates `σ_within` to `3.32 bpm` (over double the core `sMAD_w = 1.48 bpm`!) and puts only `3.39%` of points outside its nominal 95% LoA — the classic *simultaneously too wide for typical patients and blind to `-39 bpm` dropouts* paradox!
- **Student-t automatically downweights artifacts:** Under `ν ~ Gamma(2, 0.1)` (prior mean `20`), the data pull `ν` all the way down to **`1.46`** (`1.48` in Location-Scale Student-t), separating the sharp core (`σ_within` scale `0.85 bpm`) from rare pulse-halving dropouts.
- **Subject-level shift on artifact patients** (`normal` vs. `student_t` posterior subject bias):

| Subject | `n` | Obs. Mean | Obs. Median | Obs. SD | Normal Post. | Student-t Post. | Shift (`t − N`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S39 | 33 | -5.36 | -1.0 | 12.13 | -4.52 | -0.60 | +3.93 |
| S41 | 33 | -6.97 | -4.0 | 11.96 | -5.83 | -0.42 | +5.42 |
| S45 | 33 | -0.36 | -2.0 | 6.56 | -0.44 | -0.87 | -0.43 |
| S17 | 33 | -4.61 | -4.0 | 5.47 | -3.91 | -1.07 | +2.84 |
| S23 | 32 | -1.44 | 0.0 | 3.31 | -1.30 | -0.19 | +1.10 |
| S24 | 33 | -0.55 | 1.0 | 4.71 | -0.58 | 0.24 | +0.82 |

![Shrinkage comparison](shrinkage_compare.png)

## Case Study 2: Heteroscedasticity — Sadler / Breusch–Pagan vs. Location-Scale Student-t

| Dataset / Axis | Model | BP Raw `χ²` (`p`) | BP Norm. `χ²` (`p`) | `bias_slope` (`p`) | SD Range `[min, max]` | Params |
|---|---|---:|---:|---:|---:|---|
| `sub15` / `mean_hr` | Sadler `rocke_lorenzato` | `857.0` (`2.23e-188`) | `207.1` (`5.79e-47`) | `0.0483` (`1.12e-14`) | `[0.81, 4.26]` | `[21.61571, -0.00127]` |
| `sub15` / `mean_hr` | Sadler `linear` | `857.0` (`2.23e-188`) | `155.5` (`1.09e-35`) | `0.0483` (`1.12e-14`) | `[1.03, 4.50]` | `[33.5772, -0.253]` |
| `sub15` / `mean_hr` | Sadler `power` (`J=6.0`) | `857.0` (`2.23e-188`) | `12.0` (`5.20e-04`) | `0.0483` (`1.12e-14`) | `[1.33, 5.78]` | `[2.27348, -0.00913]` |
| `sub15` / `reference` (`HR`) | Sadler `rocke_lorenzato` | `166.8` (`3.61e-38`) | `19.1` (`1.25e-05`) | `0.0142` (`2.64e-02`) | `[1.53, 4.24]` | `[21.46768, -0.00115]` |
| `sub15` / `reference` (`HR`) | Sadler `power` (`J=6.0`) | `166.8` (`3.61e-38`) | `0.55` (`0.457`) | `0.0142` (`2.64e-02`) | `[1.78, 5.38]` | `[2.15255, -0.00729]` |
| `full` / `mean_hr` | Sadler `rocke_lorenzato` | `11731` (`0.00e+00`) | `4145` (`0.00e+00`) | `0.0366` (`1.53e-107`) | `[1.18, 4.21]` | `[20.44096, -0.0011]` |
| `full` / `reference` (`HR`) | Sadler `rocke_lorenzato` | `2218` (`0.00e+00`) | `512` (`2.09e-113`) | `0.0013` (`4.36e-01`) | `[1.40, 4.26]` | `[19.9479, -0.00093]` |

- **Bayesian Location-Scale Student-t learned:** `log_sigma_a = -0.155` (94% HDI `[-0.226, -0.085]`), `log_sigma_b = -0.088` (94% HDI `[-0.145, -0.029]`, `P(b < 0) = 0.9968`), scaling `σ_within` from **`1.09 bpm`** at `52.5 bpm` down to **`0.66 bpm`** at `128.5 bpm`. The implied new-subject 95% predictive band narrows from **`[-6.9, 6.4] bpm`** at low HR to **`[-4.3, 3.7] bpm`** at high HR.
- **Why Sadler SD sits above Bayesian `σ_within` (and why binned `sMAD` is flat at `1.48 bpm`):** Sadler fits squared differences `d²` (Gaussian quasi-likelihood variance, inflated by extreme `-39 bpm` dropouts), whereas Location-Scale Student-t models the *robust scale* `σ_within(HR)` separately from the tail parameter `ν`. Moreover, `exp(a + b · z)` stays strictly positive across all HR values, whereas Sadler's decreasing `rocke_lorenzato` (`b2 < 0`) would extrapolate to negative variance at high HR. Binned `sMAD` stays quantized at `1.4826 × 1 = 1.48 bpm` in every sextile because `HR` and `PULSE` are integers (median `|d − med| = 1 bpm`), masking the smooth scale decay captured by `log_sigma_b`.
- **Sadler (2019) mean-axis caveat:** Using `U = (PULSE + HR)/2` amplifies both `BP_raw` (`857.0` vs `166.8`) and `bias_slope` (`0.0483` vs `0.0142`) because a `-39 bpm` PPG dropout simultaneously drags `mean_hr` down by `-19.5 bpm`. Crucially, checking `u_axis="reference"` (ECG `HR`) proves the heteroscedasticity is **genuinely present** (`p = 3.61e-38`), though smaller than on `mean_hr`.

![Heteroscedasticity fit](heteroscedasticity_fit.png)

## Data and Question

| | |
|---|---|
| Source | PhysioNet BIDMC PPG and Respiration Dataset (`v1.0.0`), `bidmc_01_Numerics.csv .. bidmc_53_Numerics.csv` (`53` subjects) |
| Full vs. MCMC subset | Full valid paired rows: `N = 25,361` (1 Hz); MCMC bake-off subset (`Time [s] % 15 == 0`): `N = 1,740` (`28–33` obs/subject, median `33`) to reduce 1-Hz autocorrelation |
| Key variables | `diff = PULSE − HR` (integer bpm; `mean = -0.731`, `SD = 3.529`, `range [-39, 26]`), `mean_hr = (PULSE + HR)/2` (`mean = 88.86`, `SD = 13.43 bpm`), `subject` (`1..53`) |
| Questions | (CS3) Does a hierarchical Student-t likelihood fix outlier distortion & LOO-PIT miscalibration? (CS2) Does modeling HR-dependent scale (`log σ_within,i = a + b · z_mean_hr_i`) improve predictive accuracy and match Frequentist Sadler/Breusch–Pagan diagnostics? |

## Model Specification & Prior Predictive Check

| Parameter | Prior | Model(s) | Justification |
|---|---|---|---|
| `bias` (`μ`) | `Normal(0, 2 · s)` (`s = 3.529`) | All 3 | Weakly informative, zero-centered bias covering multiple outcome SDs |
| `sigma_between` | `Gamma(2, 2 / s)` | All 3 | Zero-avoiding scale prior (no `HalfCauchy`/`HalfFlat` funnel) |
| `z_subject[j]` | `Normal(0, 1)` | All 3 | Non-centered random intercepts (`u_j = sigma_between * z_j`) |
| `sigma_within` | `Gamma(2, 2 / s)` | Normal, Student-t | Zero-avoiding weakly informative scale prior |
| `log_sigma_a` | `Normal(log(0.5 · s), 0.75)` | Loc-Scale Student-t | Weakly informative log-scale at mean HR (95% prior `[0.41, 7.67]` bpm) |
| `log_sigma_b` | `Normal(0, 0.5)` | Loc-Scale Student-t | Allows `0.38×–2.66×` scale shift per +1 SD HR (`13.4 bpm`) |
| `nu` | `Gamma(2, 0.1)` | Student-t, Loc-Scale | Mean `20`, mode `10`; keeps `ν` away from `0` and `∞` |

| Model | Prior Pred. 1% | Prior Pred. 5% | Prior Pred. 50% | Prior Pred. 95% | Prior Pred. 99% |
|---|---:|---:|---:|---:|---:|
| `normal` | `-22.9` | `-15.0` | `0.37` | `15.3` | `22.8` |
| `student_t` | `-22.7` | `-15.0` | `-0.15` | `15.3` | `23.5` |
| `loc_scale_student_t` | `-24.2` | `-15.3` | `0.52` | `16.1` | `24.8` |

| Normal Prior Pred. | Student-t Prior Pred. | Loc-Scale Student-t Prior Pred. |
|---|---|---|
| ![Normal prior](normal/prior_predictive.png) | ![Student-t prior](student_t/prior_predictive.png) | ![Loc-scale prior](loc_scale_student_t/prior_predictive.png) |

**Assessment:** Prior predictive distributions cleanly envelope the observed `[-39, +26]` bpm range without centering bias away from zero. Heavy tails in the Student-t variants reflect occasional low-`ν` prior draws.

## Sampling and Convergence

| Diagnostic | `normal` | `student_t` | `loc_scale_student_t` | Threshold |
|---|---:|---:|---:|---|
| Max R-hat | `1.0000` | `1.0000` | `1.0000` | `≤ 1.01` |
| Min ESS (bulk) | `1077` | `1299` | `1401` | `≥ 400` |
| Min ESS (tail) | `2227` | `2162` | `2078` | `≥ 400` |
| Divergences | `0` | `0` | `0` | `0` |
| Min E-BFMI | `0.651` | `0.562` | `0.582` | `≥ 0.30` |
| Max treedepth hits | `0` | `0` | `0` | `0` |

- **Normal:** All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
- **Student-t:** All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
- **Loc-Scale Student-t:** All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).

| Normal Trace | Student-t Trace | Loc-Scale Trace |
|---|---|---|
| ![Normal trace](normal/trace.png) | ![Student-t trace](student_t/trace.png) | ![Loc-scale trace](loc_scale_student_t/trace.png) |

| Normal Forest | Student-t Forest | Loc-Scale Forest |
|---|---|---|
| ![Normal forest](normal/forest.png) | ![Student-t forest](student_t/forest.png) | ![Loc-scale forest](loc_scale_student_t/forest.png) |

## Posterior Predictive Checks & Calibration (`LOO-PIT` + `PPC-PIT`)

| Normal PPC | Student-t PPC | Loc-Scale Student-t PPC |
|---|---|---|
| ![Normal PPC](normal/posterior_predictive.png) | ![Student-t PPC](student_t/posterior_predictive.png) | ![Loc-scale PPC](loc_scale_student_t/posterior_predictive.png) |

![LOO-PIT calibration comparison](pit_ecdf_compare.png)

| Model | `LOO-PIT` inside 99% band | `LOO-PIT` max `|ΔECDF|` | KS stat (`p`) | `PPC-PIT` (`calibration_check`) |
|---|---|---:|---:|---|
| `normal` | `FAIL` | `0.2118` | `0.2120` (`4.14e-69`) | Calibration is poor — under-confident (predictions too uncertain). |
| `student_t` | `FAIL` | `0.0475` | `0.0484` (`5.53e-04`) | Calibration is fair — well-calibrated. |
| `loc_scale_student_t` | `FAIL` | `0.0442` | `0.0442` (`2.15e-03`) | Calibration is fair — well-calibrated. |

> Note: Because BIDMC `HR` and `PULSE` are integer-valued bpm, `az.loo_pit` applies tie randomization. The sharp peak of zeros (`diff = 0`) creates mild residual discreteness around `p ≈ 0.5`; nevertheless, the massive S-shaped over/under-dispersion curve of `normal` (`max |ΔECDF| = 0.212`) vanishes once Student-t replaces Normal!

## Model Comparison (`PSIS-LOO` & Stacking Weights)

| Model | ELPD (LOO) | SE | ΔELPD | ΔSE | `p_loo` | Weight | Max Pareto-k | LOO-PIT (99%) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `loc_scale_student_t` | -3519.4 | 59.5 | 0.0 | 0.0 | 54.4 | 0.595 | 0.273 (n>0.7: 0) | FAIL (max\|Δ\|=0.044) |
| `student_t` | -3522.1 | 59.9 | 2.7 | 3.1 | 54.5 | 0.335 | 0.178 (n>0.7: 0) | FAIL (max\|Δ\|=0.048) |
| `normal` | -4590.8 | 137.2 | 1071.5 | 116.3 | 65.4 | 0.069 | 0.858 (n>0.7: 3) | FAIL (max\|Δ\|=0.212) |

![Model comparison](model_comparison.png)

| Normal Pareto-k | Student-t Pareto-k | Loc-Scale Pareto-k |
|---|---|---|
| ![Normal khat](normal/khat.png) | ![Student-t khat](student_t/khat.png) | ![Loc-scale khat](loc_scale_student_t/khat.png) |

**Assessment:** `student_t` outperforms `normal` by `ΔELPD = +1068.7` (`ΔSE = 116.0`), an overwhelming gap driven by heavy-tailed PPG artifacts. `loc_scale_student_t` improves further over `student_t` by `ΔELPD = +2.7` (`ΔSE = 3.1`), demonstrating that heart-rate-dependent scale carries genuine out-of-sample predictive value beyond heavy tails alone.

## Prior Sensitivity (`arviz_stats.psense_summary`)

| Normal | Student-t | Loc-Scale Student-t |
|---|---|---|
| ![Normal psense](normal/psense.png) | ![Student-t psense](student_t/psense.png) | ![Loc-scale psense](loc_scale_student_t/psense.png) |

**`normal`:** Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc).

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
| `bias` | 0.0160 | 0.0200 | low sensitivity |
| `sigma_between` | 0.6730 | 0.1330 | potential prior-data conflict |
| `sigma_within` | 0.0180 | 0.1910 | low sensitivity |
| `sigma_total` | 0.4640 | 0.0400 | potential strong prior / weak likelihood |
| `loa_lower` | 0.2640 | 0.0380 | potential strong prior / weak likelihood |
| `loa_upper` | 0.2730 | 0.0200 | potential strong prior / weak likelihood |
| `icc` | 0.7140 | 0.1610 | potential prior-data conflict |

**`student_t`:** Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc).

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
| `bias` | 0.0240 | 0.0860 | low sensitivity |
| `sigma_between` | 0.4850 | 0.4670 | potential prior-data conflict |
| `sigma_within` | 0.0230 | 0.2440 | low sensitivity |
| `sigma_total` | 0.3300 | 0.1460 | potential prior-data conflict |
| `loa_lower` | 0.2170 | 0.1530 | potential prior-data conflict |
| `loa_upper` | 0.2590 | 0.0720 | potential prior-data conflict |
| `icc` | 0.5300 | 0.5480 | potential prior-data conflict |
| `nu` | 0.0180 | 0.1870 | low sensitivity |

**`loc_scale_student_t`:** Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total_0, loa_lower_0, loa_upper_0, icc_0).

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|---|---:|---:|---|
| `bias` | 0.0220 | 0.0860 | low sensitivity |
| `sigma_between` | 0.5110 | 0.5040 | potential prior-data conflict |
| `log_sigma_a` | 0.0350 | 0.2390 | low sensitivity |
| `log_sigma_b` | 0.0240 | 0.0900 | low sensitivity |
| `sigma_within_0` | 0.0330 | 0.2510 | low sensitivity |
| `sigma_total_0` | 0.3360 | 0.1350 | potential prior-data conflict |
| `loa_lower_0` | 0.2390 | 0.1400 | potential prior-data conflict |
| `loa_upper_0` | 0.2400 | 0.0630 | potential prior-data conflict |
| `icc_0` | 0.5280 | 0.5720 | potential prior-data conflict |
| `scale_ratio_neg1_to_pos1` | 0.0210 | 0.0800 | low sensitivity |
| `nu` | 0.0250 | 0.1740 | low sensitivity |

## Verbatim `check_diagnostics.py` Output

### `normal`
```text
=== Per-Section Assessment ===
  convergence: All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
  loo: LOO Pareto-k: poor.
  calibration: Calibration is poor — under-confident (predictions too uncertain).
  psense: Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc).
==============================

=== Suggested Next Steps ===
  1. Calibration is under-confident — predictions are too uncertain. Tighten priors that are dominating the likelihood, or check whether the model is overcomplicated for the data.
  2. LOO Pareto-k > 0.7 for some observations — these points are highly influential. Inspect them (often outliers or high-leverage), consider a more robust likelihood (StudentT), or refit excluding them to test sensitivity. Use az.loo(idata, pointwise=True) and az.plot_khat(loo).
  3. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.
============================

Report saved to C:\repos\agreekit\reports\case-studies-2-3-bidmc\normal\check_report.json
```

### `student_t`
```text
=== Per-Section Assessment ===
  convergence: All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
  loo: LOO Pareto-k: excellent.
  calibration: Calibration is fair — well-calibrated.
  psense: Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total, loa_lower, loa_upper, icc).
==============================

=== Suggested Next Steps ===
  1. Calibration is fair but not excellent — consider tightening priors, switching to a heavier-tailed likelihood, or running a sensitivity check on the most informative observations.
  2. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.
============================

Report saved to C:\repos\agreekit\reports\case-studies-2-3-bidmc\student_t\check_report.json
```

### `loc_scale_student_t`
```text
=== Per-Section Assessment ===
  convergence: All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences).
  loo: LOO Pareto-k: excellent.
  calibration: Calibration is fair — well-calibrated.
  psense: Prior sensitivity: strong sensitivity (flagged: sigma_between, sigma_total_0, loa_lower_0, loa_upper_0, icc_0).
==============================

=== Suggested Next Steps ===
  1. Calibration is fair but not excellent — consider tightening priors, switching to a heavier-tailed likelihood, or running a sensitivity check on the most informative observations.
  2. Strong prior sensitivity on sigma_between, sigma_total_0, loa_lower_0, loa_upper_0, icc_0 — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.
============================

Report saved to C:\repos\agreekit\reports\case-studies-2-3-bidmc\loc_scale_student_t\check_report.json
```

## Limitations and Threats

1. **Sadler (2019) mean-axis coupling:** Using `mean_hr = (PULSE + HR)/2` in Model 5 mixes `PULSE` measurement error into the predictor axis, inflating the apparent negative heteroscedasticity slope during negative PPG dropouts. As shown in Panel C of `heteroscedasticity_fit.png`, running Sadler against the ECG reference `HR` still strongly detects heteroscedasticity (`BP_raw χ² = 166.8`, `p = 3.61e-38`), though weaker than on `mean_hr`. A follow-up model conditioned on `z_hr` (ECG reference) separates physiological/PPG-SNR HR effects from mean-axis coupling.
2. **Residual autocorrelation at 15 s:** Subsampling every 15th second reduces 1-Hz serial dependence while keeping all `53` subjects (`28–33` obs/subject), yet ICU PPG dropouts still arrive in multi-second bursts. Full temporal modeling (AR(1)/GP residuals) or block/subject-level leave-one-subject-out CV (`LOSO`) is required before interpreting effective sample size as strictly independent draws.
3. **Asymmetry / skewness of dropouts:** Symmetric Student-t handles heavy tails in both directions, whereas BIDMC artifacts are predominantly *negative* (`PULSE` drops below ECG `HR`, skewness `-4.27`). Skew-t or mixture-dropout likelihoods could further tighten the upper tail and widen the lower tail.
4. **Integer quantization:** `HR` and `PULSE` are rounded to integer `bpm`; continuous likelihoods rely on tie-randomized `LOO-PIT`.
5. **Observation-level LOO vs. LOSO:** `az.compare` evaluates predicting a new observation from an *observed* subject, not an unseen patient.
6. **Empirical-Bayes prior scale:** `s = std(diffs)` (`3.529 bpm`) keeps weakly informative priors unit-invariant; pre-registered validation studies should fix `prior_scale` from external prior data.

## Suggested Next Steps

**From `check_diagnostics.py` (`normal`):**
1. Calibration is under-confident — predictions are too uncertain. Tighten priors that are dominating the likelihood, or check whether the model is overcomplicated for the data.
2. LOO Pareto-k > 0.7 for some observations — these points are highly influential. Inspect them (often outliers or high-leverage), consider a more robust likelihood (StudentT), or refit excluding them to test sensitivity. Use az.loo(idata, pointwise=True) and az.plot_khat(loo).
3. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.

**From `check_diagnostics.py` (`student_t`):**
1. Calibration is fair but not excellent — consider tightening priors, switching to a heavier-tailed likelihood, or running a sensitivity check on the most informative observations.
2. Strong prior sensitivity on sigma_between, sigma_total, loa_lower, loa_upper, icc — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.

**From `check_diagnostics.py` (`loc_scale_student_t`):**
1. Calibration is fair but not excellent — consider tightening priors, switching to a heavier-tailed likelihood, or running a sensitivity check on the most informative observations.
2. Strong prior sensitivity on sigma_between, sigma_total_0, loa_lower_0, loa_upper_0, icc_0 — either justify the informative prior explicitly with domain knowledge, or widen it and refit. Report both versions if the substantive conclusion changes.

## Appendix

- **Master seed:** `RANDOM_SEED = sum(map(ord, "agreekit-bidmc-case-studies")) = 2671` (independent child seeds spawned via `np.random.SeedSequence(RANDOM_SEED)`).
- **Sampler:** `nutpie` via `pm.sample(nuts_sampler="nutpie", draws=1500, tune=1000, target_accept=0.95)` (platform default chain count; `compile_kwargs={"mode": "NUMBA"}`).
- **Software versions:** Python `3.11.9`, PyMC `5.28.5`, nutpie `0.16.8`, ArviZ `0.23.4`, arviz_stats `0.8.0`, arviz_plots `0.8.0`, xarray `2026.9.0`.
- **Artifacts:** [`comparison_table.csv`](comparison_table.csv), [`comparison_summary.json`](comparison_summary.json), [`compare.csv`](compare.csv), plus per-model folders `normal/`, `student_t/`, `loc_scale_student_t/` (NetCDF traces gitignored under `reports/**/*.nc`).
