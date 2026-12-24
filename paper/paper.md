---
title: 'agreekit: Repeated-measures agreement analysis in Python with optional Bayesian workflows'
tags:
  - Python
  - agreement
  - Bland-Altman
  - repeated measures
  - hierarchical Bayesian
  - wearable validation
authors:
  - name: Ross D. Wilkinson
    orcid: 0000-0003-1439-7742
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 24 December 2026
bibliography: paper.bib
---

# Summary

`agreekit` is a Python package for statistical agreement analysis in repeated-measures validation studies. It combines variance-component Bland–Altman estimators and exact parametric limits of agreement (LoA) with subject-level cluster bootstrapping, heteroscedastic variance-function modeling, non-inferiority sample-size planning, and standardized summary tables. Optional extras provide hierarchical Bayesian models (`agreekit[bayes]`) and interactive Plotly diagnostics (`agreekit[viz]`). Built as the open-source analysis backend for [Open Wearable Validation](https://openwearablevalidation.org), the library keeps study-sizing calculations and post-hoc validation analyses on consistent estimands.

# Statement of Need

Clinical and wearable validation studies usually collect multiple paired readings per participant. Treating those repeated rows as independent observations inflates the apparent sample size and yields confidence intervals that are too narrow. Classical repeated-measures methods separate variance into between- and within-subject components [@Bland2007] and construct exact parametric LoA intervals [@Carkeet2015] for Bland–Altman plots [@Bland1986], yet three practical difficulties remain in physiological validation work.

Small cohorts ($N = 8$ to $20$ subjects) with unequal replicate counts cause percentile subject-cluster bootstrapping to undercover both variance components and LoA bounds. When these intervals miss, they almost always fall short of the true outer bound, which makes agreement look tighter than it really is.

Wearable sensors are also prone to heavy-tailed dropout artifacts. Even a handful of large spikes inflates the Gaussian within-subject standard deviation, stretching parametric LoA bands across routine operating ranges while leaving predictive calibration poor.

Measurement spread often varies with signal magnitude as well, so constant-variance LoA bands become too wide in one range and too narrow in another [@Sadler2019]. Choosing the horizontal axis requires similar care. Bland and Altman (1986) cautioned against plotting differences against a noisy reference because regression to the mean induces a spurious bias slope. When the reference has much lower error than the test device, however, plotting against the pair mean pulls the test device's noise onto the horizontal axis and can distort the apparent bias slope instead [@Sadler2019].

`agreekit` brings cluster-aware frequentist, variance-function, and hierarchical Bayesian estimators together in a dependency-light package that warns users when small sample sizes or heavy tails break standard assumptions.

# Software Design and Capabilities

Installing the core package (`pip install agreekit`) requires only `numpy`, `scipy`, and `pandas`. Every public estimator accounts for subject clustering and raises runtime warnings when classical defaults become unreliable, such as running percentile cluster bootstrapping below $N = 30$ subjects or applying Gaussian LoAs to heavy-tailed differences ($n \ge 20$ and excess kurtosis $> 3.0$).

Five modules organize the analytical workflow:

- **Repeated-measures Bland–Altman.** `variance_components`, `bland_altman`, `exact_loa_ci`, and `cluster_bootstrap` compute bias, variance components, exact non-central $t$ LoA intervals, and subject-resampled confidence intervals.
- **Heteroscedastic agreement.** `fit_variance_function`, `breusch_pagan_test`, and `sadler_bland_altman` model magnitude-dependent spread along either the pair mean or reference axis [@Sadler2019].
- **Equivalence and study sizing.** `tost`, `sample_size_paired_non_inferiority`, `bayesian_assurance`, and `predecessor_power_prior` pair clustered non-inferiority testing with assurance-based sample-size planning.
- **Non-parametric and scorecard reporting.** `paired_cliffs_delta` quantifies ordinal dominance, `aggressor_metrics`, `evaluate_aggressor`, and `clopper_pearson_upper` bound subgroup error rates, and `agreement_table`, `launch_readiness_scorecard`, and `methods_text` format reproducible study summaries.
- **Optional Bayesian and visual extras.** `agreekit[bayes]` lazy-imports PyMC [@AbrilPla2023], `nutpie`, and ArviZ for hierarchical Normal and Student-$t$ models (`fit_bayesian_bland_altman`, `summarize_bayesian_ba`, `plot_diagnostics`), keeping standard workflows free of MCMC overhead. Scale parameters use zero-avoiding `Gamma(2, 2/s)` priors, and Student-$t$ models support log-linear location-scale regression on magnitude. `agreekit[viz]` lazy-imports Plotly for `plot_bland_altman`, `plot_variance_components`, `plot_sadler_variance`, and `plot_aggressor_bounds`, overlaying 2D `P50`/`P95` density contours and marginal kernel density estimates onto frequentist or Bayesian LoAs.

# Empirical Validation and Verification

A Monte Carlo simulation parameterized from @Bland2007 ($\text{bias}=0.60$, $\sigma_\text{between}=0.90$, $\sigma_\text{within}=0.41$, $\text{ICC}=0.83$) evaluated unbalanced replicates ($m_i \sim \text{Uniform}\{2,\dots,7\}$) across $R = 400$ datasets at each $N \in \{8, 12, 20, 40\}$. Ignoring clustering dropped bias coverage to `64.5%` at $N = 8$ and `65.2%` at $N = 40$. Percentile cluster bootstrapping reached only `73.2%` coverage on $\sigma_\text{between}$ and `76.0%–77.5%` on LoAs at $N = 8$, `79.2%` on $\sigma_\text{total}$ at $N = 12$, and `88.8%` at $N = 40$, with missed intervals falling predominantly on the optimistic outer side. Under the hierarchical Normal model, `95%` equal-tailed intervals achieved `93.0%–95.5%` LoA coverage from $N = 12$ to $40$, and `93.2%–93.8%` at $N = 8$ while remaining `24%–28%` narrower than @Carkeet2015 exact bounds.

![Empirical 95% interval coverage and mean width across subject counts under unbalanced repeated measures.](../reports/case-study-1-small-n/coverage_plot.png)

To examine behavior under real sensor artifacts and non-constant spread, we evaluated `1,740` paired `PULSE − HR` rows sampled every `15` s (alongside `25,361` 1-Hz rows) across `53` ICU patients in the PhysioNet BIDMC dataset (`v1.0.0`) [@Pimentel2017]. Photoplethysmogram dropouts created heavy tails with an excess kurtosis of `44.7`. A hierarchical Student-$t$ model improved out-of-sample fit over the Normal model by $\Delta\text{ELPD}_\text{LOO} = +1,068.7 \pm 116.0$ [@Vehtari2017], and a location-scale extension cut `LOO-PIT max |ΔECDF|` by `4.8×` (from `0.212` down to `0.044`). Because the learned tail index ($\nu = 1.46$, `94%` HDI `[1.32, 1.60]`) implies infinite theoretical variance, predictive quantiles are needed instead of moment-based limits; Student-$t$ partial pooling also shielded subject-level bias estimates from extreme dropouts. Disagreement spread narrowed at higher heart rates ($P(b < 0) = 0.9968$), consistent with Breusch–Pagan tests on both the pair mean ($\chi^2 = 857.0$) and ECG reference axes ($\chi^2 = 166.8$, $p = 3.61 \times 10^{-38}$).

![Out-of-sample PSIS-LOO model comparison and LOO-PIT calibration on the PhysioNet BIDMC dataset.](../reports/case-studies-2-3-bidmc/model_comparison.png)

Package behavior is verified by `220` passing core unit tests (`3` skipped) and `6` PyMC/ArviZ integration tests, including `120`-case randomized API fuzzing and cross-checks against hand-coded ANOVA, `scipy.stats.beta.ppf`, ordinary least-squares Breusch–Pagan regressions, and `300,000`-draw Monte Carlo assurance simulations.

# References
