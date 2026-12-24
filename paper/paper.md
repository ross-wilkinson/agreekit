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

`agreekit` is a Python package for statistical agreement analysis in repeated-measures validation studies. It pairs classical variance-component Bland–Altman estimators and exact parametric limits of agreement (LoA) with subject-level cluster bootstrapping. The package also provides heteroscedastic variance-function modeling, non-inferiority study sizing, and ready-to-publish reporting scorecards. Optional extras add hierarchical Bayesian workflows (`agreekit[bayes]`) and interactive Plotly graphics (`agreekit[viz]`). Built as the open-source analysis engine for [Open Wearable Validation](https://openwearablevalidation.org), `agreekit` aligns pre-study sample-size planning with post-study evaluation on identical estimands.

# Statement of Need

Clinical and wearable validation studies routinely record multiple paired measurements from each participant. Treating those repeated rows as independent observations remains common in applied research. That error inflates effective sample size and produces anti-conservative confidence intervals. Classical solutions decompose variance into between- and within-subject components [@Bland2007] and compute exact parametric LoA intervals [@Carkeet2015] for Bland–Altman analysis [@Bland1986]. Even with those estimators, three practical gaps persist in physiological validation studies.

First, sample sizes are often small ($N = 8$ to $20$ subjects) and replicate counts unbalanced. Under those conditions, percentile subject-cluster bootstrapping severely undercovers variance components and LoA bounds. Missed intervals also concentrate on the optimistic outer tail, which overstates device agreement.

Second, wearable sensors suffer heavy-tailed dropout artifacts. A small fraction of large spikes inflates Gaussian within-subject standard deviation. That inflation widens normal-theory LoA bands while leaving predictive calibration poor.

Third, measurement spread often changes across signal magnitude. Constant-variance LoA bands become too wide in one operating range and too narrow in another [@Sadler2019]. In addition, plotting spread against the pair mean can create spurious proportional slope when device noise exceeds reference noise [@Sadler2019].

`agreekit` addresses all three gaps in one lightweight package with built-in runtime guardrails.

# Software Design and Capabilities

The core package (`pip install agreekit`) depends only on `numpy`, `scipy`, and `pandas`. Every public function accounts for subject clustering and warns when classical approximations fail. Specifically, `agreekit` warns when percentile cluster bootstrap runs below $N = 30$ subjects. It also warns when Normal LoAs run on heavy-tailed data ($n \ge 20$ and excess kurtosis $> 3.0$).

Core modules organize five analytical workflows.

- **Repeated-measures Bland–Altman.** Functions `variance_components`, `bland_altman`, `exact_loa_ci`, and `cluster_bootstrap` compute bias, variance components, exact non-central $t$ intervals, and subject-resampled intervals.
- **Heteroscedastic agreement.** Functions `fit_variance_function`, `breusch_pagan_test`, and `sadler_bland_altman` model magnitude-dependent spread across either the pair mean or reference axis [@Sadler2019].
- **Equivalence and study sizing.** Functions `tost`, `sample_size_paired_non_inferiority`, `bayesian_assurance`, and `predecessor_power_prior` link clustered non-inferiority testing with assurance-based power planning.
- **Non-parametric and scorecard reporting.** `paired_cliffs_delta` quantifies ordinal dominance, while `aggressor` tools (`aggressor_metrics`, `evaluate_aggressor`, `clopper_pearson_upper`) bound subgroup error rates. The `report` module (`agreement_table`, `launch_readiness_scorecard`, `methods_text`) formats reproducible study summaries.
- **Optional Bayesian and visual extras.** `agreekit[bayes]` lazy-imports PyMC [@AbrilPla2023], `nutpie`, and ArviZ for hierarchical Normal and Student-$t$ models. Users call `fit_bayesian_bland_altman`, `summarize_bayesian_ba`, and `plot_diagnostics` without MCMC overhead in standard workflows. Scale parameters use zero-avoiding `Gamma(2, 2/s)` priors, and Student-$t$ models support location-scale regression on magnitude. `agreekit[viz]` lazy-imports Plotly for `plot_bland_altman`, `plot_variance_components`, `plot_sadler_variance`, and `plot_aggressor_bounds`. `plot_bland_altman` overlays 2D `P50`/`P95` contours, wider-bound marginal kernel density estimates, and single-mode frequentist or Bayesian LoAs.

# Empirical Validation and Verification

A Monte Carlo simulation anchored to @Bland2007 ($\text{bias}=0.60$, $\sigma_\text{between}=0.90$, $\sigma_\text{within}=0.41$, $\text{ICC}=0.83$) tested unbalanced replicates ($m_i \sim \text{Uniform}\{2,\dots,7\}$). Across $R = 400$ datasets per $N \in \{8, 12, 20, 40\}$, ignoring clustering yielded `64.5%` bias coverage at $N = 8$ and `65.2%` at $N = 40$. Percentile cluster bootstrap covered `73.2%` on $\sigma_\text{between}$ and `76.0%–77.5%` on LoAs at $N = 8$. It covered `79.2%` on $\sigma_\text{total}$ at $N = 12$ and `88.8%` at $N = 40$. Most missed bootstrap intervals fell on the optimistic outer side. Hierarchical Bayes (`95%` equal-tailed intervals) reached `93.0%–95.5%` LoA coverage across $N = 12$ to $40$. At $N = 8$, it achieved `93.2%–93.8%` LoA coverage while staying `24%–28%` narrower than @Carkeet2015 exact bounds.

![Empirical 95% interval coverage and mean width across subject counts under unbalanced repeated measures.](../reports/case-study-1-small-n/coverage_plot.png)

Real-world behavior was evaluated on the public PhysioNet BIDMC dataset (`v1.0.0`, `53` ICU patients) [@Pimentel2017]. The evaluation analyzed `1,740` paired `PULSE − HR` rows sampled every `15` s alongside `25,361` 1-Hz rows. Photoplethysmogram dropouts created heavy tails with an excess kurtosis of `44.7`. A hierarchical Student-$t$ model beat the Normal model by $\Delta\text{ELPD}_\text{LOO} = +1,068.7 \pm 116.0$ [@Vehtari2017]. With a location-scale extension, it also cut `LOO-PIT max |ΔECDF|` by `4.8×` (`0.212` down to `0.044`). The learned tail index $\nu = 1.46$ (`94%` HDI `[1.32, 1.60]`) implies infinite theoretical variance, making predictive quantiles essential. Student-$t$ shrinkage also shielded subject-level bias estimates from extreme sensor dropouts. Disagreement spread decreased at higher heart rates ($P(b < 0) = 0.9968$). Breusch–Pagan tests confirmed that trend on both the pair mean ($\chi^2 = 857.0$) and ECG reference axes ($\chi^2 = 166.8$, $p = 3.61 \times 10^{-38}$).

![Out-of-sample PSIS-LOO model comparison and LOO-PIT calibration on the PhysioNet BIDMC dataset.](../reports/case-studies-2-3-bidmc/model_comparison.png)

Software correctness is verified by a core test suite (`220 passed, 3 skipped`) and `6` PyMC/ArviZ integration tests. Testing includes `120`-case randomized fuzzing across public APIs. It also cross-checks calculations against hand-coded ANOVA, `scipy.stats.beta.ppf`, OLS Breusch–Pagan regressions, and `300,000`-draw Monte Carlo assurance.

# References
