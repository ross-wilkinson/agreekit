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

`agreekit` is a Python library for agreement analysis in repeated-measures validation studies. The core package (`numpy`, `scipy`, and `pandas`) covers variance-component Bland–Altman analysis, exact parametric limits of agreement (LoA), subject-level cluster bootstrapping, heteroscedastic variance-function modeling, non-inferiority sample-size planning, and reporting helpers. Two optional extras add hierarchical Bayesian models via PyMC, `nutpie`, and ArviZ (`agreekit[bayes]`) and interactive Plotly figures (`agreekit[viz]`). I built `agreekit` to back [Open Wearable Validation](https://openwearablevalidation.org), so study-size calculations and post-study analyses use the same estimands.

# Statement of Need

Clinical and wearable validation studies usually collect several paired measurements from each participant. Treating those repeated rows as independent inflates the apparent sample size and narrows confidence intervals. Bland and Altman decomposed the differences into between- and within-subject variance [@Bland2007], and @Carkeet2015 derived exact parametric confidence intervals for the LoA [@Bland1986]. Even with those estimators, applied studies run into a few recurring problems.

Many physiological studies have small cohorts ($N = 8$ to $20$ participants) with unequal replicate counts per person. In that regime, percentile cluster bootstrapping misses nominal 95% coverage on both variance components and LoA bounds, mostly by underestimating the outer limits.

Wearable sensors also produce occasional dropouts and signal artifacts. A small fraction of large errors inflates the Gaussian within-subject standard deviation, widening parametric LoA bands over normal operating ranges while leaving predictive calibration poor.

Measurement spread also changes with signal magnitude in many instruments, so constant-variance LoA bands are too wide in one range and too narrow in another [@Sadler2019]. Whereas @Bland1986 use the pair mean to inspect bias without regression-to-the-mean distortion, @Sadler2019 models how error variance changes with magnitude across either the pair mean or a reference axis.

`agreekit` handles repeated-measures, heteroscedastic, and hierarchical Bayesian estimation in one package and warns when small samples or heavy tails violate standard defaults.

# Software Design

The core package installs with `pip install agreekit` and avoids heavy compiled dependencies. Functions accept pre-aligned paired arrays or pandas Series (for example, columns from a long-format CSV with one row per paired observation: difference or `test`/`reference` values and a `subject` identifier), rather than raw unaligned time series. Functions that take repeated observations account for subject clustering. Two runtime warnings flag common failure modes: percentile cluster bootstrapping below $N = 30$ subjects, and Gaussian LoAs applied to heavy-tailed differences ($n \ge 20$ and sample excess kurtosis $> 3.0$).

The API breaks down into five groups:

- **Repeated-measures Bland–Altman.** `variance_components`, `bland_altman`, `exact_loa_ci`, and `cluster_bootstrap` compute bias, between- and within-subject variance, exact non-central $t$ intervals, and subject-resampled intervals.
- **Heteroscedastic agreement.** `fit_variance_function`, `breusch_pagan_test`, and `sadler_bland_altman` model magnitude-dependent spread on either the pair mean or reference axis [@Sadler2019].
- **Equivalence and study sizing.** `tost`, `sample_size_paired_non_inferiority`, `bayesian_assurance`, and `predecessor_power_prior` cover clustered non-inferiority tests and assurance-based sample-size planning.
- **Non-parametric and subgroup error checks.** `paired_cliffs_delta` estimates ordinal dominance. The `aggressor` module (`aggressor_metrics`, `evaluate_aggressor`, `clopper_pearson_upper`) bounds subgroup error rates. The `report` module (`agreement_table`, `launch_readiness_scorecard`, `methods_text`) formats tabular output and methods text.
- **Optional Bayesian and plotting extras.** `agreekit[bayes]` lazy-imports PyMC [@AbrilPla2023], `nutpie`, and ArviZ for hierarchical Normal and Student-$t$ models (`fit_bayesian_bland_altman`, `summarize_bayesian_ba`, `plot_diagnostics`). Scale parameters use zero-avoiding `Gamma(2, 2/s)` priors, and the Student-$t$ model supports log-linear location-scale regression on magnitude. `agreekit[viz]` lazy-imports Plotly for `plot_bland_altman`, `plot_variance_components`, `plot_sadler_variance`, and `plot_aggressor_bounds`, including 2D `P50`/`P95` density contours, marginal kernel density estimates, and single-mode frequentist or Bayesian LoAs.

![Repeated-measures Bland–Altman plot generated with `agreekit.plots.plot_bland_altman` on the Bland and Altman (2007) cardiac ejection fraction dataset (all 60 paired observations across 12 subjects using the variance-component estimator for between- and within-subject SD, with frequentist 95% cluster-bootstrap CIs and marginal KDE).](../docs/assets/plot_ba2007_light_freq.png)

# Empirical Checks and Verification

I ran a Monte Carlo simulation parameterized from @Bland2007 ($\text{bias}=0.60$, $\sigma_\text{between}=0.90$, $\sigma_\text{within}=0.41$, $\text{ICC}=0.83$) with unbalanced replicate counts ($m_i \sim \text{Uniform}\{2,\dots,7\}$), generating $R = 400$ datasets at each $N \in \{8, 12, 20, 40\}$. Ignoring clustering gave 64.5% bias coverage at $N = 8$ and 65.2% at $N = 40$. Percentile cluster bootstrapping reached 73.2% coverage on $\sigma_\text{between}$ and 76.0%–77.5% on LoAs at $N = 8$, 79.2% on $\sigma_\text{total}$ at $N = 12$, and 88.8% at $N = 40$; nearly all misses underestimated the outer bound. With the hierarchical Normal model, 95% equal-tailed intervals hit 93.0%–95.5% LoA coverage for $N = 12$ to $40$, and 93.2%–93.8% at $N = 8$, while staying 24%–28% narrower than @Carkeet2015 exact intervals.

![Empirical 95% interval coverage and mean width across subject counts under unbalanced repeated measures.](../reports/case-study-1-small-n/coverage_plot.png)

On real wearable data, I analyzed the PhysioNet BIDMC dataset (v1.0.0, 53 ICU patients) [@Pimentel2017], using 1,740 paired `PULSE - HR` observations sampled every 15 s (alongside 25,361 1-Hz rows). Photoplethysmogram dropouts produced heavy tails (excess kurtosis 44.7). A hierarchical Student-$t$ model outperformed the Normal model by $\Delta\text{ELPD}_\text{LOO} = +1,068.7 \pm 116.0$ [@Vehtari2017], and adding a location-scale term cut `LOO-PIT max |ΔECDF|` by 4.8× (0.212 to 0.044). The posterior tail index ($\nu = 1.46$, 94% HDI [1.32, 1.60]) implies infinite theoretical variance, so predictive quantiles are more appropriate than $\pm 1.96\sigma$ limits. Partial pooling under the Student-$t$ likelihood also kept individual subject bias estimates from being pulled by extreme dropouts. Spread narrowed at higher heart rates ($P(b < 0) = 0.9968$); Breusch–Pagan tests agreed on both the pair mean ($\chi^2 = 857.0$) and ECG reference axes ($\chi^2 = 166.8$, $p = 3.61 \times 10^{-38}$).

![Out-of-sample PSIS-LOO model comparison and LOO-PIT calibration on the PhysioNet BIDMC dataset.](../reports/case-studies-2-3-bidmc/model_comparison.png)

The repository includes 220 passing core unit tests (3 skipped) and 6 PyMC/ArviZ integration tests. The suite covers 120 randomized fuzz cases across public APIs and cross-checks key functions against hand-coded ANOVA, `scipy.stats.beta.ppf`, ordinary least-squares Breusch–Pagan regressions, and a 300,000-draw Monte Carlo assurance check.

# References
