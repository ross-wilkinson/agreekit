---
title: 'agreekit: Repeated-Measures and Hierarchical Bayesian Agreement Statistics in Python'
tags:
  - Python
  - agreement
  - Bland-Altman
  - repeated measures
  - hierarchical Bayesian
  - wearable validation
authors:
  - name: Ross D. Wilkinson
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 22 December 2026
bibliography: paper.bib
---

# Summary

`agreekit` is a Python package for statistical agreement and method-comparison analysis in measurement-validation studies where multiple paired observations are collected per subject. It pairs classical repeated-measures Bland–Altman estimators and exact parametric limits-of-agreement (LoA) intervals with subject-level cluster bootstrapping, heteroscedastic variance-function modeling, study-sizing utilities, and an optional hierarchical Bayesian backend (`agreekit[bayes]`). The package serves as the open-source analysis counterpart to [Open Wearable Validation](https://openwearablevalidation.org), closing the loop between pre-study precision sizing and post-study reporting on identical estimands.

# Statement of Need

Clinical and wearable validation studies routinely collect repeated paired measurements from each participant. Analyzing those rows as independent observations remains pervasive in applied work, severely understating uncertainty because within-subject clustering reduces the effective sample size ($n_\text{eff}$). Even when analysts adopt repeated-measures variance decomposition [@Bland2007] and exact parametric LoA intervals [@Carkeet2015] for classical Bland–Altman analysis [@Bland1986], three practical gaps remain in small-sample and real-world physiological studies:

1. **Small-sample cluster bootstrap collapse:** In a Monte Carlo audit anchored to @Bland2007 Table 1 parameters ($\text{bias}=0.60$, $\sigma_\text{between}=0.90$, $\sigma_\text{within}=0.41$, $\text{ICC}=0.83$) with unbalanced replicates ($m_i \sim \text{Uniform}\{2,\dots,7\}$ across $1,600$ simulated datasets), ignoring subject clustering yielded only `64.5%` bias coverage at $N=8$ and `65.2%` at $N=40$. Subject-level percentile cluster bootstrapping (`agreekit.bootstrap`) also severely undercovered at small $N$ (`86.8%` on bias, `73.5%` on $\sigma_\text{total}$, and `76.0% / 77.5%` on lower/upper LoA at $N=8$; `79.8% / 85.2%` on LoA at $N=12$), with misses concentrated almost entirely on the optimistic outer side (`24.0%` low vs. `0.0%` high for lower LoA at $N=8$). By contrast, a non-centered hierarchical Bayesian Normal model (`agreekit.bayes`) with 95% equal-tailed intervals restored near-nominal coverage at $N=8$ (`94.2%` bias, `91.5%` $\sigma_\text{total}$, `93.2% / 93.8%` LoA) while producing `24%` narrower LoA intervals than @Carkeet2015 evaluated at $N$ subjects.
2. **Heavy-tailed sensor artifacts:** On the public PhysioNet BIDMC dataset (`53` ICU patients, `PULSE - HR`, $1,740$ 15-s subsampled paired rows alongside the `25,361`-row 1-Hz reference) [@Pimentel2017], photoplethysmogram (PPG) dropouts up to `-39 bpm` produced an excess kurtosis of `44.7`. A Gaussian hierarchical model inflated $\sigma_\text{within}$ to `3.321 bpm` (versus scaled MAD `1.48 bpm`) and failed LOO-PIT calibration (max `|ΔECDF| = 0.212`). Switching to a hierarchical Student-$t$ likelihood estimated $\nu = 1.46$ (94% HDI `[1.32, 1.60]`), improved out-of-sample predictive fit by $\Delta\text{ELPD}_\text{LOO} = +1,069$ ($\Delta\text{SE} = 116.0$) [@Vehtari2017], cut LOO-PIT miscalibration to `0.048`, and shielded subject-level bias estimates from dropout spikes.
3. **Heteroscedastic agreement:** On BIDMC, disagreement scale decreased at higher heart rates (`agreekit.breusch_pagan_test` $\chi^2 = 857.0$, $p = 2.23 \times 10^{-188}$ on mean heart rate; $\chi^2 = 166.8$, $p = 3.61 \times 10^{-38}$ on ECG reference heart rate). A location-scale Student-$t$ extension further captured this negative log-scale slope (`log_sigma_b = -0.088`, 94% HDI `[-0.145, -0.029]`, $P(b < 0) = 0.9968$).

![Empirical 95% interval coverage and mean width across subject counts under unbalanced repeated measures.](../reports/case-study-1-small-n/coverage_plot.png)

![Out-of-sample PSIS-LOO model comparison on the PhysioNet BIDMC dataset comparing Normal, Student-t, and location-scale Student-t hierarchical models.](../reports/case-studies-2-3-bidmc/model_comparison.png)

# Software Overview

`agreekit` keeps its core installation lightweight (`numpy`, `scipy`, and `pandas` only) while isolating probabilistic modeling behind an optional `agreekit[bayes]` extra powered by PyMC [@AbrilPla2023], `nutpie`, and ArviZ. Key capabilities include:

- **Cluster-aware tabular reporting (`agreement_table`, `methods_text`):** Computes bias, repeated-measures variance components [@Bland2007], exact non-central $t$ LoA intervals [@Carkeet2015], subject cluster-bootstrap intervals, RMSE ($A_\text{rms}$), MAE, absolute-error quantiles, tolerance rates, and effective sample size ($n_\text{eff}$).
- **Specialized frequentist modules:** Provides heteroscedastic variance-function Bland–Altman (`sadler_bland_altman`, `breusch_pagan_test`), categorical agreement (`classification_table`, `confusion_matrix`), clustered equivalence/non-inferiority testing (`tost`, `bayesian_assurance`, `predecessor_power_prior`), detection capability, and precision study-sizing tools (`bias_margin`, `loa_margin`) aligned with [Open Wearable Validation](https://openwearablevalidation.org).
- **Hierarchical Bayesian Bland–Altman (`agreekit.bayes`):** `fit_bayesian_bland_altman` and `summarize_bayesian_ba` implement non-centered Normal and Student-$t$ hierarchical models with `Gamma(2, 2/s)` zero-avoiding scale priors and lazy imports so standard workflows incur zero MCMC overhead.

# References
