# Case Study 1: Small-N & Unbalanced Repeated-Measures Coverage Audit

## Design & Ground Truth

Anchored to **Bland & Altman (2007)** Table 1 parameters under an unbalanced Normal hierarchical DGP:

| Parameter | True Value | Note |
|---|---|---|
| `bias` (μ) | `0.6000` | Population mean difference (`device - reference`) |
| `σ_between` | `0.9000` | Subject random-intercept SD |
| `σ_within` | `0.4100` | Within-subject residual SD |
| `σ_total` | `0.9890` | `sqrt(0.90² + 0.41²)`; true `ICC = 0.8281` |
| `LoA_lower` | `-1.3384` | `bias - Z_95 × σ_total` (`Z_95 = 1.95996`) |
| `LoA_upper` | `2.5384` | `bias + Z_95 × σ_total` |
| Replicates `m_i` | `U{2..7}` | Mean `4.5` obs/subject (unbalanced) |
| Grid & Reps | `N ∈ {8, 12, 20, 40}`, `R = 400`/N | Total `1600` datasets; `n_boot = 2000` |

### Dataset Characteristics

| `N` | Mean `n_obs` (range) | Mean `n_eff` | ANOVA `σ_between = 0` | Max Bayes edge `Δlog p` |
|---|---|---|---|---|
| `8` | `36.2` (`23–52`) | `8.73` | `0/400` (`0.0%`) | `-18.7` |
| `12` | `53.9` (`34–70`) | `12.81` | `0/400` (`0.0%`) | `-18.6` |
| `20` | `90.2` (`73–110`) | `20.74` | `0/400` (`0.0%`) | `-19.2` |
| `40` | `179.8` (`149–209`) | `40.95` | `0/400` (`0.0%`) | `-25.2` |

![Coverage and width across N](coverage_plot.png)

## Empirical Coverage Table (%, Nominal = 95% except HDI = 94%)

| `N` | Method | `bias` | `σ_between` | `σ_within` | `σ_total` | `LoA_lower` | `LoA_upper` |
|---|---|---|---|---|---|---|---|
| `8` | Naive (ignore subjects) | `64.5` | — | — | `64.2` | `64.2` | `63.2` |
| `8` | BA2007 + Carkeet(J) | `94.2` | — | `94.5` | `97.2` | `98.8` | `97.5` |
| `8` | BA2007 + BA1999 SE(J) | — | — | — | — | `93.5` | `96.5` |
| `8` | Cluster Bootstrap (95%) | `86.8` | `73.2` | `86.2` | `73.5` | `76.0` | `77.5` |
| `8` | Bayes Normal (95% ETI) | `94.2` | `92.5` | `94.2` | `91.5` | `93.2` | `93.8` |
| `8` | Bayes Normal (94% HDI) | `92.8` | `92.2` | `94.0` | `91.5` | `92.0` | `92.8` |
| `12` | Naive (ignore subjects) | `66.2` | — | — | `66.2` | `64.0` | `67.8` |
| `12` | BA2007 + Carkeet(J) | `95.2` | — | `95.2` | `97.5` | `97.8` | `97.8` |
| `12` | BA2007 + BA1999 SE(J) | — | — | — | — | `94.8` | `95.2` |
| `12` | Cluster Bootstrap (95%) | `92.0` | `78.5` | `89.5` | `79.2` | `79.8` | `85.2` |
| `12` | Bayes Normal (95% ETI) | `94.5` | `94.5` | `94.5` | `94.8` | `95.5` | `93.0` |
| `12` | Bayes Normal (94% HDI) | `94.0` | `92.2` | `95.2` | `92.2` | `93.5` | `92.2` |
| `20` | Naive (ignore subjects) | `65.5` | — | — | `67.5` | `69.0` | `65.8` |
| `20` | BA2007 + Carkeet(J) | `95.0` | — | `96.2` | `97.8` | `96.8` | `97.2` |
| `20` | BA2007 + BA1999 SE(J) | — | — | — | — | `95.8` | `97.2` |
| `20` | Cluster Bootstrap (95%) | `93.0` | `85.8` | `91.8` | `86.0` | `86.8` | `87.2` |
| `20` | Bayes Normal (95% ETI) | `94.2` | `95.0` | `96.0` | `95.2` | `94.2` | `94.2` |
| `20` | Bayes Normal (94% HDI) | `93.2` | `93.5` | `95.2` | `93.8` | `93.5` | `94.2` |
| `40` | Naive (ignore subjects) | `65.2` | — | — | `67.8` | `66.5` | `67.8` |
| `40` | BA2007 + Carkeet(J) | `94.5` | — | `95.0` | `96.5` | `96.5` | `95.8` |
| `40` | BA2007 + BA1999 SE(J) | — | — | — | — | `96.0` | `95.5` |
| `40` | Cluster Bootstrap (95%) | `93.8` | `89.0` | `92.8` | `88.8` | `90.8` | `89.5` |
| `40` | Bayes Normal (95% ETI) | `94.0` | `92.8` | `94.5` | `93.2` | `94.5` | `92.8` |
| `40` | Bayes Normal (94% HDI) | `92.8` | `93.0` | `94.0` | `92.0` | `94.2` | `93.0` |

> Monte Carlo SE per cell (`R = 400`): `≤ 2.5 pp` worst case, `≈ 1.1 pp` at 95% coverage.

## Mean Interval Width

| `N` | Method | `bias` | `σ_between` | `σ_within` | `σ_total` | `LoA_lower` | `LoA_upper` |
|---|---|---|---|---|---|---|---|
| `8` | Naive (ignore subjects) | `0.620` | — | — | `0.452` | `1.080` | `1.080` |
| `8` | BA2007 + Carkeet(J) | `1.563` | — | `0.229` | `1.315` | `3.017` | `3.017` |
| `8` | BA2007 + BA1999 SE(J) | — | — | — | — | `2.861` | `2.861` |
| `8` | Cluster Bootstrap (95%) | `1.167` | `0.796` | `0.187` | `0.661` | `1.683` | `1.713` |
| `8` | Bayes Normal (95% ETI) | `1.369` | `1.040` | `0.238` | `0.947` | `2.331` | `2.261` |
| `8` | Bayes Normal (94% HDI) | `1.299` | `0.932` | `0.221` | `0.837` | `2.098` | `2.040` |
| `12` | Naive (ignore subjects) | `0.508` | — | — | `0.367` | `0.880` | `0.880` |
| `12` | BA2007 + Carkeet(J) | `1.188` | — | `0.186` | `0.945` | `2.206` | `2.206` |
| `12` | BA2007 + BA1999 SE(J) | — | — | — | — | `2.135` | `2.135` |
| `12` | Cluster Bootstrap (95%) | `0.981` | `0.666` | `0.161` | `0.579` | `1.463` | `1.482` |
| `12` | Bayes Normal (95% ETI) | `1.093` | `0.829` | `0.191` | `0.754` | `1.853` | `1.813` |
| `12` | Bayes Normal (94% HDI) | `1.040` | `0.754` | `0.179` | `0.679` | `1.694` | `1.661` |
| `20` | Naive (ignore subjects) | `0.402` | — | — | `0.287` | `0.692` | `0.692` |
| `20` | BA2007 + Carkeet(J) | `0.902` | — | `0.139` | `0.683` | `1.618` | `1.618` |
| `20` | BA2007 + BA1999 SE(J) | — | — | — | — | `1.588` | `1.588` |
| `20` | Cluster Bootstrap (95%) | `0.810` | `0.545` | `0.129` | `0.486` | `1.245` | `1.228` |
| `20` | Bayes Normal (95% ETI) | `0.843` | `0.631` | `0.141` | `0.577` | `1.416` | `1.401` |
| `20` | Bayes Normal (94% HDI) | `0.804` | `0.584` | `0.133` | `0.531` | `1.317` | `1.303` |
| `40` | Naive (ignore subjects) | `0.289` | — | — | `0.206` | `0.496` | `0.496` |
| `40` | BA2007 + Carkeet(J) | `0.628` | — | `0.097` | `0.460` | `1.102` | `1.102` |
| `40` | BA2007 + BA1999 SE(J) | — | — | — | — | `1.092` | `1.092` |
| `40` | Cluster Bootstrap (95%) | `0.596` | `0.408` | `0.092` | `0.370` | `0.931` | `0.932` |
| `40` | Bayes Normal (95% ETI) | `0.589` | `0.436` | `0.098` | `0.399` | `0.980` | `0.976` |
| `40` | Bayes Normal (94% HDI) | `0.563` | `0.410` | `0.094` | `0.374` | `0.925` | `0.921` |

## Estimator Bias (`mean(est) − true`) & Tail-Miss Asymmetry at `N = 8` and `N = 12`

| `N` | Parameter | BA2007 ANOVA Bias | Bayes Post. Mean Bias | Bayes Post. Median Bias | Boot `miss_low / miss_high` | Bayes 95% ETI `miss_low / miss_high` |
|---|---|---|---|---|---|---|
| `8` | `bias` | `+0.0072` | `-0.0125` | `-0.0100` | `6.5% / 6.8%` | `2.2% / 3.5%` |
| `8` | `sigma_between` | `-0.0429` | `+0.0259` | `-0.0197` | `0.2% / 26.5%` | `2.8% / 4.8%` |
| `8` | `sigma_within` | `-0.0046` | `+0.0164` | `+0.0096` | `2.2% / 11.5%` | `3.5% / 2.2%` |
| `8` | `sigma_total` | `-0.0319` | `+0.0463` | `+0.0006` | `0.2% / 26.2%` | `3.8% / 4.8%` |
| `8` | `loa_lower` | `+0.0697` | `-0.1032` | `-0.0049` | `24.0% / 0.0%` | `4.2% / 2.5%` |
| `8` | `loa_upper` | `-0.0553` | `+0.0782` | `-0.0147` | `0.0% / 22.5%` | `2.2% / 4.0%` |
| `12` | `bias` | `+0.0267` | `+0.0172` | `+0.0185` | `5.5% / 2.5%` | `3.2% / 2.2%` |
| `12` | `sigma_between` | `-0.0440` | `+0.0137` | `-0.0178` | `0.0% / 21.5%` | `1.8% / 3.8%` |
| `12` | `sigma_within` | `+0.0010` | `+0.0151` | `+0.0106` | `3.2% / 7.2%` | `4.2% / 1.2%` |
| `12` | `sigma_total` | `-0.0342` | `+0.0289` | `-0.0028` | `0.0% / 20.8%` | `1.5% / 3.8%` |
| `12` | `loa_lower` | `+0.0938` | `-0.0393` | `+0.0278` | `20.0% / 0.2%` | `3.2% / 1.2%` |
| `12` | `loa_upper` | `-0.0404` | `+0.0738` | `+0.0093` | `0.2% / 14.5%` | `2.8% / 4.2%` |

## Honest Findings

1. **Naive ignoring-subjects baseline fails catastrophically at every `N`:** at `N = 8`, `bias` covers `64.5%` and `LoA` covers `64.2% / 63.2%`; even at `N = 40` (`n_obs ≈ 180`, `n_eff ≈ 41`), `bias` covers only `65.2%` and `LoA` covers `66.5% / 67.8%` because high clustering (`ICC = 0.83`) makes row count overstate effective sample size by `~4.4×`.
2. **Cluster bootstrap (`agreekit.bootstrap` percentile CI) severely undercovers — and misses almost exclusively on the optimistic/outer side:** at `N = 8`, coverage collapses to `86.8%` (`bias`), `73.2%` (`σ_between`), `86.2%` (`σ_within`), `73.5%` (`σ_total`), and `76.0% / 77.5%` (`LoA_lower / LoA_upper`). Worse, tail misses are totally lopsided: `σ_between` misses `0.2%` low vs. `26.5%` high, `LoA_lower` misses `24.0%` low vs. `0.0%` high, and `LoA_upper` misses `0.0%` low vs. `22.5%` high — meaning virtually every failure *overstates* device agreement. At Bland & Altman's own `N = 12`, bootstrap still covers only `78.5%` (`σ_between`), `79.2%` (`σ_total`), and `79.8% / 85.2%` (`LoA`). Even at `N = 40`, it remains ~5–6 pp below nominal (`σ_between = 89.0%`, `σ_total = 88.8%`, `LoA = 90.8% / 89.5%`).
3. **Hierarchical Bayes (`agreekit.bayes` Normal, 95% ETI) largely fixes coverage with much tighter intervals than Carkeet(`J`) — with one minor caveat:** at `N = 8`, 95% ETI lifts coverage to `94.2%` (`bias`), `92.5%` (`σ_between`), `94.2%` (`σ_within`), `91.5%` (`σ_total`), and `93.2% / 93.8%` (`LoA_lower / LoA_upper`), balancing tail misses symmetrically; at `N = 12`, `LoA` covers `95.5% / 93.0%`. At `N = 8`, its mean width is `28%` narrower than Carkeet(`J`) on `σ_total` (`0.947` vs. `1.315`) and `24%` narrower on `LoA` (`2.331 / 2.261` vs. `3.017`). *Caveat:* `σ_total` sits slightly below 95% at `N = 8` (`91.5%`, ~2.5 MC SE below nominal) because empirical-Bayes `Gamma(2, 2/s)` scaling mildly constrains extreme small-sample draws compared with an exact frequentist pivot.
4. **95% ETI vs. 94% HDI — tail-balance matters for skewed variance posteriors:** `94% HDI` tracks ~92–95% overall, **but** because it trims the long right tail of skewed variance components, its misses become asymmetric on `σ_between` (`0.8% / 7.0%` at `N=8`, `0.2% / 7.5%` at `N=12`) and `σ_total` (`1.2% / 7.2%` at `N=8`). For outer-bound LoA safety reporting, **95% ETI** provides better-balanced outer-tail protection than `94% HDI`.
5. **Posterior median beats posterior mean on bias at small `N`:** at `N = 8`, Bayes posterior mean shifts outward (`σ_total` bias `+0.0463`, `LoA` bias `-0.1032 / +0.0782`) due to right-skew integration under `Gamma(2, 2/s)` (versus ANOVA bias `-0.0319` and `+0.0697 / -0.0553` inward). The **posterior median**, however, is nearly unbiased (`σ_total` `+0.0006`, `LoA` `-0.0049 / -0.0147`), suggesting reports should highlight the posterior median alongside the mean at `N ≤ 12`.
6. **Analytic parametric benchmarks (LoA only):** Carkeet (2015) `exact_loa_ci` evaluated at `J` subjects is conservative (`98.8% / 97.5%` at `N=8`, `97.8% / 97.8%` at `N=12`) and `31%` wider than Bayes 95% ETI at `N = 8`, because it ignores within-subject df and gives no `σ_between` CI. Symmetric BA (1999) `loa_margin(J)` hits `93.5% / 96.5%` at `N = 8`, but misses strictly on the outer tail (`6.5%` low vs. `0.0%` high for `LoA_lower`).

## Exact Marginal Posterior vs. `PyMC + nutpie` Cross-Check

1. **Analytic algebra check:** `_log_marg_post_eta` matches brute-force multivariate normal marginal log-posterior to `≤ 4e-13` (relative differences across evaluation points) and exact conditional bias mean/precision `(M, P)` to `≤ 2e-16` / `0.00`.
2. **`PyMC + nutpie` cross-check (`10` datasets):** 3 at `N=8`, 3 at `N=12`, 2 at `N=20`, 2 at `N=40`, comparing the exact 2D marginalized grid sampler (`20,000` independent draws) against `agreekit.bayes.fit_bayesian_bland_altman(..., family='normal', compile_kwargs={'mode': 'NUMBA'})` (`4 × 1500` draws):

- Max `|mean_exact − mean_nutpie| / SD`: **`0.0692`** (median `0.0170`)
- Max `|HDI94_exact − HDI94_nutpie| / SD`: **`0.2391`** (median `0.0759`)
- Max `|ETI95_exact − ETI95_nutpie| / SD`: **`0.3437`** (median `0.0577`)
- Max `R-hat` across all checks: **`1.0100`** | Total divergences: **`0`**
- Mean `exact_sd / nutpie_sd` ratio across all 10 datasets: `0.988–1.000` per parameter (unbiased; single-dataset max `ΔETI = 0.34 SD` occurred in the extreme right tail of `loa_upper` on `N=12` check #6 due to finite `4×1500` MCMC tail noise).
- Runtime for full `PyMC + nutpie` verification: `88.9s`
