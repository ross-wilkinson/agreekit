# AgreeKit Aggressor Pressure-Test Audit

**Date:** 2026-12-23  
**Scope:** Runtime guardrail warnings (`bootstrap.py`, `agreement.py`) and adversarial audit of all 10 core modules in `src/agreekit/`: `agreement.py`, `variance.py`, `bootstrap.py`, `variance_function.py`, `aggressor.py`, `dominance.py`, `design.py`, `classification.py`, `detection.py`, and `report.py`.  
**Test Suite:** [`tests/test_aggressor_pressure.py`](../../tests/test_aggressor_pressure.py)

> [!NOTE]
> `src/agreekit/bayes.py` (`agreekit[bayes]`, optional `PyMC + nutpie` backend) was not included in this synchronous pressure-test pass; see Case Studies 1–3 (`reports/case-study-1-small-n/`, `reports/case-studies-2-3-bidmc/`) for its posterior calibration and MCMC diagnostics.

## Summary Results

| Run | Result |
|---|---|
| Baseline suite (`pytest -q`, before changes) | `111 passed, 2 skipped` (`36.54s`) |
| After guardrail warnings, fixes & aggressor suite | `157 passed, 2 skipped, 26 warnings` (`41.28s`, +46 new tests) |
| `ruff check` on all touched files | `All checks passed!` |

### Scenario Coverage (`tests/test_aggressor_pressure.py`)

| Category | Test Cases | Passed | Failed | What Was Verified |
|---|---:|---:|---:|---|
| 1. Runtime guardrail warnings | 9 | 9 | 0 | `cluster_bootstrap` warns at `N = 2, 8, 20, 29`, silent at `N = 30, 40`; `bland_altman` exact path silent at `N = 12`; kurtosis warning silent on Normal / `n = 19`, fires at `n = 20` citing BIDMC (`nu = 1.46`, `Delta ELPD = +1,069`); single non-duplicated bootstrap warning for clustered `bland_altman` |
| 2. Tiny / degenerate `N` & extreme imbalance | 11 | 11 | 0 | `N = 2, 3, 5, 8, 12` repeated measures; 9 singletons + 1 dominant subject (`m_i = 25`); all-`m_i = 1` matching Carkeet exact path (`ICC = 1`, `n_eff = N`) |
| 3. Constant / zero-variance / identical devices | 10 | 10 | 0 | `diff in {0.0, 0.1, -2.5, 1e6 + 0.1}` unclustered & clustered with zero `RuntimeWarning`s; `tost` exact boundary/inside/outside cases; `fit_variance_function` and `sadler_bland_altman` cleanly reject zero-variance differences |
| 4. Extreme outliers / cadence-lock contamination | 2 | 2 | 0 | 5% and 10% `+35 / -40` spikes trigger excess kurtosis warning and keep `bland_altman` / `fit_variance_function` finite |
| 5. Negative ANOVA `sigma_between^2` | 1 | 1 | 0 | `MS_between < MS_within` clamps `var_between = 0.0`, `var_total >= max(var_between, var_within)`, `ICC = 0.0 in [0, 1]` |
| 6. Mathematical invariants | 8 | 8 | 0 | Sign-flip antisymmetry (`bland_altman`, `tost`, `paired_cliffs_delta`, `sadler_bland_altman(..., u_axis="mean")`); scale equivariance (`0.01, 7.5, 1000.0`); shift invariance (`-1000.0, 42.5, 1e4`); row-permutation & subject-ID relabeling invariance (`variance_components`, `bland_altman`, `agreement_table`, `classification_table`) |
| 7. Input hygiene | 3 | 3 | 0 | `NaN`, `Inf`, empty arrays, 2D arrays, mismatched lengths, single subject, string/int/categorical IDs, `NaN`/`pd.NA` in subject IDs, non-contiguous codes, `n_boot = 0`, invalid `confidence`/`alpha`/`margin`/`k`/`slope`/`x_max`, `NaN` in `evaluate_aggressor` float arrays, `Inf` rejected in `agreement_table`, `predecessor_power_prior` single-subject fallback |
| 8. Heteroscedastic & boundary-capped sensors + rare events | 2 | 2 | 0 | Strong proportional error detected by `breusch_pagan_test` (`p < 1e-10`) and stabilized by `constant_cv` Sadler model; `SpO2` ceiling clipped at `100%`; `0`-event Clopper-Pearson bounds for `n = 1 .. 10^16` without catastrophic cancellation; `n_gated = 0` safe bound |
| **Total** | **46** | **46** | **0** | All 10 core modules exercised |

## Guardrail Warnings Added

1. **Small-`N` percentile cluster bootstrap (`src/agreekit/bootstrap.py`):** Emits `UserWarning` (`stacklevel=2`) whenever `n_subjects < 30`, noting empirical undercoverage (`73-86%` at `N = 8-20` on the optimistic/outer side in Case Study 1) and recommending `agreekit[bayes]` (`fit_bayesian_bland_altman`) or Carkeet `exact_loa_ci` where applicable.
2. **Heavy-tail / excess kurtosis (`src/agreekit/agreement.py`):** Emits `UserWarning` (`stacklevel=2`) inside `bland_altman()` when `n >= 20`, `np.ptp(diff) > 0`, and `scipy.stats.kurtosis(diff, fisher=True, bias=False) > 3.0`, warning that Normal `+/- k SD` LoA can severely miscalibrate heavy-tailed/artifact-prone data (citing PhysioNet `BIDMC`: `nu = 1.46`, `Delta ELPD = +1,069`) and recommending `agreekit[bayes]` (`family='student_t'`) or non-parametric quantile LoA.

*(Side note observed during verification: the new warnings legitimately fired in the repo's existing `test_measures.py::test_heart_rate_reporting_metrics` test, which simulates `standard_t(3)` residuals with excess kurtosis `12.73` across `N = 20` subjects.)*

## Real Bugs & Footguns Found and Fixed

Every item below was reproduced directly against `origin/main` (`180effa`) prior to editing:

| # | Module / Function | Bug / Footgun Found | Minimal Fix Applied |
|---|---|---|---|
| 1 | `agreement.py` — `tost()` | Crashed with `ZeroDivisionError` on constant differences (`diff == 0` or `1e6 + 0.1`) and empty arrays; silently returned `NaN`/`Inf` results for `NaN`/`Inf` input and `n_subjects == 1`; silently returned `equivalent=True` with `ci=(nan, nan)` for `alpha = 1.5`; raised obscure `np.bincount` error on mismatched `subject`. | Added 1D/non-empty/finite/`margin`/`alpha`/`subject`-length/`n_subjects >= 2` validation and exact `se == 0.0` handling (`p_lower`/`p_upper` in `{0.0, 0.5, 1.0}`, `ci=(bias, bias)`). |
| 2 | `agreement.py` — `bland_altman()` | Silently returned `bias=inf, var_between=nan, loa=(nan, nan)` when `diff` contained `Inf`; crashed with `ZeroDivisionError` on empty arrays; silently flattened 2D arrays; allowed negative `k` (inverting LoA) and invalid `confidence`; crashed with `KeyError: 'loa_lower'` when clustered `n_boot <= 0`; obscure `np.bincount` error on length mismatch. | Added 1D/non-empty/finite/`k >= 0`/`0 < confidence < 1`/`n_boot >= 1` (when clustered) validation. |
| 3 | `agreement.py` — `exact_loa_ci()` | Silently returned `NaN` tuples for `n < 2`, negative/non-finite `sd`, negative `k`, or invalid `confidence`. | Added explicit `ValueError` checks. |
| 4 | `agreement.py` — `bayesian_assurance()` | `prior_mean = NaN` bypassed validation and silently returned `0.0`. | Added `not math.isfinite(prior_mean)` check. |
| 5 | `agreement.py` — `predecessor_power_prior()` | With 1 predecessor subject (`vc.var_mean` is `NaN`), `vc.var_mean <= 0.0` evaluated `False`, returning `(mean, NaN)` instead of the uninformative `(mean, 1e6)` fallback. | Changed check to `not (vc.var_mean > 0.0)`. |
| 6 | `variance.py` — `codes_for()`, `variance_components()` | Empty `diff` crashed with `ZeroDivisionError`; non-integer, negative, non-contiguous, or mismatched `codes` were unvalidated; `NaN` in string/object/nullable `subject` columns crashed inside `np.unique` with `TypeError: '<' not supported between instances of 'float' and 'str'`. | Added length/missing-value/type checks in `codes_for` (zero new dependencies) and 1D/non-empty/contiguous-integer checks in `variance_components`. |
| 7 | `bootstrap.py` — `cluster_bootstrap()` | Empty inputs crashed; `n_boot < 1` silently returned `{}`; non-contiguous `codes` silently invented zero-count phantom subjects in `np.bincount`; `confidence` was unvalidated. | Added 1D/non-empty/length/contiguous-integer/`n_boot >= 1`/`0 < confidence < 1` validation. |
| 8 | `variance_function.py` — `fit_variance_function()`, `breusch_pagan_test()`, `sadler_bland_altman()` | Constant differences (`diff == 0` or `1e6 + 0.1`) clamped `y` to `2.225e-308`, overflowed `1 / f^2` to `inf`, emitted `RuntimeWarning` storms, and returned `covariance = [[nan, nan], [nan, nan]]`; `breusch_pagan_test` omitted shape check; `sadler_bland_altman` raised raw `IndexError` on mismatched `subject` and returned `NaN` `delta_bias` for `n_subjects == 1`. | Reject zero-variance differences explicitly with `ValueError`; added shape checks and `n_subjects >= 2` guard when `subject` is given. |
| 9 | `dominance.py` — `paired_cliffs_delta()` | `margin = NaN` bypassed `margin < 0`, silently returning `delta = 0.0` with `n_pos = n_neg = n_ties = 0` (`p_pos + p_neg + p_tie = 0`). | Changed check to `math.isnan(margin) or margin < 0`. |
| 10 | `design.py` — `sample_size_paired_non_inferiority()` | `delta = NaN`, `sigma = NaN`, or `sigma_pair = NaN` bypassed `<= 0` and crashed in `math.ceil(nan)`; `power <= alpha` (`z_alpha + z_beta <= 0`) silently clamped output to `2`. | Added `math.isfinite` checks and `z_alpha + z_beta <= 0` guard. |
| 11 | `aggressor.py` — `zero_event_bound()`, `clopper_pearson_upper()`, `evaluate_aggressor()` | `1 - (1 - confidence)**(1/n)` suffered catastrophic floating-point cancellation at huge `n` (at `n = 10^16`: `3.33e-16` vs true `2.9957e-16`, >11% relative error; collapses to `0.0` at `n = 10^17`); float arrays containing `NaN` silently coerced `NaN` to `True` via `dtype=bool`. | Replaced with `-math.expm1(math.log1p(-confidence) / n)` and `-math.log1p(-confidence) / n`; rejected `NaN` in floating boolean mask inputs. |
| 12 | `detection.py` — `detection_capability()` | `slope = NaN` bypassed `slope <= 0`, silently returning `NaN`/`Inf` limits; negative/non-finite `x_max` silently returned `x_d = inf`. | Added `math.isfinite` + positivity checks for `slope` and `x_max`. |
| 13 | `classification.py` — `_one_group()` | Duplicated `np.unique(subject)` instead of calling `codes_for`, crashing with `TypeError` on `NaN` in string/object subject columns. | Reused `codes_for(subject, row.size)`. |

## Remaining Known Limitations (Before Publication)

1. **`classification.py` lacks the `N < 30` warning:** `classification_table` uses its own vectorized multinomial cluster bootstrap rather than `bootstrap.cluster_bootstrap`, so it does not emit the small-`N` undercoverage `UserWarning` yet.
2. **Negative variance extrapolation in `sadler_bland_altman`:** Linear and `rocke_lorenzato` fits with negative slope (observed on real BIDMC HR data) can predict negative variance on extrapolated `u_grid` points, yielding `NaN` with a `RuntimeWarning` in `np.sqrt`. Consider `agreekit[bayes]` log-scale variance models (`exp(a + b*z)`) when variance decreases with magnitude.
3. **`report.py:error_metrics` edge cases:** `mape=True` and `within_pct` divide by `np.abs(reference)` without guarding `reference == 0` (produces `inf`/`nan` with `RuntimeWarning`), and empty `diff` returns `{"rmse": nan, "mae": nan}` with `RuntimeWarning`.
4. **`report.py:evaluate_kpi`:** `value = NaN` silently evaluates to `passed = False` instead of raising `ValueError`.
5. **`design.py:bias_margin` / `loa_margin`:** Return `NaN` silently when `confidence` is outside `(0, 1)` or `n < 2`.
6. **`detection.py:detection_capability`:** Does not reject `alpha + beta >= 1` (`z_{1-a} + z_{1-b} <= 0`), which yields negative `x_c` and `x_d = inf`.
7. **`variance.py:variance_components` with `n_subjects == 1`:** Intentionally leaves `var_between = nan` and `var_mean = nan` because between-subject variance is unidentifiable with one subject (`predecessor_power_prior` now falls back cleanly to `1e6`).
8. **`variance_function.py` degenerate designs:** `constant_cv` fails with `RuntimeError` when all `u == 0`, and `fit_variance_function` rejects zero-variance differences with `ValueError`.
9. **`aggressor.py:aggressor_metrics` with `n_gated == 0`:** Reports `false_alarm_rate = 0.0` alongside `upper_bound = 1.0` when upstream gating suppresses all challenge windows.
10. **Clustering & kurtosis diagnostic:** The `bland_altman` excess kurtosis warning computes pooled sample excess kurtosis (`n >= 20`, unadjusted for clustering). Pure heteroscedasticity, bimodal mixtures, or integer-quantized spikes can also push excess kurtosis above `3.0`.
11. **Double warning in `agreement_table` at `N < 30`:** `agreement_table` triggers `cluster_bootstrap` once inside `bland_altman` (for LoA) and once for error metrics (`rmse`, `mae`, percentiles), so callers see two `N < 30` warnings per small-`N` table/subgroup.
12. **Sadler (2019) mean-axis coupling:** `sadler_bland_altman(..., u_axis="mean")` induces/amplifies proportional bias and heteroscedasticity whenever `sigma_Y >> sigma_X` (always compare against `u_axis="reference"` when a low-error reference exists).
13. **Optional Bayesian backend:** `agreekit[bayes]` (`src/agreekit/bayes.py`) was outside this pressure-test script's scope.
