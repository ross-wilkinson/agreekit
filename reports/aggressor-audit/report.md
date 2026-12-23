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

---

## Round 2: Deep Pressure-Test, Full-Surface Hardening & Independent Cross-Checks

**Date:** 2026-12-23  
**Scope:** Closed all actionable Round 1 limitations (#1–#6, #8/#11, #13) and audited **all 11 modules** in `src/agreekit/` (including `bayes.py`) for additional edge-case, overflow, missing-value, and input-validation bugs.  
**Test Suite:** [`tests/test_aggressor_round2.py`](../../tests/test_aggressor_round2.py) (+17 test functions: regression tests, 120 randomized fuzz cases covering every public function in `agreekit.__all__` plus `agreekit.bayes`, and 5 independent from-scratch mathematical cross-checks).

### Round 2 Verification Results

| Check | Result |
|---|---|
| Core CI (`pytest -q`, `agreekit/.venv`) | `174 passed, 2 skipped, 17 warnings` (`53.32s`, +17 tests vs Round 1; down from 26 warnings thanks to `agreement_table` deduplication; zero `RuntimeWarning`s) |
| PyMC / nutpie env (`tests/test_bayes.py -q`, `f1-track-predictor/.venv`) | `5 passed` (`23.36s`, full MCMC + `prior_predictive` + `posterior_predictive` + `log_likelihood` + `log_prior`) |
| `ruff check src/ tests/test_aggressor_round2.py` | `All checks passed!` |

### Round 1 Limitations Closed + Additional Round 2 Bugs Found and Fixed

| # | Module / Function | Issue Closed / New Bug Found | Minimal Fix Applied |
|---|---|---|---|
| R2-1 | `bootstrap.py` & `classification.py` | `classification_table` lacked the `N < 30` cluster-bootstrap warning; `confidence`, `n_boot`, `min_subjects`, and empty `labels` were unvalidated; `cluster_bootstrap` raised `IndexError` on 0D `diff` and did not reject `bool` `n_boot`. | Extracted thread-safe `_warn_small_n_bootstrap()` + `ContextVar` collector in `bootstrap.py`; called it in `classification.py`; validated `confidence`/`n_boot`/`min_subjects`/`labels`, 0D `diff`, and `bool` `n_boot`. |
| R2-2 | `variance_function.py` | Decreasing `linear` / `rocke_lorenzato` curves predicting negative variance on extrapolated `u_grid` or `u_floor` emitted `RuntimeWarning` in `np.sqrt` and silent `NaN`; `sd_uncertainty` divided `0 / 0` at `constant_cv` `u = 0`; `confidence`, `exponent`, `exponent_grid`, `max_iter`, `tol`, `k`, `n_grid`, `u_floor`, and 2D inputs were unvalidated. | Masked `predict_sd` (`var >= 0`) and `sd_uncertainty` (returns `0.0` at exact zero variance with zero half-width, `NaN` elsewhere) with zero `RuntimeWarning`s; emitted explicit `UserWarning` in `sadler_bland_altman` when `f(U) < 0` or non-finite on `u_grid` or `u_floor` (honestly leaving SD/LoA `NaN` instead of clamping to zero); added parameter and 1D shape validation. |
| R2-3 | `report.py` — `error_metrics()`, `evaluate_kpi()`, `evaluate_parity_metric()` | `error_metrics` returned `nan` on empty `diff` and `inf`/`nan` with `RuntimeWarning` when `reference == 0` under `mape`/`within_pct` (and did not validate non-finite inputs, `percentiles`, or tolerances); `evaluate_kpi` silently returned `passed = False` on `NaN`/`Inf`; `evaluate_parity_metric` allowed `inf` `margin`, `nan`/`inf` `tie_margin`, and invalid `confidence`/`assurance_threshold`/`cliffs_delta_threshold`. | Added explicit `ValueError` guards for all invalid/empty/non-finite/zero-reference cases in `error_metrics`, `evaluate_kpi` (including `ci` finiteness and ordering), and `evaluate_parity_metric`. |
| R2-4 | `report.py` — `agreement_table()` | Emitted duplicate `N < 30` cluster-bootstrap warnings inside a single call (2 per small-`N` table/subgroup). | Used `_SMALL_N_WARN_COLLECTOR` (`ContextVar`, thread-safe, respects caller `warnings.simplefilter("ignore")`) to consolidate into one warning per `agreement_table()` call (`N = lo-hi` across multiple small subgroups). |
| R2-5 | `design.py` | `bias_margin` and `loa_margin` silently returned `NaN` for `n < 2` and invalid `confidence` (and unvalidated `k`); `sample_size_paired_non_inferiority` raised uncaught `OverflowError` on `sigma = 1e200`; `sample_size_for_attrition` did not reject `bool`/`nan` `n_analyzable`. | Raised `ValueError` for invalid `n`, `confidence`, `k`, and `n_analyzable`; rewrote sample-size calculation using scaled `ratio = sigma_pair / gap` (or `sqrt(2*(1-rho))*(sigma/gap)`) with `OverflowError` -> `ValueError`, eliminating spurious overflow when `sigma` and `margin` share large scales. |
| R2-6 | `detection.py` — `detection_capability()` | Allowed `alpha + beta >= 1` (producing negative `x_c` and `x_d = inf`), non-finite `z_0`/`mu_0`, `bool`/`nan` `m`, and lacked finiteness guard in the bracket-doubling loop. | Added `alpha + beta < 1` (and `z_a + z_b > 0`), `z_0`, `mu_0`, and `m` validation; guarded `hi` expansion against overflow/`NaN`. |
| R2-7 | `aggressor.py` | `aggressor_metrics` reported misleading `false_alarm_rate = 0.0` when `n_gated == 0` (mathematically `0/0`); allowed `n_gated > n_total` when paired with negative `n_suppressed` summing to `n_total`; `evaluate_aggressor` silently coerced `None` in object arrays to `False`. | Changed `false_alarm_rate` to `float("nan")` when `n_gated == 0` (keeping `upper_bound = 1.0`, `total_false_alarm_rate = 0.0`, and `total_upper_bound` exact); enforced `0 <= n_gated, n_suppressed <= n_total`; rejected `None`/`NaN`/unconvertible values in object mask arrays. |
| R2-8 | `bayes.py` | `_validate_inputs` silently flattened 2D `diffs`/`subjects` and allowed `bool` `k`/`prior_scale`; `fit_bayesian_bland_altman` did not validate `draws`, `tune`, `target_accept`, or `prior_draws`; `summarize_bayesian_ba` deferred `hdi_prob` validation until after importing ArviZ, did not validate `family`/`k`, and computed `np.std(marginal, ddof=1)` without guarding `size == 1`. | Enforced 1D shape and `bool` rejection in `_validate_inputs`; added `_validate_sampler_args()` run before optional imports; moved `hdi_prob`/`family`/`k` checks before `_require_bayes()`; guarded single-draw `marginal` SD (`nan`, no `RuntimeWarning`). Note: `codes_for` already rejects `NaN`, `None`, `pd.NA`, `NaT`, and mixed unorderable subject IDs. |
| R2-9 | `variance.py`, `agreement.py`, `dominance.py` | `codes_for` treated `datetime64`/`timedelta64` `NaT` as a valid subject; `variance_components` did not reject non-finite `diff`; `bayesian_assurance` and `paired_cliffs_delta` allowed `margin = inf`; `exact_loa_ci` and `predecessor_power_prior` did not guard `bool`/`nan` `n` / `n_current_subjects`. | Added `np.isnat` check in `codes_for`, `np.all(np.isfinite(diff))` in `variance_components`, `math.isfinite(margin)` in `bayesian_assurance`/`paired_cliffs_delta`, and `bool`/`isfinite` guards on `n`/`n_current_subjects`. |

### Fuzzing & Independent Cross-Check Results (`tests/test_aggressor_round2.py`)

| Suite Component | Scope | Result |
|---|---|---|
| Randomized fuzzing (`seed = sum(map(ord, "agreekit-fuzz-r2"))`) | 120 ugly cases across 10 regimes (`1e-8`, `1e8`, mixed sign, discrete integer sensors, exact ties, heavy outliers, `m = [1, 1, 1, 50]`, `MS_between < MS_within`, negative correlation, identical devices) exercising **every public function in `agreekit.__all__`** plus `linear`/`power`/`turning_point`/`constant_cv` on positive `u` and `agreekit.bayes._validate_inputs` | **PASS** — zero uncaught `ZeroDivisionError`/`IndexError`/`TypeError`, zero silent `NaN`/`Inf`, all bounds valid (`lower <= upper`, `0 <= ICC <= 1`, `sigma >= 0`, `0 <= p <= 1`, `-1 <= delta <= 1`) |
| `variance_components` cross-check | Direct hand-coded unbalanced one-way ANOVA (`MS_between`, `MS_within`, `n0`, `var_between`, `var_mean`, `icc`) | Exact match (`rel <= 1e-12`) |
| `clopper_pearson_upper` & `zero_event_bound` cross-check | `scipy.stats.beta.ppf` across `conf in {0.90, 0.95, 0.99}`, `n in {1..100000}`, `k in {0, 1, 5}` | Exact match (`rel <= 1e-12`) |
| `paired_cliffs_delta` cross-check | Pure-Python paired dominance loop across `margin in {0.0, 0.25, 1.0}` (plus explicit distinction vs unpaired $O(n^2)$ all-pairs Cliff's delta: `1.0` vs `7/16 = 0.4375`) | Exact match (`abs <= 1e-15`) |
| `bayesian_assurance` cross-check | Direct Monte Carlo (`300,000` Student-$t$ posterior draws) for flat (`inf`) and informative priors, both `greater` and `less` | Within `4 * MC SE` |
| `breusch_pagan_test` cross-check | Direct normal-equations OLS auxiliary regression of $g = h^2 / \overline{h^2}$ on `[1, u]` (heteroscedastic alternative: exact `SS_reg / 2`; homoscedastic Gaussian null: agrees with Koenker `n * R^2`) | Exact match (`rel <= 1e-12`) |

### Deliberate Design Boundaries (Not Bugs)

1. **`variance_components` with `n_subjects == 1`:** Leaves `var_between = nan` and `var_mean = nan` because between-subject variance is unidentifiable from a single subject (`predecessor_power_prior` falls back to `1e6`).
2. **`variance_function.py` degenerate inputs:** `fit_variance_function` raises `ValueError` on zero-variance differences; `constant_cv` raises `RuntimeError` when any `u == 0`; negative variance extrapolation on `u_grid`/`u_floor` warns via `UserWarning` and returns `NaN` rather than clamping to an arbitrary floor.
3. **`aggressor_metrics` with `n_gated == 0`:** Returns `false_alarm_rate = nan` (undefined `0/0`) alongside `upper_bound = 1.0`, `total_false_alarm_rate = 0.0`, and `total_upper_bound = zero_event_bound(n_total)`.
4. **`paired_cliffs_delta` semantics:** Computes paired matched-index ordinal dominance ($\frac{1}{n}\sum_i \mathbb{I}(a_i - b_i > \tau) - \mathbb{I}(a_i - b_i < -\tau)$), not the unpaired two-sample $O(n^2)$ statistic.
5. **Pooled excess kurtosis diagnostic:** `bland_altman` computes pooled sample excess kurtosis (`n >= 20`, unadjusted for clustering); heteroscedasticity or bimodal mixtures can also exceed `3.0`.
6. **Sadler (2019) mean-axis coupling:** `sadler_bland_altman(..., u_axis="mean")` induces proportional bias when `sigma_Y >> sigma_X` (compare against `u_axis="reference"` when a low-error reference exists).
7. **Classification `by=` warnings:** Unlike `agreement_table`, `classification_table` emits one `N < 30` warning per small-`N` subgroup.
8. **Constant differences in `agreekit.bayes`:** Raises `ValueError` when `prior_scale=None` (empirical SD is `0`), and allows building the model when an explicit finite positive `prior_scale` is supplied.
