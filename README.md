<div align="center">

<h1>agreekit</h1>

<p>Agreement statistics for measurement-validation studies, with repeated measures handled properly.</p>

<p>
  <a href="https://pypi.org/project/agreekit/"><img src="https://img.shields.io/pypi/v/agreekit?style=flat-square&color=0071E3" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=flat-square" alt="License: MIT" /></a>
  <a href="https://openwearablevalidation.org"><img src="https://img.shields.io/badge/Open_Wearable_Validation-Analysis_Counterpart-6366F1?style=flat-square" alt="Open Wearable Validation" /></a>
</p>

</div>

The analysis you run to show a wearable, sensor, or algorithm is accurate enough. It is the analysis counterpart to [Open Wearable Validation](https://openwearablevalidation.org): its Protocol Studio sizes a study for a stated precision, and `agreekit` reports the precision the study achieved on the same estimands.

## Why Repeated Measures Matter

Validation studies usually collect several paired samples per subject. Analysing those rows as if they were independent is the most common error in published validation work—ignoring within-subject correlation makes every interval far too narrow (in simulation, naive bias intervals cover ~55% instead of 95%). `agreekit` takes `subject` as a first-class input via one-way random-effects ANOVA and subject-level cluster bootstrap, reporting `n_effective` alongside `n_subjects` and `n_obs` so both intervals and downstream sample-size calculations stay honest.

## Install

```sh
pip install agreekit
pip install "agreekit[bayes]"  # optional Bayesian assurance & diagnostics (PyMC/ArviZ)
pip install "agreekit[viz]"    # optional Plotly visualization helpers
```

For the latest unreleased changes or local development:

```sh
# Latest from GitHub
pip install git+https://github.com/ross-wilkinson/agreekit

# Editable dev install
git clone https://github.com/ross-wilkinson/agreekit.git
cd agreekit
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
import pandas as pd
import agreekit as ak

rng = np.random.default_rng(42)
n_subjects, reps = 20, 5
subject = np.repeat([f"S{i:02d}" for i in range(n_subjects)], reps)
skin_tone = np.repeat(["light", "dark"], (n_subjects // 2) * reps)
sao2 = rng.uniform(75, 100, n_subjects * reps)
subj_offset = rng.normal(0.4, 1.1, n_subjects)[np.repeat(np.arange(n_subjects), reps)]
spo2 = sao2 + subj_offset + rng.normal(0, 0.8, n_subjects * reps)

data = pd.DataFrame(
    {"subject_id": subject, "skin_tone": skin_tone, "spo2": spo2, "sao2": sao2}
)

table = ak.agreement_table(
    data,
    device="spo2",
    reference="sao2",
    subject="subject_id",
    by="skin_tone",          # optional subgroups
)
print(table)
print(ak.methods_text(table))
```

Each row of `table` reports `estimate`, `ci_low`, `ci_high`, `ci_method`, `n_subjects`, `n_obs`, and `n_effective` (the number of independent observations that would pin down the bias equally well—the number to take back to a sample-size calculation). Subgroups with fewer than `min_subjects` subjects (default `5`) are skipped with a warning rather than reported.

### By Measurement Type

**SpO2.** `rmse` is $A_\text{rms}$. Split by skin tone and saturation band with `by`. A threshold call such as occult hypoxemia is a binary outcome: build boolean columns and pass them to `classification_table`.

**Heart rate.** Add conventional absolute and relative tolerance metrics (samples must already be time-aligned between device and reference):

```python
ak.agreement_table(
    data,
    device="watch",
    reference="ecg",
    subject="subject_id",
    by="activity",
    mape=True,
    within=(5,),
    within_pct=(10,),
)
```

`mape` is mean absolute percentage error, `within_5` is the share of samples within ±5 bpm, and `within_10pct` is the share within 10% of the reference.

**Sleep stages.** Epoch labels are categorical; `average="subject"` weights every subject equally (the sleep-validation convention), while `"pooled"` weights every epoch equally:

```python
ak.classification_table(
    epochs,
    device="watch_stage",
    reference="psg_stage",
    subject="subject_id",
    labels=["wake", "light", "deep", "rem"],
    average="subject",
)
ak.confusion_matrix(epochs, device="watch_stage", reference="psg_stage", normalize=True)
```

This reports accuracy, Cohen's $\kappa$, and per-stage sensitivity, specificity, and positive predictive value with subject-bootstrap intervals. Nightly continuous summaries (e.g., total sleep time or minutes per stage) go through `agreement_table` with one row per night.

## What It Covers

### `agreement_table` Estimands

| Estimand | Interval / Estimation Method |
| :--- | :--- |
| `bias` | $t$ interval; standard error accounts for clustering within subject |
| `loa_lower`, `loa_upper` | Exact non-central $t$ (Carkeet 2015) with 1 sample/subject; subject cluster bootstrap otherwise |
| `sd_total`, `sd_between`, `sd_within` | Point estimates from one-way random-effects ANOVA (Bland & Altman 2007) |
| `rmse` ($A_\text{rms}$), `mae` | Subject cluster bootstrap |
| `abs_error_p50`, `p90`, `p95` | Subject cluster bootstrap |

### Lower-Level & Specialized APIs

| Domain | Functions | What It Does |
| :--- | :--- | :--- |
| **Bland-Altman & Variance** | `bland_altman`, `exact_loa_ci`, `variance_components`, `cluster_bootstrap` | Cluster-aware bias/LoA, exact non-central $t$ CIs, ANOVA variance decomposition ($n_\text{eff}$, ICC) |
| **Heteroscedastic LoA & LoD** | `sadler_bland_altman`, `fit_variance_function`, `breusch_pagan_test`, `detection_capability` | Variance-function generalized Bland-Altman (Sadler 2018, 2019), censoring floor, ISO 11843-1 detection limits |
| **Categorical Agreement** | `classification_table`, `confusion_matrix` | Subject- or epoch-weighted accuracy, $\kappa$, sensitivity, specificity, PPV with cluster bootstrap |
| **Equivalence & Non-Inferiority** | `tost`, `bayesian_assurance`, `predecessor_power_prior`, `paired_cliffs_delta` | Clustered TOST, conjugate Bayesian assurance, guarded power priors, paired ordinal dominance |
| **Study Sizing & Safety** | `bias_margin`, `loa_margin`, `sample_size_paired_non_inferiority`, `aggressor_metrics`, `zero_event_bound` | Planned precision margins, paired non-inferiority sample sizing, Clopper-Pearson zero-event bounds |

## Verification & Known Limitations

### Verification

- **Variance components & intervals:** Checked against hand calculations and known-variance simulations. Exact LoA intervals achieve 95% coverage in simulation; clustering-aware bias intervals achieve 95% coverage vs. ~55% when rows are treated as independent.
- **Published benchmarks:** `exact_loa_ci` reproduces Table 1 coefficients and the worked example in Carkeet (2015) to the four printed decimals. The repeated-measures method reproduces Bland & Altman (2007) to six or more significant figures (which revealed a one-row shift in the printed subject labels for three subjects in Table 1; see [PAPERS.md](PAPERS.md)).
- **Precision sizing parity:** `bias_margin` and `loa_margin` are verified against the Validation Study Designer's SciPy-generated fixtures when that repository sits alongside.

```sh
pytest               # full suite (~30 s)
pytest -m "not slow" # skip simulation coverage checks
```

### Known Limitations

- Subject-bootstrap intervals on the limits of agreement run slightly under nominal at small sample sizes (~90% coverage at 40 subjects in simulation). An analytic repeated-measures LoA interval (Zou 2013) is not yet implemented.
- `agreement_table` assumes constant bias and spread across the measurement range; use `sadler_bland_altman` and `breusch_pagan_test` when variance depends on magnitude.
- No mixed-effects or Bayesian hierarchical models, and no built-in plotting helpers.

## Contributing

Contributions are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, style checks, and pull-request guidelines.
For a concise overview of the statistical methods and design, see the [JOSS Paper Draft](paper/paper.md).

## References

- Bland JM, Altman DG (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *Lancet* 1(8476):307-310.
- Bland JM, Altman DG (2007). Agreement between methods of measurement with multiple observations per individual. *J Biopharm Stat* 17(4):571-582.
- Carkeet A (2015). Exact parametric confidence intervals for Bland-Altman limits of agreement. *Optom Vis Sci* 92(3):e71-e80.
- Sadler WA (2018). Variance functions for precision profiles (VFP software).
- Sadler WA (2019). Using the variance function to generalize Bland-Altman analysis. *Ann Clin Biochem* 56(2):198-203.
- ISO 11843-1:1997. Capability of detection — Part 1: Terms and definitions.

Copies of the core Bland-Altman and Carkeet papers are kept untracked; see [PAPERS.md](https://github.com/ross-wilkinson/agreekit/blob/main/PAPERS.md) for verification notes.
