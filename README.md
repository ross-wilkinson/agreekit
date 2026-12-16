# agreekit

Agreement statistics for measurement-validation studies: the analysis you run
to show a wearable, sensor, or algorithm is accurate enough.

Validation studies usually take several paired samples from each subject.
Analysing those rows as if they were independent is the most common error in
published validation work, and it makes every interval too narrow. agreekit
takes the subject column as a first-class input and gets the intervals right.

It is the analysis counterpart to
[Open Wearable Validation](https://openwearablevalidation.org): its Protocol
Studio sizes a study for a stated precision, and agreekit reports the precision
the study achieved, on the same estimands.

## Install

```sh
pip install agreekit
```

For the latest unreleased changes, install from GitHub instead:
`pip install git+https://github.com/ross-wilkinson/agreekit`.

To work on agreekit itself, clone the repository and run
`pip install -e ".[dev]"`.

## Use

```python
import agreekit as ak

table = ak.agreement_table(
    data,
    device="spo2",
    reference="sao2",
    subject="subject_id",
    by="skin_tone",          # optional subgroups
)
print(ak.methods_text(table))
```

`agreement_table` returns one row per estimand, with `estimate`, `ci_low`,
`ci_high`, and the method used for the interval:

| Estimand | Interval |
|---|---|
| `bias` | t interval; standard error accounts for clustering within subject |
| `loa_lower`, `loa_upper` | exact (non-central t) with one sample per subject; subject bootstrap otherwise |
| `sd_total`, `sd_between`, `sd_within` | point estimates from a one-way random-effects ANOVA |
| `rmse` (Arms), `mae` | subject bootstrap |
| `abs_error_p50`, `p90`, `p95` | subject bootstrap |

Each row also carries `n_subjects`, `n_obs`, and `n_effective`: the number of
independent observations that would pin down the bias equally well. That last
number is the one to take back to a sample-size calculation.

Subgroups with fewer than `min_subjects` subjects (default 5) are skipped with
a warning rather than reported.

## By measurement type

**SpO2.** `rmse` is Arms. Split by skin tone and saturation band with `by`.
A threshold call such as occult hypoxemia is a binary outcome: build the
boolean columns and use `classification_table`.

**Heart rate.** Add the conventional reporting metrics:

```python
ak.agreement_table(data, device="watch", reference="ecg", subject="subject_id",
                   by="activity", mape=True, within=(5,), within_pct=(10,))
```

`mape` is mean absolute percentage error; `within_5` is the share of samples
within 5 bpm; `within_10pct` is the share within 10% of the reference. Samples
must already be time-aligned between device and reference.

**Sleep stages.** Epoch labels are categorical:

```python
ak.classification_table(epochs, device="watch_stage", reference="psg_stage",
                        subject="subject_id", labels=["wake", "light", "deep", "rem"],
                        average="subject")
ak.confusion_matrix(epochs, device="watch_stage", reference="psg_stage", normalize=True)
```

This reports accuracy, Cohen's kappa, and per-stage sensitivity, specificity,
and positive predictive value, with intervals from resampling subjects.
`average="subject"` weights every subject equally (the sleep-validation
convention); `"pooled"` weights every epoch equally. Nightly summaries such as
total sleep time or minutes in each stage are continuous, so they go through
`agreement_table` with one row per night.

Lower-level pieces are available directly: `bland_altman`, `tost`,
`variance_components`, `cluster_bootstrap`, `bias_margin`, `loa_margin`.

## How the numbers are verified

- Variance components are checked against a hand calculation and against
  simulated data with known variances.
- The exact limits-of-agreement interval is checked by simulation to cover the
  true limit 95% of the time.
- The clustering-aware interval on the bias covers 95% in simulation. Treating
  the same rows as independent covers about 55%.
- `bias_margin` and `loa_margin` are tested against the Validation Study
  Designer's SciPy-generated fixtures when that repository sits alongside.
- The exact interval reproduces the coefficients in Carkeet (2015), Table 1,
  to the four decimals printed, and that paper's worked example.
- The repeated-measures method reproduces the worked example in Bland and
  Altman (2007) to six or more significant figures. Doing so showed that the
  subject labels in that paper's Table 1 are shifted by one row for three
  subjects; see [PAPERS.md](https://github.com/ross-wilkinson/agreekit/blob/main/PAPERS.md).

```sh
pytest               # everything, about 30 s
pytest -m "not slow" # skip the simulation checks
```

## Known limitations

- The subject-bootstrap interval on the limits of agreement runs a little under
  nominal with few subjects (about 90% coverage at 40 subjects in simulation).
  An analytic interval for the repeated-measures case (Zou 2013) is not yet
  implemented.
- The model assumes the bias and spread do not depend on the size of the
  measurement. There is no check for that yet, and no regression-based limits.
- No mixed-effects or Bayesian models, and no plots.

## References

- Bland JM, Altman DG (1986). Statistical methods for assessing agreement
  between two methods of clinical measurement. *Lancet* 1(8476):307-310.
- Bland JM, Altman DG (2007). Agreement between methods of measurement with
  multiple observations per individual. *J Biopharm Stat* 17(4):571-582.
- Carkeet A (2015). Exact parametric confidence intervals for Bland-Altman
  limits of agreement. *Optom Vis Sci* 92(3):e71-e80.

Copies of these are kept untracked; [PAPERS.md](https://github.com/ross-wilkinson/agreekit/blob/main/PAPERS.md) lists them.
