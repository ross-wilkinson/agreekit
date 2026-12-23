"""Agreement for categorical outputs: sleep stages, detected events, threshold calls.

Each row is one scored unit (a 30-second sleep epoch, a rhythm window) with the
device's label and the reference label. Every metric here is a function of the
confusion matrix, so the analysis builds one confusion matrix per subject and
works from those: point estimates combine them, and intervals come from
resampling subjects.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .bootstrap import _warn_small_n_bootstrap
from .report import split_by
from .variance import codes_for

PER_CLASS = ("sensitivity", "specificity", "ppv")


def confusion_matrix(
    data: pd.DataFrame, *, device: str, reference: str, labels: Sequence | None = None,
    normalize: bool = False,
) -> pd.DataFrame:
    """Counts with the reference label in rows and the device label in columns.

    `normalize=True` divides each row by its total, so the diagonal reads as
    sensitivity and each row shows where that reference class was sent.
    """
    data = data.dropna(subset=[device, reference])
    labels = list(labels) if labels is not None else _all_labels(data, device, reference)
    table = pd.crosstab(
        pd.Categorical(data[reference], categories=labels),
        pd.Categorical(data[device], categories=labels),
        dropna=False,
    )
    table.index.name, table.columns.name = "reference", "device"
    if normalize:
        table = table.div(table.sum(axis=1), axis=0)
    return table


def _all_labels(data: pd.DataFrame, device: str, reference: str) -> list:
    return sorted(pd.unique(pd.concat([data[device], data[reference]])))


def _metrics(matrix: np.ndarray) -> np.ndarray:
    """Metrics from confusion matrices of shape (..., K, K): reference rows, device columns.

    Returns (..., 2 + 3K): accuracy, kappa, then sensitivity, specificity, and
    PPV for each class. Undefined ratios (a class that never occurs) are NaN.
    """
    matrix = matrix.astype(float)
    total = matrix.sum(axis=(-2, -1))
    hit = np.diagonal(matrix, axis1=-2, axis2=-1)
    in_reference, in_device = matrix.sum(axis=-1), matrix.sum(axis=-2)
    correct_rejection = total[..., None] - in_reference - in_device + hit
    with np.errstate(divide="ignore", invalid="ignore"):
        observed = hit.sum(axis=-1) / total
        expected = (in_reference * in_device).sum(axis=-1) / total**2
        kappa = (observed - expected) / (1 - expected)
        sensitivity = hit / in_reference
        specificity = correct_rejection / (total[..., None] - in_reference)
        ppv = hit / in_device
    overall = np.stack([observed, kappa], axis=-1)
    return np.concatenate([overall, sensitivity, specificity, ppv], axis=-1)


def _weighted_nanmean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Mean over subjects of (S, M) values under (B, S) weights, ignoring NaNs."""
    valid = ~np.isnan(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ np.where(valid, values, 0.0)) / (weights @ valid.astype(float))


def _one_group(device, reference, subject, labels, average, confidence, n_boot, seed) -> pd.DataFrame:
    k = len(labels)
    position = {label: i for i, label in enumerate(labels)}
    row = np.array([position[v] for v in reference])
    column = np.array([position[v] for v in device])
    codes = codes_for(subject, row.size)
    n_subjects = int(codes.max()) + 1
    _warn_small_n_bootstrap(n_subjects, stacklevel=5)

    per_subject = np.zeros((n_subjects, k, k))
    np.add.at(per_subject, (codes, row, column), 1)

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_subjects, np.full(n_subjects, 1 / n_subjects), size=n_boot).astype(float)
    if average == "pooled":
        estimate = _metrics(per_subject.sum(axis=0))
        draws = _metrics(np.einsum("bs,sij->bij", weights, per_subject))
    else:
        by_subject = _metrics(per_subject)
        estimate = _weighted_nanmean(by_subject, np.ones((1, n_subjects)))[0]
        draws = _weighted_nanmean(by_subject, weights)

    tail = (1 - confidence) / 2
    with warnings.catch_warnings():
        # A class absent from the reference has no sensitivity in any resample.
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanquantile(draws, [tail, 1 - tail], axis=0)
    names = [("accuracy", ""), ("kappa", "")] + [(m, label) for m in PER_CLASS for label in labels]
    table = pd.DataFrame(names, columns=["estimand", "label"])
    table["estimate"], table["ci_low"], table["ci_high"] = estimate, low, high
    table["ci_method"] = "cluster bootstrap"
    table.insert(0, "n_obs", row.size)
    table.insert(0, "n_subjects", n_subjects)
    return table


def classification_table(
    data: pd.DataFrame,
    *,
    device: str,
    reference: str,
    subject: str | None = None,
    by: str | list[str] | None = None,
    labels: Sequence | None = None,
    average: str = "pooled",
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    min_subjects: int = 5,
) -> pd.DataFrame:
    """Agreement between categorical `device` and `reference` labels.

    Reports accuracy and Cohen's kappa overall, and sensitivity, specificity,
    and positive predictive value for each label, with intervals from
    resampling subjects.

    `average="pooled"` combines every subject's units into one confusion
    matrix, so subjects with more units count for more. `average="subject"`
    computes each metric per subject and averages those, so every subject
    counts equally; this is the convention in sleep-staging validation. A
    subject with no units of a class does not contribute to that class's
    sensitivity.

    For a binary outcome, pass boolean columns: sensitivity for `True` and
    specificity for `True` are the usual pair.
    """
    if average not in ("pooled", "subject"):
        raise ValueError('average must be "pooled" or "subject"')
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if (
        isinstance(min_subjects, bool)
        or not isinstance(min_subjects, (int, np.integer))
        or min_subjects < 1
    ):
        raise ValueError("min_subjects must be at least 1")
    data = data.dropna(subset=[device, reference])
    labels = list(labels) if labels is not None else _all_labels(data, device, reference)
    if not labels:
        raise ValueError("labels cannot be empty")
    unknown = set(pd.unique(pd.concat([data[device], data[reference]]))) - set(labels)
    if unknown:
        raise ValueError(f"{len(unknown)} value(s) in the data are not in `labels`")

    def analyse(frame: pd.DataFrame) -> pd.DataFrame:
        ids = frame[subject].to_numpy() if subject else None
        return _one_group(
            frame[device].to_numpy(), frame[reference].to_numpy(), ids,
            labels, average, confidence, n_boot, seed,
        )

    return split_by(data, by, subject, min_subjects, analyse)
