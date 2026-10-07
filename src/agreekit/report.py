"""One tidy table of agreement estimands, optionally by subgroup."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from .agreement import bland_altman
from .bootstrap import cluster_bootstrap
from .design import Z_95
from .variance import codes_for


def percentile_label(p: float) -> str:
    return f"abs_error_p{p * 100:g}"


def error_metrics(
    diff: np.ndarray,
    reference: np.ndarray | None = None,
    *,
    percentiles: Sequence[float] = (),
    mape: bool = False,
    within: Sequence[float] = (),
    within_pct: Sequence[float] = (),
) -> dict[str, float]:
    """Error-magnitude summaries. RMSE is the quantity regulators call Arms.

    `within` gives absolute tolerances (the share of samples within +/- 5 bpm);
    `within_pct` gives tolerances as a percentage of the reference value. Those
    and `mape` need `reference`.
    """
    absolute = np.abs(diff)
    out = {"rmse": math.sqrt(float(np.mean(diff**2))), "mae": float(absolute.mean())}
    for p, value in zip(percentiles, np.quantile(absolute, percentiles) if percentiles else ()):
        out[percentile_label(p)] = float(value)
    for tolerance in within:
        out[f"within_{tolerance:g}"] = float(np.mean(absolute <= tolerance))
    if mape or within_pct:
        if reference is None:
            raise ValueError("mape and within_pct need the reference values")
        relative = 100 * absolute / np.abs(reference)
        if mape:
            out["mape"] = float(relative.mean())
        for tolerance in within_pct:
            out[f"within_{tolerance:g}pct"] = float(np.mean(relative <= tolerance))
    return out


def _one_group(diff, reference, subject, metric_options, k, confidence, n_boot, seed) -> pd.DataFrame:
    ba = bland_altman(diff, subject, k=k, confidence=confidence, n_boot=n_boot, seed=seed)
    vc = ba.components
    clustered = vc.n_obs > vc.n_subjects
    bias_method = "t, clustered SE" if clustered else "t"
    rows = [
        ("bias", ba.bias, *ba.bias_ci, bias_method),
        ("loa_lower", ba.loa_lower, *ba.loa_lower_ci, ba.loa_ci_method),
        ("loa_upper", ba.loa_upper, *ba.loa_upper_ci, ba.loa_ci_method),
        ("sd_total", ba.sd, np.nan, np.nan, ""),
        ("sd_between", math.sqrt(vc.var_between), np.nan, np.nan, ""),
        ("sd_within", math.sqrt(vc.var_within), np.nan, np.nan, ""),
    ]

    def metrics(pairs: np.ndarray, _codes=None) -> dict[str, float]:
        return error_metrics(pairs[:, 0], pairs[:, 1], **metric_options)

    pairs = np.column_stack([diff, reference])
    boot = cluster_bootstrap(
        pairs, codes_for(subject, diff.size), metrics,
        n_boot=n_boot, confidence=confidence, seed=seed,
    )
    for name, value in metrics(pairs).items():
        rows.append((name, value, *boot[name], "cluster bootstrap"))

    table = pd.DataFrame(rows, columns=["estimand", "estimate", "ci_low", "ci_high", "ci_method"])
    table.insert(0, "n_effective", vc.n_effective)
    table.insert(0, "n_obs", vc.n_obs)
    table.insert(0, "n_subjects", vc.n_subjects)
    return table


def split_by(
    data: pd.DataFrame,
    by: str | list[str] | None,
    subject: str | None,
    min_subjects: int,
    analyse: Callable[[pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    """Run `analyse` overall or per subgroup, skipping subgroups with too few subjects."""
    by = [by] if isinstance(by, str) else list(by or [])

    def enough(frame: pd.DataFrame) -> bool:
        return (frame[subject].nunique() if subject else len(frame)) >= min_subjects

    if not by:
        if not enough(data):
            raise ValueError(f"fewer than {min_subjects} subjects")
        return analyse(data)

    pieces, skipped = [], 0
    for key, frame in data.groupby(by, observed=True, sort=True):
        if not enough(frame):
            skipped += 1
            continue
        result = analyse(frame)
        key = key if isinstance(key, tuple) else (key,)
        for column, value in reversed(list(zip(by, key))):
            result.insert(0, column, value)
        pieces.append(result)
    if skipped:
        warnings.warn(
            f"{skipped} subgroup(s) skipped for having fewer than {min_subjects} subjects",
            stacklevel=3,
        )
    if not pieces:
        raise ValueError(f"no subgroup has at least {min_subjects} subjects")
    return pd.concat(pieces, ignore_index=True)


def agreement_table(
    data: pd.DataFrame,
    *,
    device: str,
    reference: str,
    subject: str | None = None,
    by: str | list[str] | None = None,
    percentiles: Sequence[float] = (0.5, 0.9, 0.95),
    mape: bool = False,
    within: Sequence[float] = (),
    within_pct: Sequence[float] = (),
    k: float = Z_95,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    min_subjects: int = 5,
) -> pd.DataFrame:
    """Agreement between `device` and `reference`, one row per estimand.

    Differences are device - reference. Rows missing either value are dropped.
    `subject` names the column identifying who each paired sample came from;
    leave it out only when every row is a different person. `by` splits the
    analysis into subgroups, and any subgroup with fewer than `min_subjects`
    subjects is skipped with a warning rather than reported.

    Optional error summaries: `mape` (mean absolute percentage error),
    `within` (share of samples within each absolute tolerance), and
    `within_pct` (share within each percentage of the reference value).
    """
    data = data.dropna(subset=[device, reference])
    metric_options = {
        "percentiles": tuple(percentiles), "mape": mape,
        "within": tuple(within), "within_pct": tuple(within_pct),
    }

    def analyse(frame: pd.DataFrame) -> pd.DataFrame:
        ids = frame[subject].to_numpy() if subject else None
        reference_values = frame[reference].to_numpy(dtype=float)
        diff = frame[device].to_numpy(dtype=float) - reference_values
        return _one_group(diff, reference_values, ids, metric_options, k, confidence, n_boot, seed)

    return split_by(data, by, subject, min_subjects, analyse)


def methods_text(table: pd.DataFrame, *, k: float = Z_95, confidence: float = 0.95, n_boot: int = 2000) -> str:
    """A methods paragraph describing how the numbers in `table` were computed."""
    level = f"{confidence * 100:g}%"
    clustered = bool((table["n_obs"] > table["n_subjects"]).any())
    parts = [
        ("Agreement was assessed on the paired differences (device minus reference). "
        f"Bias is the mean difference, and limits of agreement are bias ± {k:.2f} SD "
        "(Bland & Altman, 1986).")
    ]
    if clustered:
        parts.append(
            "Because subjects contributed multiple paired samples, the SD of the differences "
            "combined between- and within-subject variance from a one-way random-effects ANOVA "
            f"(Bland & Altman, 2007), and the {level} confidence interval for the bias used a "
            "standard error that accounts for clustering within subject. "
            f"Confidence intervals for the limits of agreement, RMSE, mean absolute error, and "
            f"absolute-error percentiles are percentile intervals from {n_boot:,} bootstrap "
            "resamples of subjects."
        )
    else:
        parts.append(
            f"The {level} confidence intervals for the limits of agreement are exact, from the "
            "non-central t distribution (Carkeet, 2015). Confidence intervals for RMSE, mean "
            f"absolute error, and absolute-error percentiles are percentile intervals from "
            f"{n_boot:,} bootstrap resamples."
        )
    return " ".join(parts)
