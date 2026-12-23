"""One tidy table of agreement estimands, optionally by subgroup."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats

from .agreement import bayesian_assurance, bland_altman
from .bootstrap import _SMALL_N_WARN_COLLECTOR, _warn_small_n_bootstrap, cluster_bootstrap
from .design import Z_95
from .dominance import paired_cliffs_delta
from .variance import codes_for, variance_components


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
    diff = np.asarray(diff, dtype=float)
    if diff.ndim != 1:
        raise ValueError("diff must be 1-dimensional")
    if diff.size == 0:
        raise ValueError("diff cannot be empty")
    if not np.all(np.isfinite(diff)):
        raise ValueError("diff contains missing or non-finite values; drop them before calling")
    pcts = tuple(percentiles)
    for p in pcts:
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError("percentiles must be finite values in [0, 1]")
    for tolerance in within:
        if not (math.isfinite(tolerance) and tolerance >= 0.0):
            raise ValueError("within tolerances must be finite and non-negative")
    absolute = np.abs(diff)
    out = {"rmse": math.sqrt(float(np.mean(diff**2))), "mae": float(absolute.mean())}
    for p, value in zip(pcts, np.quantile(absolute, pcts) if pcts else ()):
        out[percentile_label(p)] = float(value)
    for tolerance in within:
        out[f"within_{tolerance:g}"] = float(np.mean(absolute <= tolerance))
    if mape or within_pct:
        if reference is None:
            raise ValueError("mape and within_pct need the reference values")
        ref = np.asarray(reference, dtype=float)
        if ref.shape != diff.shape:
            raise ValueError("reference must have the same shape as diff")
        if not np.all(np.isfinite(ref)):
            raise ValueError(
                "reference contains missing or non-finite values; drop them before calling"
            )
        if np.any(ref == 0.0):
            raise ValueError(
                "reference contains zero values; mape and within_pct are undefined when reference == 0"
            )
        for tolerance in within_pct:
            if not (math.isfinite(tolerance) and tolerance >= 0.0):
                raise ValueError("within_pct tolerances must be finite and non-negative")
        relative = 100 * absolute / np.abs(ref)
        if mape:
            out["mape"] = float(relative.mean())
        for tolerance in within_pct:
            out[f"within_{tolerance:g}pct"] = float(np.mean(relative <= tolerance))
    return out


def _one_group(
    diff, reference, subject, metric_options, k, confidence, n_boot, seed
) -> pd.DataFrame:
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
        pairs,
        codes_for(subject, diff.size),
        metrics,
        n_boot=n_boot,
        confidence=confidence,
        seed=seed,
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
        "percentiles": tuple(percentiles),
        "mape": mape,
        "within": tuple(within),
        "within_pct": tuple(within_pct),
    }

    def analyse(frame: pd.DataFrame) -> pd.DataFrame:
        ids = frame[subject].to_numpy() if subject else None
        reference_values = frame[reference].to_numpy(dtype=float)
        diff = frame[device].to_numpy(dtype=float) - reference_values
        return _one_group(diff, reference_values, ids, metric_options, k, confidence, n_boot, seed)

    collector: list[int] = []
    token = _SMALL_N_WARN_COLLECTOR.set(collector)
    try:
        table = split_by(data, by, subject, min_subjects, analyse)
    finally:
        _SMALL_N_WARN_COLLECTOR.reset(token)
    if collector:
        unique_ns = sorted(set(collector))
        if len(unique_ns) == 1:
            _warn_small_n_bootstrap(unique_ns[0], stacklevel=3)
        else:
            warnings.warn(
                f"Percentile cluster bootstrap with N = {unique_ns[0]}-{unique_ns[-1]} subjects "
                "(< 30) across multiple subgroups substantially undercovers variance components "
                "and LoA on the optimistic/outer side (73-86% empirical coverage at N = 8-20 in "
                "Case Study 1). Consider agreekit[bayes] (fit_bayesian_bland_altman) or Carkeet "
                "exact_loa_ci where applicable.",
                UserWarning,
                stacklevel=2,
            )
    return table


def methods_text(
    table: pd.DataFrame, *, k: float = Z_95, confidence: float = 0.95, n_boot: int = 2000
) -> str:
    """A methods paragraph describing how the numbers in `table` were computed."""
    level = f"{confidence * 100:g}%"
    clustered = bool((table["n_obs"] > table["n_subjects"]).any())
    parts = [
        (
            "Agreement was assessed on the paired differences (device minus reference). "
            f"Bias is the mean difference, and limits of agreement are bias ± {k:.2f} SD "
            "(Bland & Altman, 1986)."
        )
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


# -- 4-Quadrant Commercial Launch Readiness Scorecard ---------------------


class Quadrant(str, Enum):
    """The 4 commercial launch readiness quadrants.

    GREEN_GO:           Passes Gate 1 (Absolute) & Gate 2 (Parity)
    AMBER_PARITY_RISK:   Passes Gate 1 (Absolute) & Fails Gate 2 (Parity)
    AMBER_QUALITY_DEBT:  Fails Gate 1 (Absolute) & Passes Gate 2 (Parity)
    RED_NOGO:           Fails Gate 1 (Absolute) & Fails Gate 2 (Parity)
    """

    GREEN_GO = "GREEN_GO"
    AMBER_PARITY_RISK = "AMBER_PARITY_RISK"
    AMBER_QUALITY_DEBT = "AMBER_QUALITY_DEBT"
    RED_NOGO = "RED_NOGO"


@dataclass(frozen=True)
class KpiResult:
    name: str
    value: float
    threshold: float
    operator: str = ">="
    ci: tuple[float, float] | None = None
    passed: bool = True
    priority: str = "critical"
    unit: str = ""


@dataclass(frozen=True)
class ParityMetricResult:
    name: str
    diff_mean: float
    margin: float
    ci: tuple[float, float]
    frequentist_passed: bool
    assurance: float
    assurance_passed: bool
    cliffs_delta: float
    cliffs_delta_passed: bool
    passed: bool
    tie_margin: float = 0.0
    assurance_threshold: float = 0.90
    cliffs_delta_threshold: float = -0.20
    unit: str = ""
    higher_is_better: bool = True


@dataclass(frozen=True)
class GateResult:
    passed: bool
    status: str
    metrics: list[KpiResult] | list[ParityMetricResult]


@dataclass(frozen=True)
class LaunchScorecard:
    quadrant: Quadrant
    gate1: GateResult
    gate2: GateResult
    n_enrolled: int | None = None
    n_analyzable: int | None = None
    attrition_yield: float | None = None
    title: str = "COMMERCIAL LAUNCH READINESS SCORECARD"

    @property
    def status_label(self) -> str:
        if self.quadrant == Quadrant.GREEN_GO:
            return "🟢 APPROVED (Quadrant 1: Green Go)"
        elif self.quadrant == Quadrant.AMBER_PARITY_RISK:
            return "🟡 CAUTION (Quadrant 2: Amber Parity Risk)"
        elif self.quadrant == Quadrant.AMBER_QUALITY_DEBT:
            return "🟡 CAUTION (Quadrant 3: Amber Quality Debt)"
        else:
            return "🔴 NO-GO (Quadrant 4: Red Light)"

    def to_markdown(self) -> str:
        """Formats the scorecard into an executive briefing table in markdown."""
        sep = "=" * 60
        lines = [
            sep,
            f"{self.title:^60}",
            sep,
            f"OVERALL LAUNCH STATUS: {self.status_label}\n",
        ]

        # Gate 1
        g1_icon = "🟢 PASS" if self.gate1.passed else "🔴 FAIL"
        lines.append(f"GATE 1: ABSOLUTE PERFORMANCE (vs. Reference)       {g1_icon}")
        m1 = self.gate1.metrics
        for i, m in enumerate(m1):
            is_last = i == len(m1) - 1
            prefix = "  └─ " if is_last else "  ├─ "
            check = "✓" if m.passed else "✗"
            unit_str = f" {m.unit}" if getattr(m, "unit", "") else ""
            if getattr(m, "ci", None) is not None:
                ci_str = f" [{m.ci[0]:.2f}, {m.ci[1]:.2f}]"
            else:
                ci_str = ""
            adv_str = " (Advisory)" if getattr(m, "priority", "critical") != "critical" else ""
            lines.append(
                f"{prefix}{m.name}: {m.value:.2f}{unit_str}{ci_str} "
                f"{check} (KPI {m.operator} {m.threshold:.2f}{unit_str}){adv_str}"
            )
        lines.append("")

        # Gate 2
        g2_icon = "🟢 PASS" if self.gate2.passed else "🔴 FAIL"
        lines.append(f"GATE 2: PREDECESSOR PARITY (vs. Legacy Device)     {g2_icon}")
        m2 = self.gate2.metrics
        for i, m in enumerate(m2):
            is_last = i == len(m2) - 1
            p1_prefix = "  ├─ "
            p2_prefix = "  ├─ "
            p3_prefix = "  └─ " if is_last else "  ├─ "
            unit_str = f" {m.unit}" if getattr(m, "unit", "") else ""
            tau_str = f" (τ = {m.tie_margin:g}{unit_str})" if m.tie_margin > 0 else ""

            if getattr(m, "higher_is_better", True):
                # Frequentist
                f_check = "✓" if m.frequentist_passed else "✗"
                lines.append(
                    f"{p1_prefix}Frequentist Lower Bound: {m.name} Δ = {m.ci[0]:+.2f}{unit_str} "
                    f"{f_check} (Exceeds {-m.margin:+.2f}{unit_str})"
                )
                # Assurance
                a_check = "✓" if m.assurance_passed else "✗"
                lines.append(
                    f"{p2_prefix}Bayesian Assurance: P(Non-Inferior) = {m.assurance:.2f} "
                    f"{a_check} (Exceeds {m.assurance_threshold:.2f})"
                )
                # Cliff's Delta
                cd_check = "✓" if m.cliffs_delta_passed else "✗"
                lines.append(
                    f"{p3_prefix}Paired Cliff's Delta: δ = {m.cliffs_delta:+.2f}{tau_str} "
                    f"{cd_check} (Exceeds {m.cliffs_delta_threshold:+.2f})"
                )
            else:
                # Frequentist (Lower error is better)
                f_check = "✓" if m.frequentist_passed else "✗"
                lines.append(
                    f"{p1_prefix}Frequentist Upper Bound: {m.name} Δ = {m.ci[1]:+.2f}{unit_str} "
                    f"{f_check} (Below {+m.margin:+.2f}{unit_str})"
                )
                # Assurance
                a_check = "✓" if m.assurance_passed else "✗"
                lines.append(
                    f"{p2_prefix}Bayesian Assurance: P(Non-Inferior) = {m.assurance:.2f} "
                    f"{a_check} (Exceeds {m.assurance_threshold:.2f})"
                )
                # Cliff's Delta
                cd_check = "✓" if m.cliffs_delta_passed else "✗"
                lines.append(
                    f"{p3_prefix}Paired Cliff's Delta: δ = {m.cliffs_delta:+.2f}{tau_str} "
                    f"{cd_check} (Below {abs(m.cliffs_delta_threshold):+.2f})"
                )

        if self.n_enrolled is not None or self.n_analyzable is not None:
            lines.append("")
            enrolled_str = f"Enrolled N={self.n_enrolled}" if self.n_enrolled else ""
            analyzable_str = f"Analyzable N={self.n_analyzable}" if self.n_analyzable else ""
            yield_val = self.attrition_yield
            if yield_val is None and self.n_enrolled and self.n_analyzable:
                yield_val = self.n_analyzable / self.n_enrolled
            yield_str = f" ({yield_val * 100:.1f}% Yield)" if yield_val is not None else ""
            parts = [p for p in [enrolled_str, analyzable_str] if p]
            info = " | ".join(parts) + yield_str
            lines.append(f"STUDY ATTRITION: {info}")

        lines.append(sep)
        return "\n".join(lines)


def evaluate_kpi(
    name: str,
    value: float,
    threshold: float,
    *,
    operator: str = ">=",
    ci: tuple[float, float] | None = None,
    require_ci_pass: bool = False,
    priority: str = "critical",
    unit: str = "",
) -> KpiResult:
    """Evaluates an absolute KPI threshold against value (or CI bounds if require_ci_pass=True)."""
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if ci is not None:
        if len(ci) != 2 or not (math.isfinite(ci[0]) and math.isfinite(ci[1])):
            raise ValueError("ci bounds must be finite")
        if ci[0] > ci[1]:
            raise ValueError("ci lower bound must not exceed upper bound")
    target = (
        value
        if (ci is None or not require_ci_pass)
        else (ci[0] if operator in (">=", ">") else ci[1])
    )
    if operator == ">=":
        passed = target >= threshold
    elif operator == ">":
        passed = target > threshold
    elif operator == "<=":
        passed = target <= threshold
    elif operator == "<":
        passed = target < threshold
    else:
        raise ValueError(f"unsupported operator: {operator}")
    return KpiResult(
        name=name,
        value=value,
        threshold=threshold,
        operator=operator,
        ci=ci,
        passed=bool(passed),
        priority=priority,
        unit=unit,
    )


def evaluate_parity_metric(
    name: str,
    diff: np.ndarray,
    margin: float,
    *,
    subject: np.ndarray | None = None,
    confidence: float = 0.95,
    assurance_threshold: float = 0.90,
    cliffs_delta_threshold: float = -0.20,
    tie_margin: float = 0.0,
    n_boot: int = 1000,
    seed: int | None = None,
    unit: str = "",
    higher_is_better: bool = True,
) -> ParityMetricResult:
    """Evaluates Gate 2 Predecessor Parity using the Tri-Perspective methodology.

    1. Frequentist Non-Inferiority:
       - If higher_is_better: 95% CI lower bound > -margin
       - If lower_is_better: 95% CI upper bound < margin
    2. Bayesian Assurance:
       - If higher_is_better: P(theta > -margin | Data) >= assurance_threshold
       - If lower_is_better: P(theta < margin | Data) >= assurance_threshold
    3. Paired Cliff's Delta:
       - If higher_is_better: delta >= cliffs_delta_threshold (e.g. >= -0.20)
       - If lower_is_better: delta <= abs(cliffs_delta_threshold) (e.g. <= 0.20)
    """
    diff = np.asarray(diff, dtype=float).ravel()
    if diff.size == 0:
        raise ValueError("diff cannot be empty")
    if np.isnan(diff).any():
        raise ValueError("diff contains missing values; drop them before calling")
    if np.isinf(diff).any():
        raise ValueError("diff contains non-finite values; drop them before calling")
    if subject is not None and np.asarray(subject).size != diff.size:
        raise ValueError("subject must have the same length as diff")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be positive")
    if not math.isfinite(tie_margin) or tie_margin < 0:
        raise ValueError("tie_margin must be non-negative")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    if not (math.isfinite(assurance_threshold) and 0.0 <= assurance_threshold <= 1.0):
        raise ValueError("assurance_threshold must be finite and in [0, 1]")
    if not (math.isfinite(cliffs_delta_threshold) and -1.0 <= cliffs_delta_threshold <= 1.0):
        raise ValueError("cliffs_delta_threshold must be finite and in [-1, 1]")

    codes = codes_for(subject, diff.size)
    vc = variance_components(diff, codes)
    if vc.n_subjects < 2:
        raise ValueError("at least two subjects are needed")

    se = math.sqrt(vc.var_mean)
    df = vc.n_subjects - 1
    t_crit = float(stats.t.ppf(0.5 + confidence / 2, df))
    ci = (vc.mean - t_crit * se, vc.mean + t_crit * se)

    # Perspective 1: Frequentist Non-Inferiority
    if higher_is_better:
        frequentist_passed = ci[0] > -margin
    else:
        frequentist_passed = ci[1] < margin

    # Perspective 2: Bayesian Assurance
    alt = "greater" if higher_is_better else "less"
    assurance = bayesian_assurance(diff, margin, subject=subject, alternative=alt)
    assurance_passed = assurance >= assurance_threshold

    # Perspective 3: Paired Cliff's Delta with tie margin
    cd = paired_cliffs_delta(
        diff,
        np.zeros_like(diff),
        margin=tie_margin,
        subject=subject,
        confidence=confidence,
        n_boot=n_boot,
        seed=seed,
    )
    cliffs_delta = cd.delta
    if higher_is_better:
        cliffs_delta_passed = cliffs_delta >= cliffs_delta_threshold
    else:
        cliffs_delta_passed = cliffs_delta <= abs(cliffs_delta_threshold)

    passed = frequentist_passed and assurance_passed and cliffs_delta_passed

    return ParityMetricResult(
        name=name,
        diff_mean=vc.mean,
        margin=margin,
        ci=ci,
        frequentist_passed=frequentist_passed,
        assurance=assurance,
        assurance_passed=assurance_passed,
        cliffs_delta=cliffs_delta,
        cliffs_delta_passed=cliffs_delta_passed,
        passed=passed,
        tie_margin=tie_margin,
        assurance_threshold=assurance_threshold,
        cliffs_delta_threshold=cliffs_delta_threshold,
        unit=unit,
        higher_is_better=higher_is_better,
    )


def launch_readiness_scorecard(
    gate1_metrics: Sequence[KpiResult],
    gate2_metrics: Sequence[ParityMetricResult],
    *,
    strict_kpis: bool = False,
    n_enrolled: int | None = None,
    n_analyzable: int | None = None,
    attrition_yield: float | None = None,
    title: str = "COMMERCIAL LAUNCH READINESS SCORECARD",
) -> LaunchScorecard:
    """Produces the Two-Gate 4-Quadrant Launch Readiness Scorecard."""
    if not gate1_metrics and not gate2_metrics:
        raise ValueError("at least one metric must be provided across Gate 1 or Gate 2")

    if not strict_kpis and gate1_metrics:
        critical_m = [m for m in gate1_metrics if getattr(m, "priority", "critical") == "critical"]
        gate1_passed = all(m.passed for m in critical_m) if critical_m else all(m.passed for m in gate1_metrics)
    else:
        gate1_passed = all(m.passed for m in gate1_metrics) if gate1_metrics else True
    gate2_passed = all(m.passed for m in gate2_metrics) if gate2_metrics else True

    if gate1_passed and gate2_passed:
        quadrant = Quadrant.GREEN_GO
    elif gate1_passed and not gate2_passed:
        quadrant = Quadrant.AMBER_PARITY_RISK
    elif not gate1_passed and gate2_passed:
        quadrant = Quadrant.AMBER_QUALITY_DEBT
    else:
        quadrant = Quadrant.RED_NOGO

    gate1_res = GateResult(
        passed=gate1_passed,
        status="PASS" if gate1_passed else "FAIL",
        metrics=list(gate1_metrics),
    )
    gate2_res = GateResult(
        passed=gate2_passed,
        status="PASS" if gate2_passed else "FAIL",
        metrics=list(gate2_metrics),
    )

    return LaunchScorecard(
        quadrant=quadrant,
        gate1=gate1_res,
        gate2=gate2_res,
        n_enrolled=n_enrolled,
        n_analyzable=n_analyzable,
        attrition_yield=attrition_yield,
        title=title,
    )
