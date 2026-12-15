"""Agreement statistics for measurement-validation studies."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("agreekit")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"

from .aggressor import (
    AggressorResult,
    aggressor_metrics,
    clopper_pearson_upper,
    evaluate_aggressor,
    zero_event_bound,
)
from .agreement import (
    BlandAltman,
    Equivalence,
    bayesian_assurance,
    bland_altman,
    exact_loa_ci,
    predecessor_power_prior,
    tost,
)
from .bootstrap import cluster_bootstrap
from .classification import classification_table, confusion_matrix
from .design import (
    bias_margin,
    loa_margin,
    sample_size_for_attrition,
    sample_size_paired_non_inferiority,
)
from .detection import DetectionCapability, detection_capability, detection_curve
from .dominance import CliffsDeltaResult, paired_cliffs_delta
from .kpi_matrix import KPI_ROWS, HrlKpiSummary, KpiRow, hrl_kpi_summary
from .report import (
    GateResult,
    KpiResult,
    LaunchScorecard,
    ParityMetricResult,
    Quadrant,
    agreement_table,
    error_metrics,
    evaluate_kpi,
    evaluate_parity_metric,
    launch_readiness_scorecard,
    methods_text,
)
from .variance import VarianceComponents, variance_components
from .variance_function import (
    BreuschPaganResult,
    SadlerBlandAltman,
    VarianceFunctionFit,
    VarianceModelType,
    breusch_pagan_test,
    fit_variance_function,
    sadler_bland_altman,
)

__all__ = [
    "KPI_ROWS",
    "AggressorResult",
    "BlandAltman",
    "BreuschPaganResult",
    "CliffsDeltaResult",
    "DetectionCapability",
    "Equivalence",
    "GateResult",
    "HrlKpiSummary",
    "KpiResult",
    "KpiRow",
    "LaunchScorecard",
    "ParityMetricResult",
    "Quadrant",
    "SadlerBlandAltman",
    "VarianceComponents",
    "VarianceFunctionFit",
    "VarianceModelType",
    "aggressor_metrics",
    "agreement_table",
    "bayesian_assurance",
    "bias_margin",
    "bland_altman",
    "breusch_pagan_test",
    "classification_table",
    "clopper_pearson_upper",
    "cluster_bootstrap",
    "confusion_matrix",
    "detection_capability",
    "detection_curve",
    "error_metrics",
    "evaluate_aggressor",
    "evaluate_kpi",
    "evaluate_parity_metric",
    "exact_loa_ci",
    "fit_variance_function",
    "hrl_kpi_summary",
    "launch_readiness_scorecard",
    "loa_margin",
    "methods_text",
    "paired_cliffs_delta",
    "predecessor_power_prior",
    "sadler_bland_altman",
    "sample_size_for_attrition",
    "sample_size_paired_non_inferiority",
    "tost",
    "variance_components",
    "zero_event_bound",
]
