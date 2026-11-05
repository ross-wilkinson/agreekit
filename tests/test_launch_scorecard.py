import numpy as np
import pytest

from agreekit.report import (
    ParityMetricResult,
    Quadrant,
    evaluate_kpi,
    evaluate_parity_metric,
    launch_readiness_scorecard,
)


def test_four_quadrants_classification():
    pass_kpi = evaluate_kpi("Kappa", 0.65, 0.60, operator=">=")
    fail_kpi = evaluate_kpi("Kappa", 0.55, 0.60, operator=">=")

    pass_parity = ParityMetricResult(
        name="Kappa",
        diff_mean=0.02,
        margin=0.05,
        ci=(-0.01, 0.05),
        frequentist_passed=True,
        assurance=0.95,
        assurance_passed=True,
        cliffs_delta=0.05,
        cliffs_delta_passed=True,
        passed=True,
    )
    fail_parity = ParityMetricResult(
        name="Kappa",
        diff_mean=-0.08,
        margin=0.05,
        ci=(-0.12, -0.04),
        frequentist_passed=False,
        assurance=0.30,
        assurance_passed=False,
        cliffs_delta=-0.35,
        cliffs_delta_passed=False,
        passed=False,
    )

    # Q1: Green Go
    q1 = launch_readiness_scorecard([pass_kpi], [pass_parity])
    assert q1.quadrant == Quadrant.GREEN_GO
    assert "APPROVED" in q1.status_label

    # Q2: Amber Parity Risk
    q2 = launch_readiness_scorecard([pass_kpi], [fail_parity])
    assert q2.quadrant == Quadrant.AMBER_PARITY_RISK
    assert "Parity Risk" in q1.status_label or "Parity Risk" in q2.status_label

    # Q3: Amber Quality Debt
    q3 = launch_readiness_scorecard([fail_kpi], [pass_parity])
    assert q3.quadrant == Quadrant.AMBER_QUALITY_DEBT
    assert "Quality Debt" in q3.status_label

    # Q4: Red No-Go
    q4 = launch_readiness_scorecard([fail_kpi], [fail_parity])
    assert q4.quadrant == Quadrant.RED_NOGO
    assert "NO-GO" in q4.status_label


def test_evaluate_kpi_operators_and_ci():
    # Operator >= on value
    kpi_pass = evaluate_kpi("Accuracy", 0.70, 0.68, operator=">=", ci=(0.66, 0.74))
    assert kpi_pass.passed is True

    # Operator >= with require_ci_pass=True
    kpi_ci_pass = evaluate_kpi(
        "Accuracy", 0.70, 0.68, operator=">=", ci=(0.685, 0.72), require_ci_pass=True
    )
    assert kpi_ci_pass.passed is True

    kpi_ci_fail = evaluate_kpi(
        "Accuracy", 0.70, 0.68, operator=">=", ci=(0.66, 0.74), require_ci_pass=True
    )
    assert kpi_ci_fail.passed is False

    # Operator <= (e.g. error bound)
    kpi_err_pass = evaluate_kpi("TST Error", 25.0, 30.0, operator="<=", ci=(22.0, 28.0), unit="min")
    assert kpi_err_pass.passed is True

    kpi_err_fail = evaluate_kpi("TST Error", 32.0, 30.0, operator="<=", ci=(25.0, 35.0), unit="min")
    assert kpi_err_fail.passed is False

    kpi_err_ci_fail = evaluate_kpi(
        "TST Error", 28.0, 30.0, operator="<=", ci=(25.0, 32.0), require_ci_pass=True, unit="min"
    )
    assert kpi_err_ci_fail.passed is False


def test_evaluate_parity_metric_with_data():
    rng = np.random.default_rng(20)
    # Paired differences (New - Legacy), e.g. 50 subjects
    diff = rng.normal(0.02, 0.05, 50)
    parity = evaluate_parity_metric(
        name="Kappa",
        diff=diff,
        margin=0.05,
        assurance_threshold=0.90,
        cliffs_delta_threshold=-0.20,
        n_boot=200,
        seed=42,
    )
    assert parity.frequentist_passed is True
    assert parity.assurance >= 0.90
    assert parity.cliffs_delta >= -0.20
    assert parity.passed is True


def test_scorecard_markdown_generation():
    kpis = [
        evaluate_kpi("Cohen's Kappa", 0.63, 0.60, operator=">=", ci=(0.60, 0.66)),
        evaluate_kpi("4-Stage Accuracy", 0.692, 0.680, operator=">=", ci=(0.661, 0.723)),
        evaluate_kpi("TST 95% Error Bound", 26.4, 30.0, operator="<=", unit="min"),
    ]
    parity = [
        ParityMetricResult(
            name="Kappa",
            diff_mean=0.02,
            margin=0.05,
            ci=(-0.02, 0.06),
            frequentist_passed=True,
            assurance=0.92,
            assurance_passed=True,
            cliffs_delta=0.08,
            cliffs_delta_passed=True,
            passed=True,
            tie_margin=0.0,
        )
    ]
    sc = launch_readiness_scorecard(
        kpis,
        parity,
        n_enrolled=141,
        n_analyzable=102,
        attrition_yield=0.723,
    )
    md = sc.to_markdown()

    assert "COMMERCIAL LAUNCH READINESS SCORECARD" in md
    assert "OVERALL LAUNCH STATUS: 🟢 APPROVED (Quadrant 1: Green Go)" in md
    assert "GATE 1: ABSOLUTE PERFORMANCE (vs. Reference)       🟢 PASS" in md
    assert "GATE 2: PREDECESSOR PARITY (vs. Legacy Device)     🟢 PASS" in md
    assert "STUDY ATTRITION: Enrolled N=141 | Analyzable N=102 (72.3% Yield)" in md
    assert "Cohen's Kappa: 0.63" in md
    assert "Bayesian Assurance: P(Non-Inferior) = 0.92" in md
    assert "Paired Cliff's Delta: δ = +0.08" in md


def test_evaluate_parity_metric_lower_is_better():
    # Catastrophic error regression (100 bpm worse): MUST FAIL Gate 2
    diff_catastrophic = np.array([100.0] * 20)
    parity_bad = evaluate_parity_metric(
        name="HR Error",
        diff=diff_catastrophic,
        margin=1.5,
        higher_is_better=False,
    )
    assert parity_bad.frequentist_passed is False
    assert parity_bad.assurance_passed is False
    assert parity_bad.cliffs_delta_passed is False
    assert parity_bad.passed is False

    # Improved error (-0.5 bpm difference, margin 1.5): PASS Gate 2
    rng = np.random.default_rng(21)
    diff_good = rng.normal(-0.5, 0.2, 50)
    parity_good = evaluate_parity_metric(
        name="HR Error",
        diff=diff_good,
        margin=1.5,
        higher_is_better=False,
        n_boot=200,
        seed=42,
    )
    assert parity_good.frequentist_passed is True
    assert parity_good.assurance >= 0.90
    assert parity_good.cliffs_delta_passed is True
    assert parity_good.passed is True


def test_scorecard_empty_gates_validation():
    with pytest.raises(ValueError, match="at least one metric must be provided"):
        launch_readiness_scorecard([], [])


def test_evaluate_parity_metric_validation():
    with pytest.raises(ValueError, match="at least two subjects"):
        evaluate_parity_metric("Test", np.array([0.5]), margin=1.0)

    with pytest.raises(ValueError, match="subject must have the same length"):
        evaluate_parity_metric("Test", np.array([0.5, 0.6]), margin=1.0, subject=np.array([0]))


def test_kpi_priority_and_strictness():
    pass_critical = evaluate_kpi("Accuracy", 0.70, 0.68, priority="critical")
    fail_advisory = evaluate_kpi("Latency", 150.0, 100.0, operator="<=", priority="advisory")
    pass_parity = evaluate_parity_metric("Kappa", [0.02] * 20, margin=0.05)

    # In default lenient mode, advisory failure does not block Gate 1
    sc_lenient = launch_readiness_scorecard([pass_critical, fail_advisory], [pass_parity], strict_kpis=False)
    assert sc_lenient.gate1.passed is True
    assert sc_lenient.quadrant == Quadrant.GREEN_GO

    # In strict mode, any failure blocks Gate 1
    sc_strict = launch_readiness_scorecard([pass_critical, fail_advisory], [pass_parity], strict_kpis=True)
    assert sc_strict.gate1.passed is False
    assert sc_strict.quadrant == Quadrant.AMBER_QUALITY_DEBT
