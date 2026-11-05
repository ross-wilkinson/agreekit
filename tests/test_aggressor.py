import math

import pytest

from agreekit.aggressor import (
    aggressor_metrics,
    clopper_pearson_upper,
    evaluate_aggressor,
    zero_event_bound,
)


def test_zero_event_bound_rule_of_three():
    # For n=100, confidence=0.95:
    # Rule of Three approximation: -ln(0.05)/100 = 2.9957 / 100 ~= 0.029957 ~= 3/n
    rot = zero_event_bound(100, confidence=0.95, method="rule_of_three")
    assert rot == pytest.approx(-math.log(0.05) / 100, rel=1e-5)
    assert rot == pytest.approx(0.03, abs=1e-3)

    # Exact Clopper-Pearson: 1 - (1 - 0.95)^(1/100) = 1 - 0.05^0.01 ~= 0.029513
    exact = zero_event_bound(100, confidence=0.95, method="exact")
    assert exact == pytest.approx(1.0 - 0.05**0.01, rel=1e-5)
    assert exact < rot  # Exact is slightly tighter than linear Taylor approximation

    # Capped at 1.0 for small n (Taylor expansion can exceed 1.0)
    assert zero_event_bound(1, confidence=0.95, method="rule_of_three") == 1.0


def test_clopper_pearson_upper_k_events():
    # k = 0 matches zero_event_bound
    bound_0 = clopper_pearson_upper(0, 100, confidence=0.95)
    assert bound_0 == pytest.approx(zero_event_bound(100, confidence=0.95, method="exact"))

    # k = n gives 1.0
    bound_all = clopper_pearson_upper(50, 50, confidence=0.95)
    assert bound_all == 1.0

    # k = 5, n = 100
    bound_5 = clopper_pearson_upper(5, 100, confidence=0.95)
    assert bound_5 > 0.05  # Point estimate is 0.05, upper bound is higher
    assert bound_5 < 0.15


def test_aggressor_metrics_counts():
    # 1000 challenge windows, 200 rejected by SQI gating (800 passed), 0 false alarms
    res = aggressor_metrics(n_total=1000, n_false_alarms=0, n_gated=800, confidence=0.95)
    assert res.n_total == 1000
    assert res.n_gated == 800
    assert res.n_suppressed == 200
    assert res.n_false_alarms == 0
    assert res.gating_yield == pytest.approx(0.80)
    assert res.suppression_efficiency == pytest.approx(0.20)
    assert res.false_alarm_rate == 0.0
    assert res.total_false_alarm_rate == 0.0
    # Upper bound on 800 opportunities
    expected_ub = 1.0 - 0.05 ** (1 / 800)
    assert res.upper_bound == pytest.approx(expected_ub)
    assert res.total_upper_bound == pytest.approx(1.0 - 0.05 ** (1 / 1000))


def test_aggressor_zero_gated_windows():
    # 1000 challenge windows, all 1000 suppressed by gate (0 passed gate)
    res = aggressor_metrics(n_total=1000, n_gated=0, n_false_alarms=0)
    assert res.n_gated == 0
    assert res.upper_bound == 1.0  # Zero trials means uncertainty on gated rate is 1.0
    assert res.total_upper_bound == pytest.approx(1.0 - 0.05 ** (1 / 1000))


def test_evaluate_aggressor_arrays():
    # 10 windows
    # Window 0: gate=True, alarm=False
    # Window 1: gate=True, alarm=True  (false alarm on gated data)
    # Window 2: gate=False, alarm=True (alarm suppressed upstream)
    # Windows 3-9: gate=True, alarm=False
    passed_gate = [True, True, False] + [True] * 7
    false_alarm = [False, True, True] + [False] * 7

    res = evaluate_aggressor(passed_gate, false_alarm, confidence=0.95)
    assert res.n_total == 10
    assert res.n_gated == 9
    assert res.n_suppressed == 1
    assert res.n_false_alarms == 1
    assert res.gating_yield == pytest.approx(0.9)
    assert res.suppression_efficiency == pytest.approx(0.1)
    assert res.false_alarm_rate == pytest.approx(1 / 9)


def test_aggressor_validation_errors():
    with pytest.raises(ValueError, match="at least 1"):
        zero_event_bound(0)

    with pytest.raises(ValueError, match="method"):
        zero_event_bound(10, method="unknown")

    with pytest.raises(ValueError, match="0 <= k <= n"):
        clopper_pearson_upper(15, 10)

    with pytest.raises(ValueError, match="n_false_alarms cannot exceed n_gated"):
        aggressor_metrics(100, n_false_alarms=10, n_gated=5)

    with pytest.raises(ValueError, match="same length"):
        evaluate_aggressor([True, False], [True])
