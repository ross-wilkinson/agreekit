"""Checks against numbers printed in the papers the methods come from.

Copies of the papers are kept untracked in raw/papers/ (see PAPERS.md).
"""

import math

import numpy as np
import pytest

import agreekit as ak

Z = 1.959963984540054

# -- Carkeet 2015, Table 1: coefficients c such that an exact 95% interval for a
#    95% limit of agreement is mean +/- c * SD, by degrees of freedom n - 1.
CARKEET_C025 = {1: 0.5226, 2: 0.7126, 4: 0.9232, 5: 0.9912, 10: 1.1924, 16: 1.3150, 20: 1.3685, 100: 1.6604}
CARKEET_C975 = {1: 62.5576, 2: 12.8162, 16: 3.1483}


@pytest.mark.parametrize("df, published", CARKEET_C025.items())
def test_inner_coefficient_matches_carkeet_table_1(df, published):
    _, upper = ak.exact_loa_ci(0.0, 1.0, df + 1, Z, 0.95)
    assert upper[0] == pytest.approx(published, abs=5e-5)


@pytest.mark.parametrize("df, published", CARKEET_C975.items())
def test_outer_coefficient_matches_carkeet_table_1(df, published):
    _, upper = ak.exact_loa_ci(0.0, 1.0, df + 1, Z, 0.95)
    assert upper[1] == pytest.approx(published, abs=5e-5)


def test_carkeet_worked_example_on_the_1986_peak_flow_data():
    # Carkeet applies Table 1 to Bland and Altman's 1986 data: 17 subjects,
    # mean difference -2.1 L/min, SD 38.8. Published: upper limit 48.9 to 120.0,
    # lower limit -124.2 to -53.1 (computed from coefficients rounded to 4 places).
    lower, upper = ak.exact_loa_ci(-2.1, 38.8, 17, Z, 0.95)
    assert upper == pytest.approx((48.9, 120.0), abs=0.06)
    assert lower == pytest.approx((-124.2, -53.1), abs=0.06)


# -- Bland and Altman 2007, Table 1: cardiac ejection fraction by two methods,
#    60 pairs on 12 subjects. RV then IC, in the printed order.
RV = [7.83, 7.42, 7.89, 7.12, 7.88, 6.16, 7.26, 6.71, 6.54, 4.75, 5.24, 4.86, 4.78, 6.05, 5.42,
      4.21, 3.61, 3.72, 3.87, 3.92, 3.13, 2.98, 2.85, 3.17, 3.09, 3.12, 5.92, 6.42, 5.92, 6.27,
      7.13, 6.62, 6.58, 6.93, 4.54, 4.81, 5.11, 5.29, 5.39, 5.57, 4.48, 4.92, 3.97, 4.22, 4.65,
      4.74, 4.44, 4.50, 6.78, 6.07, 6.52, 6.42, 6.41, 5.76, 5.06, 4.72, 4.90, 4.80, 4.90, 5.10]
IC = [6.57, 5.62, 6.90, 6.57, 6.35, 4.06, 4.29, 4.26, 4.09, 4.71, 5.50, 5.08, 5.02, 6.01, 5.67,
      4.14, 4.20, 4.61, 4.68, 5.04, 3.03, 2.86, 2.77, 2.46, 2.32, 2.43, 5.90, 5.81, 5.70, 5.76,
      5.09, 4.63, 4.61, 5.09, 4.72, 4.61, 4.36, 4.20, 4.36, 4.20, 3.17, 3.12, 2.96, 4.35, 4.62,
      3.16, 3.53, 3.53, 7.20, 6.09, 7.00, 7.10, 7.40, 6.80, 4.50, 4.20, 3.80, 3.80, 4.20, 4.50]
# Observations per subject as labelled in the printed table, and as the paper's own
# analysis of variance implies. They differ for subjects 5 to 8: in the table's middle
# column the labels 6, 7 and 8 each start one row early. With the printed labels the
# sum of squared group sizes is 314 and the residual mean square is 0.2276; the paper
# states 312 and 0.170714026, which the second grouping reproduces.
SIZES_AS_PRINTED = [5, 4, 6, 5, 5, 4, 4, 7, 3, 5, 6, 6]
SIZES_AS_ANALYSED = [5, 4, 6, 5, 6, 4, 4, 6, 3, 5, 6, 6]


def ejection_fraction(sizes):
    return np.array(RV) - np.array(IC), np.repeat(np.arange(len(sizes)), sizes)


def test_bland_altman_2007_method_where_the_true_value_varies():
    diff, subject = ejection_fraction(SIZES_AS_ANALYSED)
    assert sum(m * m for m in SIZES_AS_ANALYSED) == 312  # stated in the paper
    components = ak.variance_components(diff, subject)
    # The data are printed to 2 decimals, so agreement is to about 6 significant figures.
    assert components.mean == pytest.approx(0.6021667, abs=5e-8)
    assert components.var_within == pytest.approx(0.170714026, rel=1e-6)
    assert components.var_between == pytest.approx(0.81062203, rel=1e-6)
    assert math.sqrt(components.var_total) == pytest.approx(0.99062408, rel=1e-6)

    result = ak.bland_altman(diff, subject, k=1.96, n_boot=50, seed=0)
    assert result.loa_lower == pytest.approx(-1.3394565, abs=5e-7)
    assert result.loa_upper == pytest.approx(2.5437899, abs=5e-7)


def test_bland_altman_2007_ignoring_subjects():
    diff, _ = ejection_fraction(SIZES_AS_ANALYSED)
    naive = ak.bland_altman(diff, k=1.96)
    assert naive.sd == pytest.approx(0.9610571, abs=5e-8)
    assert (naive.loa_lower, naive.loa_upper) == pytest.approx((-1.2815052, 2.4858386), abs=5e-7)


def test_printed_subject_labels_do_not_reproduce_the_paper():
    diff, subject = ejection_fraction(SIZES_AS_PRINTED)
    components = ak.variance_components(diff, subject)
    assert sum(m * m for m in SIZES_AS_PRINTED) == 314
    assert components.var_within == pytest.approx(0.2276, abs=5e-5)
    assert components.var_within != pytest.approx(0.170714026, rel=1e-3)
