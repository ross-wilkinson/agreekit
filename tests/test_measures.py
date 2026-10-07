"""The three measurement types the package is built for: SpO2, heart rate, sleep stages."""

import numpy as np
import pandas as pd
import pytest

import agreekit as ak
from agreekit.classification import _metrics

STAGES = ["wake", "light", "deep", "rem"]


def estimate(table, estimand, label=""):
    match = table[(table["estimand"] == estimand) & (table["label"] == label)]
    return match.iloc[0]


# -- categorical metrics ---------------------------------------------------


def test_binary_metrics_match_hand_calculation():
    # Reference rows, device columns: [[TN, FP], [FN, TP]] = [[45, 5], [10, 40]].
    accuracy, kappa, sens_neg, sens_pos, spec_neg, spec_pos, ppv_neg, ppv_pos = _metrics(
        np.array([[45, 5], [10, 40]])
    )
    assert accuracy == pytest.approx(0.85)
    assert kappa == pytest.approx(0.7)  # observed 0.85, expected 0.5
    assert sens_pos == pytest.approx(0.8)
    assert spec_pos == pytest.approx(0.9)
    assert ppv_pos == pytest.approx(40 / 45)
    assert sens_neg == pytest.approx(spec_pos) and spec_neg == pytest.approx(sens_pos)
    assert ppv_neg == pytest.approx(45 / 55)


def test_multiclass_metrics_match_one_vs_rest():
    rng = np.random.default_rng(0)
    matrix = rng.integers(1, 60, (4, 4))
    out = _metrics(matrix)
    total = matrix.sum()
    for i in range(4):
        tp = matrix[i, i]
        fn = matrix[i].sum() - tp
        fp = matrix[:, i].sum() - tp
        tn = total - tp - fn - fp
        assert out[2 + i] == pytest.approx(tp / (tp + fn))
        assert out[6 + i] == pytest.approx(tn / (tn + fp))
        assert out[10 + i] == pytest.approx(tp / (tp + fp))


def test_a_class_that_never_occurs_is_nan_not_an_error():
    out = _metrics(np.array([[10, 0], [0, 0]]))
    assert out[0] == 1.0
    assert np.isnan(out[3])  # sensitivity for the absent class


def sleep_study(rng, n_subjects=30, accuracy_range=(0.6, 0.9)):
    frames = []
    for s in range(n_subjects):
        epochs = int(rng.integers(600, 1000))
        truth = rng.choice(STAGES, epochs, p=[0.15, 0.5, 0.15, 0.2])
        correct = rng.random(epochs) < rng.uniform(*accuracy_range)
        scored = np.where(correct, truth, rng.choice(STAGES, epochs))
        frames.append(pd.DataFrame({"subject": s, "psg": truth, "watch": scored}))
    return pd.concat(frames, ignore_index=True)


def test_sleep_stage_table():
    data = sleep_study(np.random.default_rng(1))
    table = ak.classification_table(
        data, device="watch", reference="psg", subject="subject", labels=STAGES, n_boot=500
    )
    assert len(table) == 2 + 3 * 4
    assert table["n_subjects"].iloc[0] == 30
    agreement = (data["watch"] == data["psg"]).mean()
    assert estimate(table, "accuracy")["estimate"] == pytest.approx(agreement)
    deep = data[data["psg"] == "deep"]
    deep_hit = (deep["watch"] == "deep").mean()
    assert estimate(table, "sensitivity", "deep")["estimate"] == pytest.approx(deep_hit)
    assert (table["ci_low"] <= table["estimate"]).all()
    assert (table["estimate"] <= table["ci_high"]).all()


def test_subject_average_weights_every_subject_equally():
    rng = np.random.default_rng(2)
    long_good = pd.DataFrame({"subject": "a", "psg": rng.choice(STAGES, 5000)})
    long_good["watch"] = long_good["psg"]
    frames = [long_good]
    for name in "bcdef":
        short = pd.DataFrame({"subject": name, "psg": rng.choice(STAGES, 100)})
        short["watch"] = rng.choice(STAGES, 100)
        frames.append(short)
    data = pd.concat(frames, ignore_index=True)
    kwargs = {
        "device": "watch", "reference": "psg", "subject": "subject",
        "labels": STAGES, "n_boot": 200,
    }
    pooled = estimate(ak.classification_table(data, **kwargs), "accuracy")["estimate"]
    averaged = ak.classification_table(data, average="subject", **kwargs)
    by_subject = estimate(averaged, "accuracy")["estimate"]
    per_subject = data.assign(hit=data["watch"] == data["psg"]).groupby("subject")["hit"].mean()
    assert by_subject == pytest.approx(per_subject.mean())
    assert pooled > by_subject + 0.3


def test_confusion_matrix_orientation_and_normalisation():
    data = pd.DataFrame({
        "psg": ["wake", "wake", "deep", "deep"],
        "watch": ["wake", "deep", "deep", "deep"],
    })
    counts = ak.confusion_matrix(data, device="watch", reference="psg", labels=STAGES)
    assert counts.loc["wake", "deep"] == 1 and counts.loc["deep", "wake"] == 0
    assert counts.shape == (4, 4)
    shares = ak.confusion_matrix(
        data, device="watch", reference="psg", labels=["wake", "deep"], normalize=True
    )
    assert shares.loc["wake"].tolist() == [0.5, 0.5]


def test_unlisted_label_is_rejected():
    data = pd.DataFrame({
        "psg": ["wake", "n1"] * 5, "watch": ["wake", "wake"] * 5, "subject": range(10),
    })
    with pytest.raises(ValueError, match="not in `labels`"):
        ak.classification_table(
            data, device="watch", reference="psg", subject="subject", labels=STAGES
        )


@pytest.mark.slow
def test_sensitivity_interval_coverage_with_subject_variation():
    rng = np.random.default_rng(3)
    sims, hits, naive_hits = 300, 0, 0
    for i in range(sims):
        rate = rng.beta(8, 2, 40)  # each subject has their own sensitivity; mean 0.8
        detected = rng.random((40, 100)) < rate[:, None]
        data = pd.DataFrame({
            "subject": np.repeat(np.arange(40), 100),
            "truth": True,
            "device": detected.ravel(),
        })
        kwargs = {
            "device": "device", "reference": "truth", "labels": [False, True],
            "n_boot": 400, "seed": i,
        }
        row = estimate(ak.classification_table(data, subject="subject", **kwargs),
                       "sensitivity", True)
        hits += row["ci_low"] <= 0.8 <= row["ci_high"]
        naive = estimate(ak.classification_table(data, **kwargs), "sensitivity", True)
        naive_hits += naive["ci_low"] <= 0.8 <= naive["ci_high"]
    assert 0.90 <= hits / sims <= 0.99
    assert naive_hits / sims < 0.6


# -- heart rate ------------------------------------------------------------


def test_heart_rate_reporting_metrics():
    rng = np.random.default_rng(4)
    subject = np.repeat(np.arange(20), 300)
    ecg = rng.uniform(50, 180, subject.size)
    watch = ecg + rng.normal(0, 2, 20)[subject] + rng.standard_t(3, subject.size) * 3
    data = pd.DataFrame({"subject": subject, "ecg": ecg, "watch": watch})
    table = ak.agreement_table(
        data, device="watch", reference="ecg", subject="subject",
        mape=True, within=(5,), within_pct=(10,), n_boot=300,
    ).set_index("estimand")
    error = (data["watch"] - data["ecg"]).abs()
    assert table.loc["mape", "estimate"] == pytest.approx((100 * error / data["ecg"]).mean())
    assert table.loc["within_5", "estimate"] == pytest.approx((error <= 5).mean())
    within_10pct = (error <= 0.1 * data["ecg"]).mean()
    assert table.loc["within_10pct", "estimate"] == pytest.approx(within_10pct)
    assert table.loc["mape", "ci_low"] < table.loc["mape", "estimate"] < table.loc["mape", "ci_high"]


# -- SpO2 ------------------------------------------------------------------


@pytest.fixture
def oximetry():
    rng = np.random.default_rng(5)
    subject = np.repeat(np.arange(40), 60)
    sao2 = rng.uniform(70, 100, subject.size)
    tone = np.where(subject < 25, "light", "dark")
    bias = np.where(tone == "dark", 2.0, 0.5) + rng.normal(0, 1, 40)[subject]
    spo2 = sao2 + bias + rng.normal(0, 1.5, subject.size)
    return pd.DataFrame({"subject": subject, "tone": tone, "sao2": sao2, "spo2": spo2})


def test_spo2_arms_by_skin_tone_and_saturation_band(oximetry):
    oximetry["band"] = pd.cut(oximetry["sao2"], [70, 80, 90, 100], include_lowest=True)
    table = ak.agreement_table(
        oximetry, device="spo2", reference="sao2", subject="subject",
        by=["tone", "band"], n_boot=200,
    )
    arms = table[table["estimand"] == "rmse"]
    assert len(arms) == 6
    by_tone = arms.groupby("tone")["estimate"].mean()
    assert by_tone["dark"] > by_tone["light"]


def test_occult_hypoxemia_as_a_binary_outcome(oximetry):
    # Among truly hypoxemic samples, how often does the device flag them (read below 92)?
    low = oximetry[oximetry["sao2"].between(84, 88)].assign(truth=True)
    low["flagged"] = low["spo2"] < 92
    table = ak.classification_table(
        low, device="flagged", reference="truth", subject="subject",
        by="tone", labels=[False, True], n_boot=300,
    )
    detected = {
        tone: estimate(group, "sensitivity", True)["estimate"]
        for tone, group in table.groupby("tone")
    }
    assert detected["dark"] < detected["light"]
    assert detected["light"] == pytest.approx(low[low["tone"] == "light"]["flagged"].mean())
