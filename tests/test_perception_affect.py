import pytest

from perception.affect import (
    discretize_3level,
    discretize_binary,
    features_to_vector,
    predict_affect,
    train_affect_regressor,
)
from perception.types import AcousticFeatures


def _features(**overrides) -> AcousticFeatures:
    base = dict(
        audio_id="sample_001",
        duration_sec=2.0,
        sample_rate=16000,
        f0_mean=200.0,
        f0_median=200.0,
        f0_std=10.0,
        voiced_fraction=0.8,
        energy_mean=0.05,
        energy_std=0.01,
        voiced_segment_count=3,
        speaking_rate=1.5,
        num_pauses=1,
        total_pause_duration=0.3,
        mean_pause_duration=0.3,
        max_pause_duration=0.3,
        pause_ratio=0.15,
    )
    base.update(overrides)
    return AcousticFeatures(**base)


def test_features_to_vector_order_and_values():
    vector = features_to_vector(_features(f0_mean=111.0, pause_ratio=0.42))
    assert len(vector) == 14
    assert vector[1] == 111.0  # f0_mean
    assert vector[-1] == 0.42  # pause_ratio


def _correlated_dataset(n=60):
    # f0_mean tăng tuyến tính theo target -> regressor phải học được tương quan đơn giản.
    features = [_features(audio_id=f"s_{i}", f0_mean=100.0 + 4.0 * i) for i in range(n)]
    targets = [1.0 + 0.01 * i for i in range(n)]
    return features, targets


def _pearson_r(predicted, actual):
    n = len(predicted)
    mean_p, mean_a = sum(predicted) / n, sum(actual) / n
    cov = sum((p - mean_p) * (a - mean_a) for p, a in zip(predicted, actual))
    std_p = sum((p - mean_p) ** 2 for p in predicted) ** 0.5
    std_a = sum((a - mean_a) ** 2 for a in actual) ** 0.5
    return cov / (std_p * std_a)


def test_train_affect_regressor_fits_correlated_target():
    features, targets = _correlated_dataset()
    model = train_affect_regressor(features, targets)

    predicted = [predict_affect(f, model) for f in features]
    # >=0.85 thay vì exact match — MLP stochastic, nhưng tương quan tuyến tính rõ nên
    # luôn học được hệ số tương quan cao trên chính tập train.
    assert _pearson_r(predicted, targets) >= 0.85


def test_train_affect_regressor_length_mismatch_raises():
    features, targets = _correlated_dataset()
    with pytest.raises(ValueError):
        train_affect_regressor(features, targets[:-1])


@pytest.mark.parametrize(
    "value,expected",
    [
        (1.0, "NEGATIVE"),
        (2.0, "NEGATIVE"),  # biên dưới, inclusive
        (2.01, "NEUTRAL"),
        (3.0, "NEUTRAL"),
        (3.99, "NEUTRAL"),
        (4.0, "POSITIVE"),  # biên trên, inclusive
        (5.5, "POSITIVE"),
    ],
)
def test_discretize_3level_boundaries(value, expected):
    assert discretize_3level(value) == expected


def test_discretize_3level_custom_labels():
    assert discretize_3level(1.0, low_name="LOW", mid_name="MEDIUM", high_name="HIGH") == "LOW"
    assert discretize_3level(3.0, low_name="LOW", mid_name="MEDIUM", high_name="HIGH") == "MEDIUM"
    assert discretize_3level(5.0, low_name="LOW", mid_name="MEDIUM", high_name="HIGH") == "HIGH"


@pytest.mark.parametrize(
    "value,threshold,expected",
    [
        (2.9, 3.0, "LOW"),
        (3.0, 3.0, "HIGH"),  # bằng threshold, inclusive về phía HIGH (khớp predict_concepts hiện có)
        (3.1, 3.0, "HIGH"),
    ],
)
def test_discretize_binary_boundaries(value, threshold, expected):
    assert discretize_binary(value, threshold) == expected
