import numpy as np
import pytest
import soundfile as sf

from knowledge.types import ConceptPrediction, ConceptToken
from models.baselines import (
    concept_bottleneck_predict,
    concepts_to_vector,
    end_to_end_predict,
    features_to_vector,
    load_model,
    save_model,
    train_concept_bottleneck,
    train_end_to_end,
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


def _concepts(*names, audio_id="sample_001") -> ConceptPrediction:
    return ConceptPrediction(audio_id=audio_id, concepts=[ConceptToken(name=n, confidence=0.9) for n in names])


def test_features_to_vector_order_and_values():
    vector = features_to_vector(_features(f0_mean=111.0, pause_ratio=0.42))

    assert len(vector) == 14
    assert vector[1] == 111.0  # f0_mean
    assert vector[-1] == 0.42  # pause_ratio


def test_concepts_to_vector_high_side():
    vector = concepts_to_vector(_concepts("F0_HIGH", "ENERGY_HIGH", "RATE_FAST", "PAUSE_LONG"))
    assert vector == [1.0, 1.0, 1.0, 1.0]


def test_concepts_to_vector_low_side():
    vector = concepts_to_vector(_concepts("F0_LOW", "ENERGY_LOW", "RATE_SLOW", "PAUSE_SHORT"))
    assert vector == [0.0, 0.0, 0.0, 0.0]


def test_concepts_to_vector_missing_dimension_raises():
    with pytest.raises(ValueError):
        concepts_to_vector(_concepts("F0_HIGH", "ENERGY_HIGH", "RATE_FAST"))


def test_concepts_to_vector_conflicting_dimension_raises():
    with pytest.raises(ValueError):
        concepts_to_vector(_concepts("F0_HIGH", "F0_LOW", "ENERGY_HIGH", "RATE_FAST", "PAUSE_LONG"))


def _separable_feature_dataset(n_per_class=30):
    # f0_mean tách biệt rõ 2 lớp -> MLP phải học được ranh giới quyết định tuyến tính đơn giản.
    low = [_features(audio_id=f"low_{i}", f0_mean=100.0 + i) for i in range(n_per_class)]
    high = [_features(audio_id=f"high_{i}", f0_mean=300.0 + i) for i in range(n_per_class)]
    labels = ["SAD"] * n_per_class + ["ANGER"] * n_per_class
    return low + high, labels


def _separable_concept_dataset(n_per_class=30):
    sad = [
        _concepts("F0_LOW", "ENERGY_LOW", "RATE_SLOW", "PAUSE_LONG", audio_id=f"sad_{i}")
        for i in range(n_per_class)
    ]
    anger = [
        _concepts("F0_HIGH", "ENERGY_HIGH", "RATE_FAST", "PAUSE_SHORT", audio_id=f"anger_{i}")
        for i in range(n_per_class)
    ]
    labels = ["SAD"] * n_per_class + ["ANGER"] * n_per_class
    return sad + anger, labels


def _accuracy(predicted, labels):
    return sum(p == y for p, y in zip(predicted, labels)) / len(labels)


def test_train_end_to_end_fits_and_predicts_training_labels():
    features, labels = _separable_feature_dataset()
    model = train_end_to_end(features, labels)

    X = [features_to_vector(f) for f in features]
    # >=0.9 thay vì exact match — MLP stochastic, 2 cụm tách biệt rõ nên gần như luôn fit hoàn hảo,
    # nhưng exact-match assertion dễ flaky với early_stopping trên tập nhỏ.
    assert _accuracy(model.predict(X), labels) >= 0.9


def test_train_end_to_end_length_mismatch_raises():
    features, labels = _separable_feature_dataset()
    with pytest.raises(ValueError):
        train_end_to_end(features, labels[:-1])


def test_train_concept_bottleneck_fits_and_predicts_training_labels():
    concepts, labels = _separable_concept_dataset()
    model = train_concept_bottleneck(concepts, labels)

    X = [concepts_to_vector(c) for c in concepts]
    assert _accuracy(model.predict(X), labels) >= 0.9


def test_save_and_load_model_roundtrip(tmp_path):
    features, labels = _separable_feature_dataset()
    model = train_end_to_end(features, labels)
    path = tmp_path / "nested" / "end_to_end_mlp.joblib"

    save_model(model, str(path))
    loaded = load_model(str(path))

    X = [features_to_vector(f) for f in features]
    assert list(loaded.predict(X)) == list(model.predict(X))


def test_end_to_end_predict_returns_contract_shape(tmp_path):
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    signal = (0.5 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
    path = tmp_path / "tone.wav"
    sf.write(str(path), signal, sr)

    features, labels = _separable_feature_dataset()
    model = train_end_to_end(features, labels)

    result = end_to_end_predict(str(path), model=model)

    assert result.emotion in {"SAD", "ANGER"}
    assert 0.0 <= result.confidence <= 1.0
    assert result.trace is None
    assert result.source == "end_to_end"


def test_concept_bottleneck_predict_returns_contract_shape():
    concepts, labels = _separable_concept_dataset()
    model = train_concept_bottleneck(concepts, labels)

    result = concept_bottleneck_predict(_concepts("F0_LOW", "ENERGY_LOW", "RATE_SLOW", "PAUSE_LONG"), model=model)

    assert result.audio_id == "sample_001"
    assert result.emotion in {"SAD", "ANGER"}
    assert 0.0 <= result.confidence <= 1.0
    assert result.trace is None
    assert result.source == "concept_bottleneck"


def test_end_to_end_predict_loads_default_model_when_none_given(tmp_path, monkeypatch):
    features, labels = _separable_feature_dataset()
    model = train_end_to_end(features, labels)
    path = tmp_path / "end_to_end_mlp.joblib"
    save_model(model, str(path))
    monkeypatch.setattr("models.baselines._DEFAULT_END_TO_END_PATH", str(path))

    sr = 16000
    signal = (0.1 * np.random.randn(sr)).astype(np.float32)
    audio_path = tmp_path / "noise.wav"
    sf.write(str(audio_path), signal, sr)

    result = end_to_end_predict(str(audio_path))
    assert result.source == "end_to_end"
