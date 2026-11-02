"""2 baseline neural, PHẢI trả cùng schema EmotionPrediction (docs/module_interfaces.md).

`end_to_end_predict`: audio -> AcousticFeatures -> MLPClassifier -> emotion (không qua concept
layer). `concept_bottleneck_predict`: 4 concept token (đã nhị phân hoá, xem perception.concepts)
-> MLPClassifier -> emotion. Cả 2 là classifier ĐƯỢC TRAIN, đối trọng trực tiếp với
reasoning.infer() (rule-based, không train) — khác với concept labeling ở tầng perception
(rule-threshold, cũng không train, xem DATA_CARD.md).
"""

import os
from typing import List, Optional

import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from knowledge.types import ConceptPrediction, EmotionPrediction
from perception.features import extract_features
from perception.types import AcousticFeatures

_DEFAULT_END_TO_END_PATH = "experiments/runs/baseline_models/checkpoint/end_to_end_mlp.joblib"
_DEFAULT_CONCEPT_BOTTLENECK_PATH = "experiments/runs/baseline_models/checkpoint/concept_bottleneck_mlp.joblib"

# AcousticFeatures, trừ audio_id (id, không phải signal) và sample_rate (hằng số 16000, không
# mang thông tin phân biệt lớp).
_FEATURE_FIELDS = [
    "duration_sec",
    "f0_mean",
    "f0_median",
    "f0_std",
    "voiced_fraction",
    "energy_mean",
    "energy_std",
    "voiced_segment_count",
    "speaking_rate",
    "num_pauses",
    "total_pause_duration",
    "mean_pause_duration",
    "max_pause_duration",
    "pause_ratio",
]

# Cùng 4 dimension nhị phân với reasoning._DIMENSION_PAIRS (docs/ontology_design.md mục 1) —
# định nghĩa độc lập ở đây để src/models không phụ thuộc src/reasoning (2 baseline phải độc
# lập với neuro-symbolic path).
_CONCEPT_DIMENSIONS = [
    ("F0_HIGH", "F0_LOW"),
    ("ENERGY_HIGH", "ENERGY_LOW"),
    ("RATE_FAST", "RATE_SLOW"),
    ("PAUSE_LONG", "PAUSE_SHORT"),
]


def features_to_vector(features: AcousticFeatures) -> List[float]:
    return [getattr(features, name) for name in _FEATURE_FIELDS]


def concepts_to_vector(concepts: ConceptPrediction) -> List[float]:
    """1.0 cho HIGH/FAST/LONG, 0.0 cho LOW/SLOW/SHORT, theo thứ tự `_CONCEPT_DIMENSIONS`.

    Raise ValueError nếu thiếu hoặc xung đột token cho 1 dimension — cùng nguyên tắc validate
    với reasoning.infer() (docs/ontology_design.md mục 1: contract "đúng 1 token" cho perception).
    """
    facts = {token.name for token in concepts.concepts}
    vector: List[float] = []
    for high, low in _CONCEPT_DIMENSIONS:
        has_high, has_low = high in facts, low in facts
        if has_high and has_low:
            raise ValueError(f"Conflicting concept tokens cho cùng 1 dimension: '{high}' và '{low}'.")
        if not has_high and not has_low:
            raise ValueError(f"Thiếu concept token cho dimension ({high}/{low}).")
        vector.append(1.0 if has_high else 0.0)
    return vector


def train_end_to_end(
    train_features: List[AcousticFeatures], train_labels: List[str], random_state: int = 42
) -> Pipeline:
    if len(train_features) != len(train_labels):
        raise ValueError("train_features và train_labels phải cùng độ dài.")
    X = [features_to_vector(f) for f in train_features]
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16,), max_iter=1000, random_state=random_state),
    )
    model.fit(X, train_labels)
    return model


def train_concept_bottleneck(
    train_concepts: List[ConceptPrediction], train_labels: List[str], random_state: int = 42
) -> Pipeline:
    if len(train_concepts) != len(train_labels):
        raise ValueError("train_concepts và train_labels phải cùng độ dài.")
    X = [concepts_to_vector(c) for c in train_concepts]
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(8,), max_iter=1000, random_state=random_state),
    )
    model.fit(X, train_labels)
    return model


def save_model(model: Pipeline, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> Pipeline:
    return joblib.load(path)


def xend_to_end_predict(audio_path: str, model: Optional[Pipeline] = None) -> EmotionPrediction:
    """Contract src/models (docs/module_interfaces.md). `model=None` load checkpoint đã freeze
    từ `_DEFAULT_END_TO_END_PATH` — cùng kwarg-optional pattern với perception.predict_concepts."""
    if model is None:
        model = load_model(_DEFAULT_END_TO_END_PATH)

    features = extract_features(audio_path)
    vector = [features_to_vector(features)]
    emotion = model.predict(vector)[0]
    confidence = float(max(model.predict_proba(vector)[0]))

    return EmotionPrediction(
        audio_id=features.audio_id,
        emotion=emotion,
        confidence=confidence,
        trace=None,
        source="end_to_end",
    )


def concept_bottleneck_predict(concepts: ConceptPrediction, model: Optional[Pipeline] = None) -> EmotionPrediction:
    """Contract src/models (docs/module_interfaces.md)."""
    if model is None:
        model = load_model(_DEFAULT_CONCEPT_BOTTLENECK_PATH)

    vector = [concepts_to_vector(concepts)]
    emotion = model.predict(vector)[0]
    confidence = float(max(model.predict_proba(vector)[0]))

    return EmotionPrediction(
        audio_id=concepts.audio_id,
        emotion=emotion,
        confidence=confidence,
        trace=None,
        source="concept_bottleneck",
    )
