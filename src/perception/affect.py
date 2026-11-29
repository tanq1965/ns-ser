"""Neural perception thật cho Valence/Arousal (data/DATA_CARD.md §VAD labels).

Khác với `perception/concepts.py` (so sánh ngưỡng cứng trên 1 feature, không train),
2 model ở đây là regressor ĐƯỢC TRAIN để dự đoán giá trị liên tục Valence/Arousal
từ toàn bộ AcousticFeatures, supervise bằng nhãn V/A thật của annotator
(`perception.datasets.iemocap_vad`) — không suy diễn từ chính ngưỡng acoustic.

Tách "chất lượng model" (regression, đánh giá bằng MAE/Pearson r so với nhãn thật)
khỏi "chính sách discretize" (hàm thuần áp lên giá trị dự đoán, không cần train):
- `discretize_3level`: ngưỡng ngữ nghĩa cố định theo thang Likert 1-5 của IEMOCAP
  (<=2 / (2,4) / >=4) — dùng cho VALENCE, đã verify phân phối hợp lý trên train.
- `discretize_binary`: median-split (ngưỡng = median trên train, cùng convention với
  `perception.concepts.fit_thresholds`) — dùng cho AROUSAL, vì ngưỡng cố định làm
  bucket MEDIUM áp đảo mọi emotion class (67% train, không phân biệt được).

Pipeline đầy đủ từ feature đến concept token (4 bước, xem scripts/run_iemocap_affect_experiment.py
để biết nơi bước 4 thực sự diễn ra — module này chỉ làm bước 1-3):

    1. Input:  AcousticFeatures (14 field, acoustic, KHÔNG phải waveform thô)
    2. Train:  train_affect_regressor(train_features, train_VAD_thật) -> Pipeline
               (StandardScaler + MLPRegressor, .fit() thật — khác predict_concepts()
               vốn không train gì)
    3. Infer:  predict_affect(features, model) -> float liên tục (vd Valence=3.2)
    4. Discretize (hàm thuần, không train) -> ConceptToken, append vào ConceptPrediction
       đúng contract reasoning.infer() đã dùng cho F0_HIGH/ENERGY_HIGH — tầng symbolic
       không phân biệt được token này đến từ model hay từ ngưỡng cứng cũ:

           v_pred = predict_affect(features, valence_model)        # 3.2
           token  = "VALENCE_" + discretize_3level(v_pred)          # "VALENCE_POSITIVE"
           cp.concepts.append(ConceptToken(name=token, confidence=1.0))
"""

from typing import List

from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from perception.types import AcousticFeatures

# Trùng _FEATURE_FIELDS của models/baselines.py — định nghĩa độc lập để
# src/perception không phụ thuộc src/models (giữ đúng hướng layering hiện có).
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


def features_to_vector(features: AcousticFeatures) -> List[float]:
    return [getattr(features, name) for name in _FEATURE_FIELDS]


def train_affect_regressor(
    train_features: List[AcousticFeatures], train_targets: List[float], random_state: int = 42
) -> Pipeline:
    if len(train_features) != len(train_targets):
        raise ValueError("train_features và train_targets phải cùng độ dài.")
    X = [features_to_vector(f) for f in train_features]
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(8,), max_iter=2000, random_state=random_state),
    )
    model.fit(X, train_targets)
    return model


def predict_affect(features: AcousticFeatures, model: Pipeline) -> float:
    return float(model.predict([features_to_vector(features)])[0])


def discretize_3level(
    value: float,
    low_max: float = 2.0,
    high_min: float = 4.0,
    low_name: str = "NEGATIVE",
    mid_name: str = "NEUTRAL",
    high_name: str = "POSITIVE",
) -> str:
    if value <= low_max:
        return low_name
    if value >= high_min:
        return high_name
    return mid_name


def discretize_binary(value: float, threshold: float, low_name: str = "LOW", high_name: str = "HIGH") -> str:
    return high_name if value >= threshold else low_name
