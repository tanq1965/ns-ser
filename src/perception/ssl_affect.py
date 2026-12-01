"""Neural perception cho Valence/Arousal tu SSL embedding (perception/ssl_embeddings.py) -
ban doi chieu truc tiep voi perception/affect.py (hand-crafted 14-feature acoustic).

Giu nguyen kien truc regressor (StandardScaler + MLPRegressor, cung hidden_layer_sizes/
max_iter/random_state) va chinh sach discretize (discretize_3level/discretize_binary, import
lai tu affect.py, khong duplicate) de so sanh cong bang 2 nguon representation tren CUNG target
VAD thuc (data/DATA_CARD.md Sec VAD labels) - chi khac input vector (768-dim embedding thay vi
14-dim AcousticFeatures).
"""

from typing import List

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from perception.affect import discretize_3level, discretize_binary  # noqa: F401  (re-export)

__all__ = [
    "train_ssl_affect_regressor",
    "predict_ssl_affect",
    "discretize_3level",
    "discretize_binary",
]


def train_ssl_affect_regressor(
    train_embeddings: List[np.ndarray], train_targets: List[float], random_state: int = 42
) -> Pipeline:
    if len(train_embeddings) != len(train_targets):
        raise ValueError("train_embeddings và train_targets phải cùng độ dài.")
    X = [np.asarray(e, dtype=float) for e in train_embeddings]
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(8,), max_iter=2000, random_state=random_state),
    )
    model.fit(X, train_targets)
    return model


def predict_ssl_affect(embedding: np.ndarray, model: Pipeline) -> float:
    return float(model.predict([np.asarray(embedding, dtype=float)])[0])
