import numpy as np
import pytest

from perception.ssl_affect import (
    discretize_3level,
    discretize_binary,
    predict_ssl_affect,
    train_ssl_affect_regressor,
)


def _correlated_dataset(n=60, dim=8):
    # Dimension 0 tang tuyen tinh theo target, cac dimension con lai co dinh (giong pattern
    # test_perception_affect.py) - regressor phai hoc duoc tuong quan tuyen tinh ro tren 1
    # trong 8 dimension, khong bi nhieu bang cac dimension khac. Target trai thang 1-5 (giong
    # thang Likert VAD thuc, data/DATA_CARD.md) thay vi mot khoang rat nho (0.01/step) - khoang
    # qua nho lam gradient MLPRegressor qua be, hoi tu kem du tin hieu tuyen tinh ro rang.
    embeddings = [np.array([100.0 + 4.0 * i] + [0.0] * (dim - 1)) for i in range(n)]
    targets = [1.0 + 4.0 * i / (n - 1) for i in range(n)]
    return embeddings, targets


def _pearson_r(predicted, actual):
    n = len(predicted)
    mean_p, mean_a = sum(predicted) / n, sum(actual) / n
    cov = sum((p - mean_p) * (a - mean_a) for p, a in zip(predicted, actual))
    std_p = sum((p - mean_p) ** 2 for p in predicted) ** 0.5
    std_a = sum((a - mean_a) ** 2 for a in actual) ** 0.5
    return cov / (std_p * std_a)


def test_train_ssl_affect_regressor_fits_correlated_target():
    embeddings, targets = _correlated_dataset()
    model = train_ssl_affect_regressor(embeddings, targets)

    predicted = [predict_ssl_affect(e, model) for e in embeddings]
    assert _pearson_r(predicted, targets) >= 0.85


def test_train_ssl_affect_regressor_length_mismatch_raises():
    embeddings, targets = _correlated_dataset()
    with pytest.raises(ValueError):
        train_ssl_affect_regressor(embeddings, targets[:-1])


def test_predict_ssl_affect_accepts_list_or_ndarray():
    embeddings, targets = _correlated_dataset()
    model = train_ssl_affect_regressor(embeddings, targets)

    as_list = predict_ssl_affect(list(embeddings[0]), model)
    as_array = predict_ssl_affect(np.asarray(embeddings[0]), model)
    assert as_list == pytest.approx(as_array)


def test_reexports_same_discretize_as_affect_module():
    # ssl_affect khong duplicate logic discretize - phai la cung function object voi affect.py.
    from perception import affect

    assert discretize_3level is affect.discretize_3level
    assert discretize_binary is affect.discretize_binary
