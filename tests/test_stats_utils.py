import numpy as np
import pandas as pd
import pytest

from evaluation.stats_utils import bootstrap_ci, cramers_v_corrected, spearman_with_ci


def test_cramers_v_corrected_independent_large_n_is_near_zero():
    rng = np.random.default_rng(2026)
    n = 50000
    row_labels = rng.integers(0, 2, n)
    col_labels = rng.integers(0, 6, n)
    table = np.zeros((2, 6))
    for r, c in zip(row_labels, col_labels):
        table[r, c] += 1

    v = cramers_v_corrected(table)

    assert v < 0.02


def test_cramers_v_corrected_perfect_association_is_1():
    table = [[100, 0], [0, 100]]

    v = cramers_v_corrected(table)

    assert v == pytest.approx(1.0, abs=1e-9)


def test_cramers_v_corrected_2x2_90_10_is_about_0_8():
    table = [[90, 10], [10, 90]]

    v = cramers_v_corrected(table)

    assert v == pytest.approx(0.8, abs=0.02)


def test_bootstrap_ci_contains_point_estimate():
    df = pd.DataFrame({"x": range(20), "cluster": [i % 4 for i in range(20)]})

    result = bootstrap_ci(lambda d: d["x"].mean(), df, cluster_col="cluster", n_boot=200, seed=2026)

    assert result["ci_low"] <= result["point"] <= result["ci_high"]
    assert result["n_boot"] == 200


def test_spearman_with_ci_perfect_correlation():
    x = list(range(30))
    y = list(range(30))
    cluster_ids = [i % 5 for i in range(30)]

    result = spearman_with_ci(x, y, cluster_ids=cluster_ids, n_boot=200, seed=2026)

    assert result["rho"] == pytest.approx(1.0)
    assert result["ci_low"] > 0.9
