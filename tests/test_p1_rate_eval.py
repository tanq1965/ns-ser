import pandas as pd
import pytest

from evaluation.p1_rate_eval import (
    evaluate_iemocap_pause_descriptive,
    evaluate_iemocap_speaking_rate,
    evaluate_meld_speaking_rate,
)


def test_evaluate_iemocap_speaking_rate_passes_when_correlated():
    n = 30
    features_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "dialog_id": [f"d{i % 6}" for i in range(n)],
            "speaking_rate": list(range(n)),
        }
    )
    groundtruth_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "syl_rate_total": list(range(n)),
        }
    )

    result = evaluate_iemocap_speaking_rate(features_df, groundtruth_df)

    assert result["rho"] == pytest.approx(1.0)
    assert result["passed"] is True
    assert result["n_merged"] == n


def test_evaluate_meld_speaking_rate_uses_duration_sec():
    n = 30
    features_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "dialog_id": [f"d{i % 6}" for i in range(n)],
            "speaking_rate": list(range(n)),
            "duration_sec": [2.0] * n,
        }
    )
    groundtruth_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "n_syllables": [2 * i for i in range(n)],  # n_syllables/duration_sec = i
        }
    )

    result = evaluate_meld_speaking_rate(features_df, groundtruth_df)

    assert result["rho"] == pytest.approx(1.0)
    assert result["passed"] is True


def test_evaluate_iemocap_speaking_rate_fails_when_uncorrelated():
    n = 30
    features_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "dialog_id": [f"d{i % 6}" for i in range(n)],
            "speaking_rate": [1.0] * n,  # không đổi -> không tương quan
        }
    )
    groundtruth_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "syl_rate_total": list(range(n)),
        }
    )

    result = evaluate_iemocap_speaking_rate(features_df, groundtruth_df)

    assert result["passed"] is False


def test_evaluate_iemocap_speaking_rate_raises_on_empty_merge():
    features_df = pd.DataFrame({"audio_id": ["a1"], "dialog_id": ["d1"], "speaking_rate": [1.0]})
    groundtruth_df = pd.DataFrame({"audio_id": ["does_not_match"], "syl_rate_total": [1.0]})

    with pytest.raises(ValueError):
        evaluate_iemocap_speaking_rate(features_df, groundtruth_df)


def test_evaluate_iemocap_pause_descriptive_returns_both_correlations():
    n = 30
    features_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "dialog_id": [f"d{i % 6}" for i in range(n)],
            "pause_ratio": list(range(n)),
        }
    )
    groundtruth_df = pd.DataFrame(
        {
            "audio_id": [f"u{i}" for i in range(n)],
            "sil_ratio_all": list(range(n)),
            "sil_ratio_internal": list(reversed(range(n))),
        }
    )

    result = evaluate_iemocap_pause_descriptive(features_df, groundtruth_df)

    assert result["pause_vs_sil_all"]["rho"] == pytest.approx(1.0)
    assert result["pause_vs_sil_internal"]["rho"] == pytest.approx(-1.0)
    assert result["n_merged"] == n
