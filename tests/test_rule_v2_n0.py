import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_rule_v2_n0 import (  # noqa: E402
    TertileSplitError,
    build_predictions_df,
    build_tokens_df,
    check_pause_fallback_rule,
    check_source_columns,
    tertile_labels_global,
    tertile_labels_per_speaker,
)


def test_build_tokens_df_renames_and_overrides():
    df = pd.DataFrame(
        {
            "tok_F0": [1, 0],
            "tok_ENERGY": [0, 1],
            "tok_RATE": [1, 1],
            "tok_PAUSE": [0, 0],
        }
    )
    tokens = build_tokens_df(df)
    assert list(tokens.columns) == ["F0", "ENERGY", "RATE", "PAUSE"]
    assert tokens["F0"].tolist() == [1, 0]

    overridden = build_tokens_df(df, overrides={"F0": pd.Series([0, 0])})
    assert overridden["F0"].tolist() == [0, 0]
    assert overridden["RATE"].tolist() == [1, 1]  # khong dong cham chieu khac


def test_check_pause_fallback_rule_uses_gt0_when_train_median_zero():
    df_train = pd.DataFrame({"pause_ratio": [0.0, 0.0, 0.0, 0.1, 0.2], "tok_PAUSE": [0, 0, 0, 1, 1]})
    report = check_pause_fallback_rule(df_train)
    assert report["train_median_pause_ratio"] == 0.0
    assert report["n_mismatch"] == 0
    assert "du phong" in report["rule_applied"]


def test_check_pause_fallback_rule_uses_ge_median_when_nonzero():
    df_train = pd.DataFrame({"pause_ratio": [0.1, 0.2, 0.3, 0.4, 0.5], "tok_PAUSE": [0, 0, 1, 1, 1]})
    report = check_pause_fallback_rule(df_train)
    assert report["train_median_pause_ratio"] == 0.3
    assert report["n_mismatch"] == 0
    assert "du phong" not in report["rule_applied"]


def test_check_pause_fallback_rule_detects_mismatch():
    # quy tac dung (median=0 -> >0): ky vong [0,0,1]; du lieu gan [1,0,0] -> lech o dong 0 va dong 2
    df_train = pd.DataFrame({"pause_ratio": [0.0, 0.0, 0.1], "tok_PAUSE": [1, 0, 0]})
    report = check_pause_fallback_rule(df_train)
    assert report["n_mismatch"] == 2


def test_check_source_columns_synthetic():
    df_feat = pd.DataFrame(
        {
            "audio_id": ["a1", "a2", "a3"],
            "speaking_rate": [5.0, 0.0, 3.0],
            "pause_ratio": [0.2, 0.0, 0.1],
        }
    )
    df_rate_sylber = pd.DataFrame(
        {"audio_id": ["a1", "a2", "a3"], "rate": [5.0000000001, float("nan"), 3.5], "status": ["ok", "no_speech", "ok"]}
    )
    df_rate_pause_f2 = pd.DataFrame(
        {"audio_id": ["a1", "a2", "a3"], "pause_f2": [0.2, float("nan"), 0.1], "status": ["ok", "no_speech", "ok"]}
    )

    report = check_source_columns(df_feat, df_rate_sylber, df_rate_pause_f2, tol=1e-6)

    rate_report = report["speaking_rate_vs_rate_sylber"]
    assert rate_report["n_ok_status"] == 2
    assert rate_report["n_ok_match"] == 1  # a1 khop (trong dung sai), a3 lech that (5 vs 3 vs 3.5)
    assert rate_report["n_ok_mismatch"] == 1
    assert rate_report["n_notok_status"] == 1
    assert rate_report["n_notok_eq_zero"] == 1

    pause_report = report["pause_ratio_vs_pause_f2"]
    assert pause_report["n_ok_match"] == 2
    assert pause_report["n_notok_eq_zero"] == 1


@pytest.mark.parametrize("split", ["train", "val"])
def test_check_source_columns_on_real_data(split):
    """Kiểm nguồn cột thật (bổ sung 2): features_*_sylber khớp rate_sylber_*/
    rate_pause_f2_* theo audio_id, kể cả quy ước NaN->0 cho câu không 'ok'."""
    feat_path = REPO_ROOT / "data" / "iemocap" / f"features_{split}_sylber.csv"
    rate_sylber_path = REPO_ROOT / "data" / "iemocap" / f"rate_sylber_{split}.csv"
    rate_pause_f2_path = REPO_ROOT / "data" / "iemocap" / f"rate_pause_f2_{split}.csv"
    if not (feat_path.exists() and rate_sylber_path.exists() and rate_pause_f2_path.exists()):
        pytest.skip(f"Thiếu file nguồn cho split={split}")

    df_feat = pd.read_csv(feat_path)
    df_rate_sylber = pd.read_csv(rate_sylber_path)
    df_rate_pause_f2 = pd.read_csv(rate_pause_f2_path)

    report = check_source_columns(df_feat, df_rate_sylber, df_rate_pause_f2)

    rate_report = report["speaking_rate_vs_rate_sylber"]
    pause_report = report["pause_ratio_vs_pause_f2"]

    assert rate_report["n_ok_mismatch"] == 0, rate_report
    assert rate_report["n_notok_mismatch"] == 0, rate_report
    assert pause_report["n_ok_mismatch"] == 0, pause_report
    assert pause_report["n_notok_mismatch"] == 0, pause_report


def test_build_predictions_df_k_excludes_pause():
    df_split = pd.DataFrame({"audio_id": ["a1"], "dialog_id": ["d1"], "emotion_4class": ["ANGER"]})
    tokens = pd.DataFrame({"F0": [1], "ENERGY": [1], "RATE": [1], "PAUSE": [1]})
    pred = pd.Series(["ANGER"])
    out = build_predictions_df(df_split, tokens, pred, pred, pred, "train")
    assert out.loc[0, "k"] == 3  # PAUSE=1 khong duoc tinh vao k
    assert out.loc[0, "audio_id"] == "a1"
    assert "audio_id" in out.columns  # khoa khong doi ten (bo sung 5)


def test_tertile_labels_global_three_groups():
    energy = pd.Series(np.arange(30.0))
    labels = tertile_labels_global(energy)
    assert set(labels.cat.categories) == {"LOW", "MID", "HIGH"}
    assert labels.value_counts().min() == 10


def test_tertile_labels_per_speaker_independent_per_group():
    df = pd.DataFrame(
        {
            "speaker_id": ["A"] * 9 + ["B"] * 9,
            "energy_mean": list(range(9)) + list(range(100, 109)),
        }
    )
    labels = tertile_labels_per_speaker(df)
    # Moi speaker tu chia tertile rieng tren thang gia tri cua chinh no.
    a_labels = labels[df["speaker_id"] == "A"]
    b_labels = labels[df["speaker_id"] == "B"]
    assert set(a_labels.unique()) == {"LOW", "MID", "HIGH"}
    assert set(b_labels.unique()) == {"LOW", "MID", "HIGH"}


def test_tertile_labels_global_raises_on_duplicate_edges():
    # Toan bo gia tri giong nhau -> khong the chia 3 nhom (khong duoc lang le gop).
    energy = pd.Series([1.0] * 9)
    with pytest.raises(TertileSplitError):
        tertile_labels_global(energy)


def test_tertile_labels_per_speaker_raises_when_one_speaker_fails():
    df = pd.DataFrame(
        {
            "speaker_id": ["A"] * 9 + ["B"] * 9,
            "energy_mean": list(range(9)) + [5.0] * 9,  # speaker B toan gia tri giong nhau
        }
    )
    with pytest.raises(TertileSplitError):
        tertile_labels_per_speaker(df)
